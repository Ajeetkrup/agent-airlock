"""Download and SHA-256 verify local ONNX prompt-injection classifier weights from Hugging Face.

Supported variants (Apache-2.0, ungated, zero torch/transformers required at runtime):
  - small (default): Horizon-Labs/prompt-injection-guard-small (~303 MB total)
      * onnx/model_quantized.onnx -> <out>/model_quantized.onnx
      * tokenizer.json            -> <out>/tokenizer.json
      * config.json               -> <out>/config.json
  - edge (compact):  patronus-studio/wolf-defender-prompt-injection-edge v2.2 (~79 MB total)
      * onnx/int8_int4_embeddings_x86_weight_only/model.onnx -> <out>/model_quantized.onnx
      * tokenizer.json                                       -> <out>/tokenizer.json
      * config.json                                          -> <out>/config.json

Verifies exact pinned SHA-256 checksums, writes ``manifest.sha256`` and ``model_meta.json``,
and skips re-downloading files whose on-disk SHA-256 digests already match.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import httpx

MANIFEST_FILENAME = "manifest.sha256"
META_FILENAME = "model_meta.json"
CHUNK_SIZE = 1024 * 256


@dataclass(frozen=True)
class ModelArtifact:
    remote_path: str
    local_name: str
    sha256: str


@dataclass(frozen=True)
class ModelVariantSpec:
    variant: str
    repo: str
    revision: str
    max_window_tokens: int
    stride_tokens: int
    pooling: str
    artifacts: tuple[ModelArtifact, ...]

    @property
    def base_url(self) -> str:
        return f"https://huggingface.co/{self.repo}/resolve/{self.revision}"


VARIANTS: dict[str, ModelVariantSpec] = {
    "small": ModelVariantSpec(
        variant="small",
        repo="Horizon-Labs/prompt-injection-guard-small",
        revision="e06f9626dc214338093993e1ac7a6bc687b1a555",
        max_window_tokens=2048,
        stride_tokens=512,
        pooling="mean",
        artifacts=(
            ModelArtifact(
                "onnx/model_quantized.onnx",
                "model_quantized.onnx",
                "5e4511b71f5010358ea714c3dd829187f3c11f3dbbf7f59bf5746b74ed804ef7",
            ),
            ModelArtifact(
                "tokenizer.json",
                "tokenizer.json",
                "d7b0f29200689f4cfd05500ca27aefde6b640efed487b8d9f8f7005beeac61b1",
            ),
            ModelArtifact(
                "config.json",
                "config.json",
                "d6264037c9aa4b3d821c1c9a0329572033adbdb622788ecca91c3636066d9622",
            ),
        ),
    ),
    "edge": ModelVariantSpec(
        variant="edge",
        repo="patronus-studio/wolf-defender-prompt-injection-edge",
        revision="e4d806ad89d1d3f5a41bc7b4c1fa0d0bafb646ba",
        max_window_tokens=2048,
        stride_tokens=512,
        pooling="mean",
        artifacts=(
            ModelArtifact(
                "onnx/int8_int4_embeddings_x86_weight_only/model.onnx",
                "model_quantized.onnx",
                "94068c581c389ea3f1bbe0231d8e6e135793b2a19f725b54207684962f8fd2a8",
            ),
            ModelArtifact(
                "tokenizer.json",
                "tokenizer.json",
                "b3f42c219f2199c2c79649d4a8dee96a1868db65f15ab83fc47978a485e1ade3",
            ),
            ModelArtifact(
                "config.json",
                "config.json",
                "b54f62c233e0215343ad67e8b676e65bc3c5ec4ec603b094555ee532a5792fc7",
            ),
        ),
    ),
}


def compute_file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def download_artifact(
    client: httpx.Client,
    spec: ModelVariantSpec,
    artifact: ModelArtifact,
    out_dir: Path,
) -> str:
    if not artifact.sha256:
        raise RuntimeError(f"Missing locked SHA-256 checksum for {artifact.local_name}")

    dest = out_dir / artifact.local_name
    if dest.exists():
        existing_hash = compute_file_sha256(dest)
        if existing_hash == artifact.sha256:
            print(f"[skip] {artifact.local_name} already matches SHA-256 {existing_hash[:16]}...")
            return existing_hash
        print(
            f"[warn] {artifact.local_name} checksum mismatch on disk "
            f"({existing_hash[:16]}... != {artifact.sha256[:16]}...); re-downloading"
        )

    url = f"{spec.base_url}/{artifact.remote_path}"
    tmp_path = out_dir / f"{artifact.local_name}.tmp"
    print(f"[download] {url} -> {dest}")

    digest = hashlib.sha256()
    total_bytes = 0
    try:
        with client.stream("GET", url, follow_redirects=True) as response:
            response.raise_for_status()
            with tmp_path.open("wb") as fh:
                for chunk in response.iter_bytes(chunk_size=CHUNK_SIZE):
                    fh.write(chunk)
                    digest.update(chunk)
                    total_bytes += len(chunk)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    actual_hash = digest.hexdigest()
    if actual_hash != artifact.sha256:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"SHA-256 mismatch for {artifact.local_name}: "
            f"expected {artifact.sha256}, got {actual_hash}"
        )

    tmp_path.replace(dest)
    print(f"[ok] {artifact.local_name} ({total_bytes:,} bytes, sha256={actual_hash})")
    return actual_hash


def write_and_verify_manifest(
    out_dir: Path,
    spec: ModelVariantSpec,
    verified_hashes: dict[str, str],
) -> Path:
    manifest_path = out_dir / MANIFEST_FILENAME
    lines = [
        f"{verified_hashes[artifact.local_name]}  {artifact.local_name}"
        for artifact in spec.artifacts
    ]
    manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    for raw_line in manifest_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        expected_hash, filename = line.split("  ", 1)
        file_path = out_dir / filename
        if not file_path.exists():
            raise RuntimeError(f"Manifest entry missing on disk: {file_path}")
        actual_hash = compute_file_sha256(file_path)
        if actual_hash != expected_hash:
            raise RuntimeError(
                f"Manifest verification failed for {filename}: "
                f"expected {expected_hash}, got {actual_hash}"
            )

    meta = {
        "model_id": spec.repo,
        "variant": spec.variant,
        "revision": spec.revision,
        "model_file": "model_quantized.onnx",
        "max_window_tokens": spec.max_window_tokens,
        "stride_tokens": spec.stride_tokens,
        "pooling": spec.pooling,
    }
    meta_path = out_dir / META_FILENAME
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[verified] {manifest_path} + {meta_path} ({spec.repo}, {len(verified_hashes)} artifacts)")
    return manifest_path


def download_all(out_dir: Path, variant: str = "small") -> dict[str, str]:
    spec = VARIANTS.get(variant)
    if spec is None:
        raise ValueError(f"Unsupported variant {variant!r}; choose from {sorted(VARIANTS)}")

    out_dir.mkdir(parents=True, exist_ok=True)
    verified: dict[str, str] = {}
    timeout = httpx.Timeout(connect=30.0, read=300.0, write=30.0, pool=30.0)
    with httpx.Client(timeout=timeout) as client:
        for artifact in spec.artifacts:
            verified[artifact.local_name] = download_artifact(client, spec, artifact, out_dir)
    write_and_verify_manifest(out_dir, spec, verified)
    return verified


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download and SHA-256 verify ONNX prompt-injection classifier weights."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("./models/injection"),
        help="Destination directory for ONNX model artifacts (default: ./models/injection)",
    )
    parser.add_argument(
        "--variant",
        choices=sorted(VARIANTS.keys()),
        default="small",
        help=(
            "Model variant: 'small' (Horizon-Labs/prompt-injection-guard-small, ~303 MB, default) "
            "or 'edge' (patronus-studio/wolf-defender-prompt-injection-edge v2.2, ~79 MB)."
        ),
    )
    args = parser.parse_args(argv)
    try:
        download_all(args.out, variant=args.variant)
    except Exception as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
