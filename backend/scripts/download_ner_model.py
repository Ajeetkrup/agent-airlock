"""Download and SHA-256 verify local ONNX PII NER weights from Hugging Face.

Supported variants (MIT licensed, ungated, zero torch/transformers required at runtime):
  - small (default): Wismut/nym-pii-multilingual-small int8 (~144 MB total, ModernBERT 8192-ctx)
      * int8/model_int8.onnx -> <out>/model_quantized.onnx
      * int8/tokenizer.json  -> <out>/tokenizer.json
      * int8/config.json     -> <out>/config.json
  - base (higher accuracy): Wismut/nym-pii-multilingual int8 (~370 MB total, ModernBERT 8192-ctx)
      * int8/model_int8.onnx -> <out>/model_quantized.onnx
      * int8/tokenizer.json  -> <out>/tokenizer.json
      * int8/config.json     -> <out>/config.json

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
    artifacts: tuple[ModelArtifact, ...]

    @property
    def base_url(self) -> str:
        return f"https://huggingface.co/{self.repo}/resolve/{self.revision}"


# Locked SHA-256 checksums for Wismut nym-pii-multilingual INT8 ONNX artifacts (MIT).
VARIANTS: dict[str, ModelVariantSpec] = {
    "small": ModelVariantSpec(
        variant="small",
        repo="Wismut/nym-pii-multilingual-small",
        revision="4348999cd3c2e20c49615e9af7c6bbb45b64cd85",
        max_window_tokens=1024,
        stride_tokens=128,
        artifacts=(
            ModelArtifact(
                "int8/model_int8.onnx",
                "model_quantized.onnx",
                "139006aea2cbd8e709d322f056232570de54661f624143be4893aaa387190286",
            ),
            ModelArtifact(
                "int8/tokenizer.json",
                "tokenizer.json",
                "c299144e68dfec1dc536204a7ae3712710c5c6cade9269a83f5042250d47d8de",
            ),
            ModelArtifact(
                "int8/config.json",
                "config.json",
                "3f07065571e22bb73eba28ddb1fae4509c0cf703762e3bfa7a6ab2111cf7cb88",
            ),
        ),
    ),
    "base": ModelVariantSpec(
        variant="base",
        repo="Wismut/nym-pii-multilingual",
        revision="0ed0242d67a30ca6a83e5f118506ff1e1daf83ca",
        max_window_tokens=1024,
        stride_tokens=128,
        artifacts=(
            ModelArtifact(
                "int8/model_int8.onnx",
                "model_quantized.onnx",
                "07267f6072539bbf3ba67e4653274139fd2219f598befb5c48f237585cf876e3",
            ),
            ModelArtifact(
                "int8/tokenizer.json",
                "tokenizer.json",
                "c299144e68dfec1dc536204a7ae3712710c5c6cade9269a83f5042250d47d8de",
            ),
            ModelArtifact(
                "int8/config.json",
                "config.json",
                "f283bae16ce8051136612ad081d7cf429530a1a1ac51f85f0a67659f97a6a5dc",
            ),
        ),
    ),
}

# Backwards-compatible aliases pointing at the default variant.
HF_REPO = VARIANTS["small"].repo
HF_REVISION = VARIANTS["small"].revision
HF_BASE_URL = VARIANTS["small"].base_url
ARTIFACTS = VARIANTS["small"].artifacts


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
    manifest_content = "\n".join(lines) + "\n"
    manifest_path.write_text(manifest_content, encoding="utf-8")

    # Re-read and verify every entry against actual on-disk bytes.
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
        description="Download and SHA-256 verify ONNX PII NER weights (Wismut nym-pii-multilingual)."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("./models/ner"),
        help="Destination directory for ONNX model artifacts (default: ./models/ner)",
    )
    parser.add_argument(
        "--variant",
        choices=sorted(VARIANTS.keys()),
        default="small",
        help=(
            "Model variant: 'small' (Wismut/nym-pii-multilingual-small int8, ~144 MB, default) "
            "or 'base' (Wismut/nym-pii-multilingual int8, ~370 MB)."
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
