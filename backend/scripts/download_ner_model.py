"""Download and verify quantized ONNX BERT-base-NER weights from Hugging Face.

Downloads:
  - onnx/model_quantized.onnx -> <out>/model_quantized.onnx
  - tokenizer.json            -> <out>/tokenizer.json
  - config.json               -> <out>/config.json

Verifies exact SHA-256 checksums, writes/verifies ``manifest.sha256``, and skips
re-downloading files whose on-disk SHA-256 digests already match.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path

import httpx

HF_REPO = "onnx-community/bert-base-NER-ONNX"
HF_REVISION = "9faa2f4a2d59b396888b318f596ff719cc893f1e"
HF_BASE_URL = f"https://huggingface.co/{HF_REPO}/resolve/{HF_REVISION}"
MANIFEST_FILENAME = "manifest.sha256"
CHUNK_SIZE = 1024 * 256


@dataclass(frozen=True)
class ModelArtifact:
    remote_path: str
    local_name: str
    sha256: str  # Populated with verified SHA-256 hex digest.


# Locked SHA-256 checksums for onnx-community/bert-base-NER-ONNX artifacts.
ARTIFACTS: tuple[ModelArtifact, ...] = (
    ModelArtifact(
        "onnx/model_quantized.onnx",
        "model_quantized.onnx",
        "b324e829f1fad3b897f926d1a1d1372803c6d04546831a3a2ed103652b916adf",
    ),
    ModelArtifact(
        "tokenizer.json",
        "tokenizer.json",
        "343989712a36cd8b253efeaf8baf6a08b9d2583f78e395e83832e8ee9f8d8ee1",
    ),
    ModelArtifact(
        "config.json",
        "config.json",
        "e5be6d68d7b6a7af53b759a4b7a3f57332100009ab1e798d70a7c8d8b90dcf3d",
    ),
)


def compute_file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def download_artifact(client: httpx.Client, artifact: ModelArtifact, out_dir: Path) -> str:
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

    url = f"{HF_BASE_URL}/{artifact.remote_path}"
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


def write_and_verify_manifest(out_dir: Path, verified_hashes: dict[str, str]) -> Path:
    manifest_path = out_dir / MANIFEST_FILENAME
    lines = [
        f"{verified_hashes[artifact.local_name]}  {artifact.local_name}"
        for artifact in ARTIFACTS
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
    print(f"[verified] {manifest_path} ({len(verified_hashes)} artifacts)")
    return manifest_path


def download_all(out_dir: Path) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    verified: dict[str, str] = {}
    timeout = httpx.Timeout(connect=30.0, read=180.0, write=30.0, pool=30.0)
    with httpx.Client(timeout=timeout) as client:
        for artifact in ARTIFACTS:
            verified[artifact.local_name] = download_artifact(client, artifact, out_dir)
    write_and_verify_manifest(out_dir, verified)
    return verified


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download and SHA-256 verify ONNX BERT-base-NER weights."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("./models/ner"),
        help="Destination directory for ONNX model artifacts (default: ./models/ner)",
    )
    args = parser.parse_args(argv)
    try:
        download_all(args.out)
    except Exception as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
