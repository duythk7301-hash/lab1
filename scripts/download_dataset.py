"""Download the public CEAS_08 email dataset into data/raw/."""

from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path

URL = "https://huggingface.co/datasets/kudzaiprichard/aura-phishing-email-corpus/resolve/main/CEAS_08.csv"
EXPECTED_SHA256 = "22375e7d5f5a8229dbe987914ee9b3705656c590038662a7df6054629b376074"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Download CEAS_08.csv")
    parser.add_argument("--output", default="data/raw/CEAS_08.csv")
    args = parser.parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".part")

    print("Downloading CEAS_08.csv (approximately 68 MB)...")
    request = urllib.request.Request(URL, headers={"User-Agent": "SpamEmailClassificationProject/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response, temporary.open("wb") as target:
            total = int(response.headers.get("Content-Length", "0") or 0)
            downloaded = 0
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                target.write(chunk)
                downloaded += len(chunk)
                if total:
                    print(f"\r{downloaded / total:.0%}", end="")
        actual = sha256_file(temporary)
        if actual != EXPECTED_SHA256:
            raise ValueError(f"SHA256 mismatch. Expected {EXPECTED_SHA256}, got {actual}")
        temporary.replace(output)
        print(f"\nDataset saved: {output}")
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


if __name__ == "__main__":
    main()
