"""Download the 2025 college football results (pinned commit) and check SHA-256.

Usage:  python scripts/download_data.py
"""
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ranking.data import CSV_NAME, CSV_URL, DATA_DIR, SHA256, sha256_of  # noqa: E402


def main():
    DATA_DIR.mkdir(exist_ok=True)
    target = DATA_DIR / CSV_NAME
    if target.exists() and sha256_of(target) == SHA256:
        print(f"{target} already present, SHA-256 ok")
        return
    print(f"downloading {CSV_URL}")
    urllib.request.urlretrieve(CSV_URL, target)
    digest = sha256_of(target)
    if digest != SHA256:
        target.unlink()
        sys.exit(f"SHA-256 mismatch: got {digest}, expected {SHA256}")
    print(f"saved {target} ({target.stat().st_size} bytes), SHA-256 ok")


if __name__ == "__main__":
    main()
