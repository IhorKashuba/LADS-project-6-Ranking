"""Download the 2025 college football results and the three soccer league-seasons
(pinned commits) and check their SHA-256.

Usage:  python scripts/download_data.py
"""
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ranking.data import (CSV_NAME, CSV_URL, DATA_DIR, SHA256, SOCCER,
                          sha256_of, soccer_url)


def fetch(url, target, sha):
    if target.exists() and sha256_of(target) == sha:
        print(f"{target} already present, SHA-256 ok")
        return
    print(f"downloading {url}")
    urllib.request.urlretrieve(url, target)
    digest = sha256_of(target)
    if digest != sha:
        target.unlink()
        sys.exit(f"SHA-256 mismatch: got {digest}, expected {sha}")
    print(f"saved {target} ({target.stat().st_size} bytes), SHA-256 ok")


def main():
    DATA_DIR.mkdir(exist_ok=True)
    fetch(CSV_URL, DATA_DIR / CSV_NAME, SHA256)
    for remote, local, sha in SOCCER.values():
        fetch(soccer_url(remote), DATA_DIR / local, sha)


if __name__ == "__main__":
    main()
