"""Download the three NSL-KDD files into data/raw/ and verify them.

    python scripts/download_data.py

Source: a public GitHub copy of the files (jmnwong/NSL-KDD-Dataset). The official distribution
is the Canadian Institute for Cybersecurity, University of New Brunswick:
https://www.unb.ca/cic/datasets/nsl.html  (Tavallaee et al., 2009).
The SHA-256 checksums below are those of the files used for every result in this project.
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
BASE = "https://raw.githubusercontent.com/jmnwong/NSL-KDD-Dataset/master/"
FILES = {
    # file name: (rows, sha256)
    "KDDTrain+.txt": (125_973, "1b86d2f957b33082081bba410fe129b475efebcc13c9014c3f447c8271aadf95"),
    "KDDTest+.txt": (22_544, "fa46b0935342616aa83b7c2578db355b6a7aaabbc492248172c7a1e8b7ab8f84"),
    "KDDTest-21.txt": (11_850, "746993ac9e25868827cacf09eab450050a2a1056e1ce48a1ad39f5dc801d531d"),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    ok = True
    for name, (rows, digest) in FILES.items():
        path = RAW / name
        if not path.exists():
            url = BASE + name.replace("+", "%2B")
            print(f"downloading {name} ...")
            urllib.request.urlretrieve(url, path)
        n = sum(1 for _ in open(path))
        good = sha256(path) == digest and n == rows
        ok &= good
        print(f"{name:15s} {n:7,d} rows  {'OK' if good else 'MISMATCH'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
