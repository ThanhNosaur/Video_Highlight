"""Giải nén TVSum: data/raw/tvsum50_ver_1_1.tgz -> data/tvsum50/ydata-tvsum50-v1_1/{data,video}/

Chạy: python scripts/prepare_tvsum.py [--tgz data/raw/tvsum50_ver_1_1.tgz]
"""
from __future__ import annotations

import argparse
import sys
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils import setup_console  # noqa: E402


def main():
    setup_console()
    ap = argparse.ArgumentParser()
    ap.add_argument("--tgz", default=str(ROOT / "data" / "raw" / "tvsum50_ver_1_1.tgz"))
    ap.add_argument("--out", default=str(ROOT / "data" / "tvsum50"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print("Giải nén", args.tgz)
    with tarfile.open(args.tgz, "r:gz") as tar:
        tar.extractall(out, filter="data")
    base = out / "ydata-tvsum50-v1_1"
    for name in ("ydata-tvsum50-data.zip", "ydata-tvsum50-video.zip"):
        z = base / name
        if z.exists():
            print("  ->", name)
            with zipfile.ZipFile(z) as zf:
                zf.extractall(base)
            z.unlink()
    n = len(list((base / "video").glob("*.mp4"))) if (base / "video").exists() else 0
    print(f"Xong: {n} video trong {base / 'video'}")


if __name__ == "__main__":
    main()
