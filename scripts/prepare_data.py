"""Chuẩn bị dữ liệu benchmark Olympic Highlights.

    data/raw/OlympicHighlights_v1.1.zip -> data/olympic_highlights/  (nhãn + videos.csv; video tải riêng)

Chạy:
    python scripts/prepare_data.py                                    # chỉ giải nén
    uv run --with yt-dlp python scripts/prepare_data.py --download    # giải nén + tải 20 video Olympic từ YouTube

Video Olympic Highlights không được phân phối lại, phải tải từ link YouTube trong videos.csv. Nhãn tính theo frame
của bản gốc; khi tải bản có fps khác, benchmark đổi frame ra giây bằng fps ghi trong videos.csv, nên chỉ cần thời
lượng khớp. Pipeline chỉ dùng hình 320 px nên tải bản <= 360p là đủ.
"""
from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils import probe_video, setup_console  # noqa: E402

DURATION_TOL_S = 2.0


def extract(zip_path: Path, out: Path) -> None:
    """Giải nén, bỏ thư mục gốc trong zip (vd: 'OlympicHighlights_v1.1/')."""
    with zipfile.ZipFile(zip_path) as zf:
        names = [n for n in zf.namelist() if not n.endswith("/")]
        top = {n.split("/", 1)[0] for n in names}
        strip = len(top) == 1 and all("/" in n for n in names)
        for n in names:
            rel = n.split("/", 1)[1] if strip else n
            dest = (out / rel).resolve()
            if out.resolve() not in dest.parents:
                raise ValueError(f"Đường dẫn không hợp lệ trong zip: {n}")
            if dest.exists() and dest.stat().st_size == zf.getinfo(n).file_size:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(zf.read(n))
    print(f"Đã giải nén {zip_path.name} -> {out}")


def duration_ok(path: Path, expected: float) -> tuple[bool, float]:
    d = probe_video(path)["duration"]
    return abs(d - expected) <= DURATION_TOL_S, d


def js_runtime_args() -> list[str]:
    """YouTube bắt trình tải chạy JavaScript để giải mã link video; thiếu bước này một số video bị lỗi 403
    (đã gặp với long_jump_2). yt-dlp mặc định chỉ tìm deno, nên nếu máy chỉ có Node.js thì chỉ định rõ."""
    if shutil.which("deno") is None and shutil.which("node") is not None:
        return ["--js-runtimes", "node"]
    return []


def download_olympic(root: Path, max_height: int) -> list[str]:
    """Tải các video còn thiếu; trả về danh sách video lỗi hoặc lệch thời lượng."""
    try:
        import yt_dlp  # noqa: F401
    except ImportError:
        sys.exit("Chưa có yt-dlp. Chạy: uv run --with yt-dlp python scripts/prepare_data.py --download")
    out_dir = root / "videos"
    out_dir.mkdir(exist_ok=True)
    problems = []
    with open(root / "videos.csv", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for i, row in enumerate(rows, 1):
        vid = Path(row["ground_truth_file"]).stem
        dest = out_dir / f"{vid}.mp4"
        expected = float(row["duration_s"])
        if dest.exists() and duration_ok(dest, expected)[0]:
            print(f"[{i:2d}/{len(rows)}] {vid}: đã có")
            continue
        print(f"[{i:2d}/{len(rows)}] {vid}: tải {row['url']}", flush=True)
        fmt = (f"bv*[height<={max_height}][ext=mp4]+ba[ext=m4a]/"
               f"b[height<={max_height}][ext=mp4]/bv*[height<={max_height}]+ba/b")
        proc = subprocess.run([sys.executable, "-m", "yt_dlp", *js_runtime_args(), "-f", fmt,
                               "--merge-output-format", "mp4", "--no-playlist", "--force-overwrites",
                               "-o", str(dest), row["url"]])
        if proc.returncode != 0 or not dest.exists():
            problems.append(f"{vid}: tải thất bại ({row['url']})")
            continue
        ok, d = duration_ok(dest, expected)
        if not ok:
            problems.append(f"{vid}: thời lượng {d:.1f}s khác {expected:.1f}s trong videos.csv")
    return problems


def main(argv=None):
    setup_console()
    ap = argparse.ArgumentParser()
    ap.add_argument("--olympic-zip", default=str(ROOT / "data" / "raw" / "OlympicHighlights_v1.1.zip"))
    ap.add_argument("--out", default=str(ROOT / "data"))
    ap.add_argument("--download", action="store_true", help="tải video Olympic Highlights từ YouTube (cần yt-dlp)")
    ap.add_argument("--max-height", type=int, default=360, help="độ phân giải tối đa khi tải")
    args = ap.parse_args(argv)

    out = Path(args.out)
    olympic, zip_path = out / "olympic_highlights", Path(args.olympic_zip)
    if zip_path.exists():
        extract(zip_path, olympic)
    elif not olympic.exists():
        sys.exit(f"Không thấy {zip_path}; tải bộ dữ liệu rồi đặt file zip vào đó.")

    if args.download:
        problems = download_olympic(olympic, args.max_height)
        if problems:
            print("\nCần kiểm tra:")
            print("\n".join(f"  - {p}" for p in problems))
            sys.exit(1)
    n = len(list((olympic / "videos").glob("*.mp4"))) if (olympic / "videos").exists() else 0
    print(f"Olympic Highlights: {n}/20 video trong {olympic / 'videos'}")


if __name__ == "__main__":
    main()
