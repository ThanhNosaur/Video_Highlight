"""Sinh video giả lập có "pha gay cấn" biết trước để kiểm thử pipeline.

Chạy `python -m src.synthetic [file.mp4]` để tạo video demo 60 s (pha gay cấn ở 15–21 s và 40–46 s, khớp với
sample_data/ground_truth.json).

Kịch bản mặc định của `make_synthetic_video` (30 s, dùng cho test):
  0–12 s : cảnh tĩnh, âm thanh nền nhỏ (tiếng ù 150 Hz)
  12–18 s: HIGHLIGHT – vật thể chạy nhanh, chuyển cảnh mỗi giây, tiếng ồn lớn tần số cao (hò reo)
  18–30 s: cảnh tĩnh khác, âm thanh nền nhỏ
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt

from .utils import run_cmd, setup_console

DEMO_DURATION = 60.0
DEMO_HIGHLIGHTS = [(15.0, 21.0), (40.0, 46.0)]      # ghi vào ground_truth.json cạnh video khi chạy lệnh dưới


def _texture(h, w, seed, base_color):
    rng = np.random.default_rng(seed)
    noise = cv2.resize(rng.integers(0, 255, (h // 16, w // 16, 3), dtype=np.uint8), (w, h),
                       interpolation=cv2.INTER_CUBIC)
    base = np.full((h, w, 3), base_color, np.uint8)
    return cv2.addWeighted(base, 0.6, noise, 0.4, 0)


def make_synthetic_video(
    out_path: str | Path,
    duration: float = 30.0,
    highlights: list[tuple[float, float]] = ((12.0, 18.0),),
    fps: int = 25,
    size: tuple[int, int] = (640, 360),
    sr: int = 44_100,
    seed: int = 0,
) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    w, h = size
    rng = np.random.default_rng(seed)

    def in_hl(t):
        return any(a <= t < b for a, b in highlights)

    calm_bgs = [_texture(h, w, seed + 1, (60, 120, 60)), _texture(h, w, seed + 2, (120, 80, 50))]
    hl_bgs = [_texture(h, w, seed + 10 + k, tuple(int(c) for c in rng.integers(30, 220, 3))) for k in range(12)]

    tmp = Path(tempfile.mkdtemp(prefix="synth_"))
    raw_video = tmp / "v.avi"
    writer = cv2.VideoWriter(str(raw_video), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    n_frames = int(duration * fps)
    balls = rng.uniform([0, 0], [w, h], size=(6, 2))
    vel = rng.uniform(-40, 40, size=(6, 2))
    for i in range(n_frames):
        t = i / fps
        if in_hl(t):
            frame = hl_bgs[int(t) % len(hl_bgs)].copy()                # đổi cảnh mỗi giây
            balls += vel
            for k in range(len(balls)):
                for d, lim in ((0, w), (1, h)):
                    if not 0 <= balls[k, d] < lim:
                        vel[k, d] *= -1
                        balls[k, d] = np.clip(balls[k, d], 0, lim - 1)
                cv2.circle(frame, (int(balls[k, 0]), int(balls[k, 1])), 28, (255, 255, 255), -1)
                cv2.rectangle(frame, (int(balls[k, 0]) - 60, int(balls[k, 1]) - 10),
                              (int(balls[k, 0]) - 20, int(balls[k, 1]) + 10), (0, 0, 255), -1)
        else:
            bg = calm_bgs[0] if t < highlights[0][0] else calm_bgs[1]
            shift = int(t * 2) % 8                                        # trôi rất chậm
            frame = np.roll(bg, shift, axis=1)
        writer.write(frame)
    writer.release()

    # Âm thanh
    t = np.arange(int(duration * sr)) / sr
    audio = 0.02 * np.sin(2 * np.pi * 150 * t) + 0.005 * rng.standard_normal(t.size)
    sos = butter(4, [1500, 4000], btype="bandpass", fs=sr, output="sos")
    crowd = sosfilt(sos, rng.standard_normal(t.size))
    crowd /= np.abs(crowd).max() + 1e-9
    for a, b in highlights:
        m = (t >= a) & (t < b)
        env = np.clip(np.minimum(t[m] - a, b - t[m]) / 0.5, 0, 1)        # fade 0.5 s
        audio[m] += 0.6 * env * crowd[m] * (0.7 + 0.3 * np.sin(2 * np.pi * 3 * t[m]))
    audio = np.clip(audio, -1, 1)
    raw_audio = tmp / "a.wav"
    wavfile.write(raw_audio, sr, (audio * 32767).astype(np.int16))

    run_cmd(["ffmpeg", "-y", "-v", "error", "-i", str(raw_video), "-i", str(raw_audio),
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
             "-c:a", "aac", "-b:a", "128k", "-shortest", str(out_path)])
    for f in tmp.iterdir():
        f.unlink()
    tmp.rmdir()
    return out_path


def write_ground_truth(video_path: str | Path, highlights) -> Path:
    """Thêm (hoặc thay) mốc highlight của `video_path` vào ground_truth.json cùng thư mục, giữ các video khác."""
    import json
    video_path = Path(video_path)
    gt_path = video_path.with_name("ground_truth.json")
    data = json.loads(gt_path.read_text(encoding="utf-8")) if gt_path.exists() else {
        "_comment": "Mốc highlight do người gán nhãn, đơn vị giây. Thêm clip thật: \"ten_clip.mp4\": [[start, end], ...]"}
    data[video_path.name] = [list(map(float, iv)) for iv in highlights]
    gt_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return gt_path


def make_demo(out_path: str | Path = "sample_data/synthetic_demo.mp4") -> Path:
    """Video mẫu 60 s của dự án kèm ground_truth.json (dùng cho evaluate_custom.py và test)."""
    p = make_synthetic_video(out_path, duration=DEMO_DURATION, highlights=DEMO_HIGHLIGHTS)
    write_ground_truth(p, DEMO_HIGHLIGHTS)
    return p


if __name__ == "__main__":
    import sys
    setup_console()
    p = make_demo(sys.argv[1] if len(sys.argv) > 1 else "sample_data/synthetic_demo.mp4")
    print("Đã tạo:", p, "và", p.with_name("ground_truth.json"))
