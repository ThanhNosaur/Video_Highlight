"""Pipeline end-to-end + preset + cache + CLI.

Ví dụ:
    python -m src.pipeline video.mp4 --preset football --target 90 --out outputs/highlight.mp4
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from .audio_analyzer import analyze_audio, load_audio
from .fusion_cutter import (
    Segment, cut_and_concat, fuse_scores, mask_to_segments, select_by_knapsack, select_by_peaks,
    shot_segments,
)
from .utils import DEFAULT_HOP_S, fmt_time, probe_video, setup_console
from .video_analyzer import analyze_video

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / ".cache" / "analysis"


# --------------------------------------------------------------------------- #
# Presets
# --------------------------------------------------------------------------- #
@dataclass
class HighlightParams:
    w_audio: float = 0.6
    w_video: float = 0.4
    sigma_s: float = 1.5            # độ rộng làm mượt Gaussian (giây)
    target_duration: float = 60.0   # tổng thời lượng highlight mong muốn (giây)
    pre_pad: float = 5.0            # lùi về trước đỉnh (giây) – lấy pha dàn xếp
    post_pad: float = 5.0           # kéo dài sau đỉnh (giây) – lấy pha ăn mừng
    min_peak_distance_s: float = 8.0
    min_score: float = 0.35
    mode: str = "peaks"             # "peaks" | "knapsack"
    budget_ratio: float = 0.15      # dùng cho mode knapsack


PRESETS: dict[str, dict] = {
    "football": dict(
        label="⚽ Bóng đá", w_audio=0.65, w_video=0.35, pre_pad=8.0, post_pad=6.0,
        target_duration=90.0, min_peak_distance_s=15.0,
        note="Tiếng khán giả & bình luận viên là tín hiệu mạnh nhất (bàn thắng, cơ hội). "
             "Lùi 8 s để thấy pha dàn xếp.",
    ),
    "esports": dict(
        label="🎮 Esports (LMHT/Valorant)", w_audio=0.5, w_video=0.5, pre_pad=6.0, post_pad=4.0,
        target_duration=90.0, min_peak_distance_s=10.0,
        note="Giao tranh: hiệu ứng kỹ năng nhiều chuyển động + caster hét to.",
    ),
    "event": dict(
        label="🎉 Sự kiện / Vlog", w_audio=0.3, w_video=0.7, pre_pad=3.0, post_pad=3.0,
        target_duration=45.0, min_peak_distance_s=6.0,
        note="Video đời thường (diễu hành, flash mob, thú cưng...) – cấu hình tinh chỉnh trên TVSum.",
    ),
    "custom": dict(label="⚙️ Tùy chỉnh", note="Tự kéo thanh trượt."),
}


def preset_params(name: str) -> HighlightParams:
    cfg = {k: v for k, v in PRESETS.get(name, {}).items() if k not in ("label", "note")}
    return HighlightParams(**cfg)


# --------------------------------------------------------------------------- #
# Analysis (đặc trưng – phần tốn thời gian, được cache)
# --------------------------------------------------------------------------- #
@dataclass
class Analysis:
    video_path: str
    info: dict
    hop_s: float
    audio: dict
    video: dict
    timings: dict = field(default_factory=dict)

    @property
    def n_steps(self) -> int:
        return min(len(self.audio["timestamps"]), len(self.video["timestamps"]))

    @property
    def duration(self) -> float:
        return float(self.info["duration"])


def file_fingerprint(path: str | Path) -> str:
    """Hash nội dung (đầu + cuối file + kích thước) để cache không phụ thuộc tên file."""
    p = Path(path)
    h = hashlib.sha1()
    size = p.stat().st_size
    h.update(str(size).encode())
    with p.open("rb") as f:
        h.update(f.read(4 << 20))
        if size > 8 << 20:
            f.seek(-(4 << 20), 2)
            h.update(f.read())
    return h.hexdigest()[:16]


def _save(analysis: Analysis, path: Path) -> None:
    arrays = {f"audio__{k}": np.asarray(v) for k, v in analysis.audio.items() if isinstance(v, np.ndarray)}
    arrays |= {f"video__{k}": np.asarray(v) for k, v in analysis.video.items() if isinstance(v, np.ndarray)}
    meta = {"info": analysis.info, "hop_s": analysis.hop_s, "timings": analysis.timings,
            "has_audio": bool(analysis.audio.get("has_audio", False))}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, meta=json.dumps(meta), **arrays)


def _load(path: Path, video_path: str) -> Analysis:
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    audio = {k[7:]: z[k] for k in z.files if k.startswith("audio__")}
    video = {k[7:]: z[k] for k in z.files if k.startswith("video__")}
    audio["has_audio"] = meta["has_audio"]
    return Analysis(video_path, meta["info"], meta["hop_s"], audio, video, meta.get("timings", {}))


def analyze(
    video_path: str | Path,
    hop_s: float = DEFAULT_HOP_S,
    use_cache: bool = True,
    progress: Callable[[float, str], None] | None = None,
) -> Analysis:
    """Chạy 2 nhánh Âm thanh & Video, trả về `Analysis` (có cache theo nội dung file)."""
    video_path = str(video_path)
    cache_path = CACHE_DIR / f"{file_fingerprint(video_path)}_{hop_s}.npz"
    if use_cache and cache_path.exists():
        if progress:
            progress(1.0, "Đã có kết quả phân tích trong cache")
        return _load(cache_path, video_path)

    info = probe_video(video_path)
    timings = {}
    if progress:
        progress(0.02, "Nhánh Âm thanh: tách audio 16 kHz + STFT…")
    t0 = time.perf_counter()
    y = load_audio(video_path) if info["has_audio"] else np.zeros(0, dtype=np.float32)
    audio = analyze_audio(video_path, duration=info["duration"], hop_s=hop_s, y=y)
    timings["audio_s"] = round(time.perf_counter() - t0, 2)

    def vprog(f):
        if progress:
            progress(0.15 + 0.85 * f, f"Nhánh Video: optical flow + shot detection ({f*100:.0f}%)")

    t0 = time.perf_counter()
    video = analyze_video(video_path, hop_s=hop_s, progress=vprog, info=info)
    timings["video_s"] = round(time.perf_counter() - t0, 2)

    analysis = Analysis(video_path, info, hop_s, audio, video, timings)
    if use_cache:
        _save(analysis, cache_path)
    return analysis


# --------------------------------------------------------------------------- #
# Highlight selection (nhanh – chạy lại mỗi khi kéo thanh trượt)
# --------------------------------------------------------------------------- #
def fused_score(analysis: Analysis, params: HighlightParams) -> np.ndarray:
    n = analysis.n_steps
    return fuse_scores(
        analysis.audio["audio_score"][:n], analysis.video["visual_score"][:n],
        params.w_audio, params.w_video, sigma_steps=params.sigma_s / analysis.hop_s,
        has_audio=bool(analysis.audio.get("has_audio", True)),
    )


def select_highlights(analysis: Analysis, params: HighlightParams, score: np.ndarray | None = None):
    score = fused_score(analysis, params) if score is None else score
    if params.mode == "knapsack":
        shots = shot_segments(analysis.video["cut_times"], analysis.duration)
        mask = select_by_knapsack(score, analysis.hop_s, shots, params.budget_ratio)
        segments = mask_to_segments(mask, score, analysis.hop_s)
    else:
        segments = select_by_peaks(
            score, analysis.hop_s, analysis.duration, params.target_duration,
            params.pre_pad, params.post_pad, params.min_peak_distance_s, params.min_score,
        )
    return score, segments


def run(video_path, out_path, params: HighlightParams, progress=None) -> dict:
    t0 = time.perf_counter()
    analysis = analyze(video_path, progress=progress)
    score, segments = select_highlights(analysis, params)
    cut_and_concat(video_path, segments, out_path)
    total = sum(s.duration for s in segments)
    return {
        "analysis": analysis, "score": score, "segments": segments, "out_path": str(out_path),
        "highlight_duration": total, "compression_ratio": analysis.duration / max(total, 1e-6),
        "elapsed_s": time.perf_counter() - t0,
    }


def main(argv=None):
    setup_console()
    ap = argparse.ArgumentParser(description="CS232 – Tự động tạo video highlight đa phương thức")
    ap.add_argument("video")
    ap.add_argument("--out", default=None)
    ap.add_argument("--preset", default="football", choices=list(PRESETS))
    ap.add_argument("--target", type=float, default=None, help="Thời lượng highlight mục tiêu (giây)")
    ap.add_argument("--w-audio", type=float, default=None)
    ap.add_argument("--w-video", type=float, default=None)
    ap.add_argument("--mode", choices=["peaks", "knapsack"], default=None)
    args = ap.parse_args(argv)

    params = preset_params(args.preset)
    if args.target is not None:
        params.target_duration = args.target
    if args.w_audio is not None:
        params.w_audio = args.w_audio
    if args.w_video is not None:
        params.w_video = args.w_video
    if args.mode:
        params.mode = args.mode
    out = args.out or str(ROOT / "outputs" / (Path(args.video).stem + "_highlight.mp4"))

    def prog(f, msg):
        print(f"\r[{f*100:5.1f}%] {msg:<70}", end="", flush=True)

    res = run(args.video, out, params, progress=prog)
    print()
    print(f"Video gốc: {fmt_time(res['analysis'].duration)}  ->  Highlight: {fmt_time(res['highlight_duration'])}"
          f"  (nén x{res['compression_ratio']:.1f}, xử lý {res['elapsed_s']:.1f}s)")
    for sg in sorted(res["segments"], key=lambda s: s.start):
        print(f"  #{sg.rank:<2} {fmt_time(sg.start)} – {fmt_time(sg.end)}  đỉnh={sg.peak_score:.2f}")
    print(f"Đã lưu: {out}")


if __name__ == "__main__":
    main()
