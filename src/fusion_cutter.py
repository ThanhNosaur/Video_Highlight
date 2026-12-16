"""[Thành viên B] Hợp nhất đa phương thức, chọn đoạn highlight và cắt ghép bằng FFmpeg.

    S(t) = GaussianSmooth( w_a * S_audio(t) + w_v * S_visual(t), sigma )

Hai chiến lược chọn đoạn:
  1. `select_by_peaks`   : tìm đỉnh của S(t) (scipy.signal.find_peaks), mở rộng biên
                           [-pre_pad, +post_pad], gộp đoạn chồng lấp, dừng khi đủ thời lượng mục tiêu.
                           -> dùng cho demo (highlight thể thao: mỗi pha bóng = 1 đỉnh).
  2. `select_by_knapsack`: chia video thành các shot (từ Shot Boundary Detection), chọn tập shot có
                           tổng điểm lớn nhất với ràng buộc tổng thời lượng <= 15% (bài toán cái túi 0/1)
                           -> cách chọn quen thuộc trong bài toán Video Summarization.
"""
from __future__ import annotations

import shutil
import tempfile
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

from .utils import probe_video, robust_normalize, run_cmd, smooth


class NoHighlightError(ValueError):
    """Video không có đoạn nào đạt điều kiện highlight."""


@dataclass
class Segment:
    start: float
    end: float
    peak_time: float
    peak_score: float
    mean_score: float
    rank: int = 0

    @property
    def duration(self) -> float:
        return self.end - self.start

    def to_dict(self) -> dict:
        d = asdict(self)
        d["duration"] = self.duration
        return d


# --------------------------------------------------------------------------- #
# Fusion
# --------------------------------------------------------------------------- #
def fuse_scores(
    audio_score: np.ndarray | None,
    visual_score: np.ndarray,
    w_audio: float = 0.6,
    w_video: float = 0.4,
    sigma_steps: float = 3.0,
    has_audio: bool = True,
) -> np.ndarray:
    """Late fusion có trọng số + làm mượt Gaussian. Nếu video không có tiếng -> chỉ dùng hình."""
    visual_score = np.asarray(visual_score, dtype=np.float64)
    use_audio = audio_score is not None and has_audio and w_audio > 0
    use_video = w_video > 0
    if use_audio and use_video:
        n = min(len(audio_score), len(visual_score))
        mix = (w_audio * np.asarray(audio_score[:n]) + w_video * visual_score[:n]) / (w_audio + w_video)
    elif use_audio:
        mix = np.asarray(audio_score, dtype=np.float64)
    else:
        mix = visual_score
    return robust_normalize(smooth(mix, sigma_steps), 0.0, 100.0)


# --------------------------------------------------------------------------- #
# Segment selection
# --------------------------------------------------------------------------- #
def _merge(intervals: list[list[float]], gap: float) -> list[list[float]]:
    intervals = sorted(intervals)
    merged: list[list[float]] = []
    for s, e in intervals:
        if merged and s <= merged[-1][1] + gap:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return merged


def _total(intervals: list[list[float]]) -> float:
    return float(sum(e - s for s, e in intervals))


def _make_segments(intervals, score, hop_s) -> list[Segment]:
    segs = []
    for s, e in intervals:
        a, b = int(s / hop_s), max(int(s / hop_s) + 1, int(np.ceil(e / hop_s)))
        chunk = score[a:b]
        k = int(np.argmax(chunk)) if chunk.size else 0
        segs.append(Segment(
            start=round(s, 2), end=round(e, 2),
            peak_time=round((a + k + 0.5) * hop_s, 2),
            peak_score=float(chunk.max()) if chunk.size else 0.0,
            mean_score=float(chunk.mean()) if chunk.size else 0.0,
        ))
    order = np.argsort([-sg.peak_score for sg in segs])
    for r, i in enumerate(order, start=1):
        segs[i].rank = r
    return segs


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Các đoạn True liên tiếp: [(đầu, cuối + 1), ...]."""
    d = np.diff(np.concatenate([[0], np.asarray(mask, np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def select_budget(score: np.ndarray, hop_s: float, budget_s: float) -> np.ndarray:
    """Mask các bước có điểm cao nhất, tổng đúng `budget_s` giây (dùng cho metric theo frame)."""
    score = np.asarray(score, float)
    k = min(len(score), int(round(budget_s / hop_s)))
    mask = np.zeros(len(score), bool)
    mask[np.argsort(-score, kind="stable")[:k]] = True
    return mask


def mask_segments(mask: np.ndarray, hop_s: float, merge_gap_s: float = 2.0,
                  min_len_s: float = 1.0) -> list[tuple[float, float]]:
    """Đổi mask thành các đoạn (giây) cho metric theo lượt thi: nối 2 đoạn cách nhau < merge_gap_s, bỏ đoạn
    ngắn hơn min_len_s. Không áp vào metric theo frame, vì lấp khoảng hở làm tổng thời lượng vượt ngân sách."""
    mask = np.array(mask, bool)
    for a, b in _runs(~mask):
        if a > 0 and b < len(mask) and (b - a) * hop_s < merge_gap_s:
            mask[a:b] = True
    return [(a * hop_s, b * hop_s) for a, b in _runs(mask) if (b - a) * hop_s >= min_len_s]


def select_by_budget(score: np.ndarray, hop_s: float, budget_s: float, merge_gap_s: float = 2.0,
                     min_len_s: float = 1.0) -> list[Segment]:
    """Chọn đoạn đúng như benchmark: các bước điểm cao nhất, tổng `budget_s` giây, rồi nối đoạn gần nhau.

    Điểm phẳng (video tĩnh, không có gì nổi bật) -> không chọn gì, thay vì lấy bừa các bước đầu video."""
    score = np.asarray(score, float)
    if score.size == 0 or np.ptp(score) < 1e-6:
        return []
    return _make_segments(mask_segments(select_budget(score, hop_s, budget_s), hop_s, merge_gap_s, min_len_s),
                          score, hop_s)


def select_by_peaks(
    score: np.ndarray,
    hop_s: float,
    duration: float,
    target_duration: float = 60.0,
    pre_pad: float = 5.0,
    post_pad: float = 5.0,
    min_peak_distance_s: float = 8.0,
    min_score: float = 0.35,
    merge_gap: float = 1.0,
) -> list[Segment]:
    """Chọn các pha highlight quanh đỉnh của S(t) cho tới khi đạt `target_duration` giây.

    Tổng thời lượng không vượt quá 115% mục tiêu; nếu riêng một pha đã dài hơn mức đó thì thu hẹp
    pre_pad/post_pad theo đúng tỷ lệ. Trả về danh sách rỗng nếu không đỉnh nào đạt `min_score`.
    """
    score = np.asarray(score, dtype=np.float64)
    if score.size == 0 or target_duration <= 0:
        return []
    max_total = target_duration * 1.15
    if pre_pad + post_pad > max_total:
        shrink = target_duration / (pre_pad + post_pad)
        pre_pad, post_pad = pre_pad * shrink, post_pad * shrink

    distance = max(1, int(round(min_peak_distance_s / hop_s)))
    # Đệm 2 đầu bằng giá trị thấp hơn mọi điểm: find_peaks không nhận đỉnh nằm sát biên của mảng
    padded = np.pad(score, 1, constant_values=score.min() - 1.0)
    peaks = find_peaks(padded, distance=distance, prominence=0.05)[0] - 1
    peaks = peaks[np.argsort(-score[peaks])]                     # đỉnh cao nhất trước

    chosen: list[list[float]] = []
    for p in peaks:
        if score[p] < min_score or score[p] <= 0:
            break
        t = (p + 0.5) * hop_s
        cand = _merge(chosen + [[max(0.0, t - pre_pad), min(duration, t + post_pad)]], merge_gap)
        if _total(cand) > max_total and chosen:
            continue                                            # đoạn này làm vượt quá ngân sách
        chosen = cand
        if _total(chosen) >= target_duration:
            break
    return _make_segments(chosen, score, hop_s)


# Cách cắt mặc định = cách scripts/run_benchmark.py chọn bằng CV trên tập huấn luyện (lưu ở meta["cut"] của
# models/learned_fusion.joblib). Chạy lại benchmark mà kết quả khác thì sửa theo; test_readme_commands kiểm tra.
DEFAULT_CUT = {"mode": "peaks", "pre_s": 7.0, "post_s": 4.0, "min_dist_s": 10.0}


def cut_segments(score: np.ndarray, hop_s: float, duration: float, budget_s: float,
                 cut: dict | None = None) -> list[Segment]:
    """Cắt S(t) thành các đoạn có tổng thời lượng khoảng `budget_s` giây theo một trong hai cách:

    - {"mode": "budget", "merge_gap_s", "min_len_s"}: lấy các bước điểm cao nhất, nối khoảng hở, bỏ đoạn ngắn;
    - {"mode": "peaks", "pre_s", "post_s", "min_dist_s"}: lấy đỉnh cao nhất trước, mỗi đỉnh một cửa sổ cố định
      [t − pre_s, t + post_s], hai đỉnh cách nhau ít nhất min_dist_s.
    """
    cut = DEFAULT_CUT if cut is None else cut
    score = np.asarray(score, float)
    if score.size == 0 or np.ptp(score) < 1e-6:          # điểm phẳng (video tĩnh): không có gì nổi bật
        return []
    if cut["mode"] == "budget":
        return select_by_budget(score, hop_s, budget_s, cut["merge_gap_s"], cut["min_len_s"])
    if cut["mode"] == "peaks":
        return select_by_peaks(score, hop_s, duration, budget_s, cut["pre_s"], cut["post_s"], cut["min_dist_s"], 0.0)
    raise ValueError(f"Không biết cách cắt: {cut['mode']!r}")


def shot_segments(cut_times: np.ndarray, duration: float, max_shot_s: float = 6.0, min_shot_s: float = 1.0):
    """Chia video thành các shot từ các mốc cắt cảnh; shot dài quá `max_shot_s` được chia đều."""
    bounds = [0.0] + sorted(float(t) for t in cut_times if 0 < t < duration) + [duration]
    shots: list[tuple[float, float]] = []
    for s, e in zip(bounds[:-1], bounds[1:]):
        if e - s < 1e-6:
            continue
        if shots and e - s < min_shot_s:                         # shot quá ngắn -> gộp vào shot trước
            shots[-1] = (shots[-1][0], e)
            continue
        k = max(1, int(np.ceil((e - s) / max_shot_s)))
        edges = np.linspace(s, e, k + 1)
        shots.extend((float(a), float(b)) for a, b in zip(edges[:-1], edges[1:]))
    return shots


def knapsack_select(values: np.ndarray, weights: np.ndarray, capacity: int) -> np.ndarray:
    """Bài toán cái túi 0/1 (quy hoạch động). Trả về mask các phần tử được chọn."""
    n = len(values)
    capacity = max(0, int(capacity))
    dp = np.zeros((n + 1, capacity + 1))
    for i in range(1, n + 1):
        w, v = int(weights[i - 1]), float(values[i - 1])
        dp[i] = dp[i - 1]
        if w <= capacity:
            dp[i, w:] = np.maximum(dp[i - 1, w:], dp[i - 1, : capacity + 1 - w] + v)
    picked = np.zeros(n, dtype=bool)
    c = capacity
    for i in range(n, 0, -1):
        if dp[i, c] != dp[i - 1, c]:
            picked[i - 1] = True
            c -= int(weights[i - 1])
    return picked


def select_by_knapsack(score: np.ndarray, hop_s: float, shots, budget_ratio: float = 0.15) -> np.ndarray:
    """Điểm shot = trung bình S(t) trong shot; chọn tập shot bằng knapsack với tổng thời lượng <= budget_ratio.

    Trả về mask nhị phân theo từng bước thời gian (độ dài = len(score)).
    """
    n = len(score)
    idx = [(int(round(s / hop_s)), max(int(round(s / hop_s)) + 1, int(round(e / hop_s)))) for s, e in shots]
    idx = [(min(a, n), min(b, n)) for a, b in idx]
    lengths = np.array([b - a for a, b in idx])
    values = np.array([score[a:b].mean() * (b - a) if b > a else 0.0 for a, b in idx])
    picked = knapsack_select(values, lengths, int(budget_ratio * n))
    mask = np.zeros(n, dtype=bool)
    for (a, b), p in zip(idx, picked):
        if p:
            mask[a:b] = True
    return mask


def mask_to_segments(mask: np.ndarray, score: np.ndarray, hop_s: float) -> list[Segment]:
    intervals, start = [], None
    for i, m in enumerate(list(mask) + [False]):
        if m and start is None:
            start = i
        elif not m and start is not None:
            intervals.append([start * hop_s, i * hop_s])
            start = None
    return _make_segments(intervals, score, hop_s)


def segments_to_mask(segments, n_steps: int, hop_s: float) -> np.ndarray:
    mask = np.zeros(n_steps, dtype=bool)
    for sg in segments:
        s, e = (sg.start, sg.end) if isinstance(sg, Segment) else sg
        mask[int(s / hop_s): int(np.ceil(e / hop_s))] = True
    return mask


# --------------------------------------------------------------------------- #
# FFmpeg cut & concat
# --------------------------------------------------------------------------- #
def cut_and_concat(
    video_path: str | Path,
    segments: list[Segment],
    out_path: str | Path,
    fade_s: float = 0.4,
    crf: int = 23,
    preset: str = "veryfast",
    max_height: int = 720,
) -> Path:
    """Cắt từng đoạn (seek nhanh bằng -ss trước -i, encode lại H.264/AAC để cắt chính xác tới khung),
    thêm fade in/out hình & tiếng, rồi nối bằng concat demuxer (không encode lại lần 2).
    """
    if not segments:
        raise NoHighlightError("Không tìm thấy đoạn highlight nào để cắt.")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    info = probe_video(video_path)
    has_audio = info["has_audio"]
    scale_h = min(max_height, info["height"])

    tmpdir = Path(tempfile.mkdtemp(prefix="highlight_"))
    try:
        parts = []
        for i, sg in enumerate(sorted(segments, key=lambda s: s.start)):
            dur = max(0.1, sg.end - sg.start)
            f = min(fade_s, dur / 4)
            vf = (f"scale=-2:{scale_h},fps=30,format=yuv420p,"
                  f"fade=t=in:st=0:d={f:.2f},fade=t=out:st={dur - f:.2f}:d={f:.2f}")
            cmd = ["ffmpeg", "-y", "-v", "error", "-ss", f"{sg.start:.3f}", "-i", str(video_path),
                   "-t", f"{dur:.3f}", "-vf", vf,
                   "-c:v", "libx264", "-preset", preset, "-crf", str(crf)]
            if has_audio:
                af = f"afade=t=in:st=0:d={f:.2f},afade=t=out:st={dur - f:.2f}:d={f:.2f}"
                cmd += ["-af", af, "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "2"]
            else:
                cmd += ["-an"]
            part = tmpdir / f"part_{i:03d}.mp4"
            run_cmd(cmd + [str(part)])
            parts.append(part)

        list_file = tmpdir / "list.txt"
        list_file.write_text("".join(f"file '{p.as_posix()}'\n" for p in parts), encoding="utf-8")
        run_cmd(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(list_file),
                 "-c", "copy", "-movflags", "+faststart", str(out_path)])
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    return out_path
