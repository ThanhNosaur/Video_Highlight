"""[Thành viên B] Nhánh Video: trích xuất đặc trưng chuyển động & chuyển cảnh.

Liên hệ slide CS232:
  - [12] Frame rate / độ phân giải: giảm còn 2 fps, chiều ngang 320 px -> nhanh gấp ~15-30 lần.
  - [13] Frame Sampling (Uniform sampling) bằng FFmpeg filter `fps=2`.
  - [13] Shot Boundary Detection: Histogram Difference trên không gian màu HSV
        (khoảng cách Bhattacharyya) + Edge Change Ratio (ECR).
  - [13]/[14] Optical Flow (Farneback) để đo chuyển động; tách chuyển động camera (median flow)
        khỏi chuyển động của vật thể.
  - [13] Keyframe Selection: chọn frame giữa (middle frame) của đoạn highlight.
"""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .utils import DEFAULT_HOP_S, probe_video, require_ffmpeg, robust_normalize, run_cmd

ANALYSIS_WIDTH = 320
HIST_BINS = (16, 16)           # H x S
CUT_THRESHOLD = 0.45           # ngưỡng khoảng cách Bhattacharyya để coi là hard cut
SHOT_DENSITY_WINDOW_S = 3.0    # đếm số lần cắt cảnh trong ±3 s

VISUAL_WEIGHTS = {"object_motion": 0.40, "camera_motion": 0.15, "shot_density": 0.30, "hist_diff": 0.15}


def iter_frames(video_path: str | Path, sample_fps: float, width: int = ANALYSIS_WIDTH, info: dict | None = None):
    """Giải mã video bằng FFmpeg ở `sample_fps` khung/giây, resize về chiều ngang `width`.

    Yield từng frame BGR (numpy uint8, H x W x 3). Dùng pipe nên không ghi frame ra đĩa.
    Ném RuntimeError kèm thông báo của FFmpeg nếu không giải mã được frame nào.
    """
    require_ffmpeg()
    info = info or probe_video(video_path)
    height = int(round(width * info["height"] / info["width"] / 2.0)) * 2
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(video_path), "-an",
        "-vf", f"fps={sample_fps},scale={width}:{height}:flags=area",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
    ]
    frame_bytes = width * height * 3
    n_frames = 0
    with tempfile.TemporaryFile() as err:       # stderr ra file tạm: dùng pipe thứ 2 có thể bị treo khi đầy bộ đệm
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err, bufsize=frame_bytes * 4)
        try:
            while True:
                buf = proc.stdout.read(frame_bytes)
                if len(buf) < frame_bytes:
                    break
                n_frames += 1
                yield np.frombuffer(buf, dtype=np.uint8).reshape(height, width, 3)
        finally:
            proc.stdout.close()
            proc.wait()
        if n_frames == 0:
            err.seek(0)
            detail = err.read().decode("utf-8", "replace").strip()[-300:]
            raise RuntimeError(f"Không giải mã được khung hình nào từ {Path(video_path).name}. {detail}")


def hsv_histogram(frame_bgr: np.ndarray) -> np.ndarray:
    """Histogram màu 2 chiều Hue x Saturation (bỏ kênh V để ít nhạy với thay đổi độ sáng)."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, list(HIST_BINS), [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=1.0, norm_type=cv2.NORM_L1)
    return hist


def edge_change_ratio(edges_prev: np.ndarray, edges_cur: np.ndarray, dilate: int = 2) -> float:
    """ECR = max(tỷ lệ biên mới xuất hiện, tỷ lệ biên biến mất) giữa 2 frame (Zabih et al., 1995)."""
    kernel = np.ones((2 * dilate + 1, 2 * dilate + 1), np.uint8)
    prev_d = cv2.dilate(edges_prev, kernel)
    cur_d = cv2.dilate(edges_cur, kernel)
    n_prev = max(1, int(np.count_nonzero(edges_prev)))
    n_cur = max(1, int(np.count_nonzero(edges_cur)))
    entering = np.count_nonzero(edges_cur & ~prev_d) / n_cur
    exiting = np.count_nonzero(edges_prev & ~cur_d) / n_prev
    return float(max(entering, exiting))


def optical_flow_motion(gray_prev: np.ndarray, gray_cur: np.ndarray) -> tuple[float, float, float]:
    """Farneback dense optical flow.

    Returns:
        total  : độ lớn chuyển động trung bình (pixel/khung lấy mẫu)
        camera : độ lớn của vector median (ước lượng chuyển động toàn cục do lia máy)
        objects: chuyển động còn lại sau khi trừ chuyển động camera (vật thể/cầu thủ di chuyển)
    """
    flow = cv2.calcOpticalFlowFarneback(
        gray_prev, gray_cur, None,
        pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2, flags=0,
    )
    mag = np.linalg.norm(flow, axis=2)
    med = np.median(flow.reshape(-1, 2), axis=0)
    residual = np.linalg.norm(flow - med, axis=2)
    return float(mag.mean()), float(np.linalg.norm(med)), float(residual.mean())


def detect_cuts(hist_diff: np.ndarray, threshold: float = CUT_THRESHOLD) -> np.ndarray:
    """Hard cut tại bước i nếu khoảng cách histogram vượt ngưỡng *và* là cực đại cục bộ."""
    cuts = np.zeros_like(hist_diff, dtype=bool)
    for i in range(len(hist_diff)):
        left = hist_diff[i - 1] if i > 0 else -1
        right = hist_diff[i + 1] if i + 1 < len(hist_diff) else -1
        cuts[i] = hist_diff[i] >= threshold and hist_diff[i] >= left and hist_diff[i] >= right
    return cuts


def analyze_video(
    video_path: str | Path,
    hop_s: float = DEFAULT_HOP_S,
    weights: dict[str, float] | None = None,
    cut_threshold: float = CUT_THRESHOLD,
    progress: Callable[[float], None] | None = None,
    info: dict | None = None,
) -> dict:
    """Phân tích video theo trục thời gian bước `hop_s` (frame i ứng với thời điểm i*hop_s).

    Đặc trưng ở bước i được tính giữa frame i và frame i+1 (khoảng [i*hop, (i+1)*hop]).

    Returns:
        dict(timestamps, motion, camera_motion, object_motion, hist_diff, ecr, cuts,
             shot_density, visual_score, cut_times, decoded_s)
        decoded_s: số giây thực sự có hình; nhỏ hơn duration nhiều nếu file bị hỏng/tải thiếu.
    """
    weights = weights or VISUAL_WEIGHTS
    info = info or probe_video(video_path)
    duration = info["duration"]
    n_steps = max(1, int(np.ceil(duration / hop_s)))
    sample_fps = 1.0 / hop_s

    motion = np.zeros(n_steps)
    camera = np.zeros(n_steps)
    objects = np.zeros(n_steps)
    hist_diff = np.zeros(n_steps)
    ecr = np.zeros(n_steps)

    prev_gray = prev_hist = prev_edges = None
    idx = -1
    for idx, frame in enumerate(iter_frames(video_path, sample_fps, info=info)):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        hist = hsv_histogram(frame)
        edges = cv2.Canny(gray, 80, 160) > 0
        if prev_gray is not None and idx - 1 < n_steps:
            i = idx - 1
            motion[i], camera[i], objects[i] = optical_flow_motion(prev_gray, gray)
            hist_diff[i] = cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA)
            ecr[i] = edge_change_ratio(prev_edges, edges)
        prev_gray, prev_hist, prev_edges = gray, hist, edges
        if progress and idx % 20 == 0:
            progress(min(1.0, idx / n_steps))
    n_frames = idx + 1
    # Bước cuối không có frame kế tiếp -> lấy giá trị bước trước
    last_valid = max(0, min(n_steps, n_frames - 1) - 1)
    for arr in (motion, camera, objects, hist_diff, ecr):
        arr[last_valid + 1:] = arr[last_valid]

    # Ở chỗ cắt cảnh, optical flow vô nghĩa (2 frame khác nội dung) -> nội suy từ lân cận
    cuts = detect_cuts(hist_diff, cut_threshold)
    for arr in (motion, camera, objects):
        for i in np.flatnonzero(cuts):
            neigh = [arr[j] for j in (i - 1, i + 1) if 0 <= j < n_steps and not cuts[j]]
            arr[i] = float(np.mean(neigh)) if neigh else 0.0

    # Mật độ chuyển cảnh: số lần cắt trong cửa sổ ±3 s (pha quay chậm/replay/ăn mừng)
    half = int(round(SHOT_DENSITY_WINDOW_S / hop_s))
    kernel = np.ones(2 * half + 1)
    # Không dùng mode="same": video ngắn hơn cửa sổ sẽ trả về mảng dài bằng kernel, lệch trục thời gian
    shot_density = np.convolve(cuts.astype(float), kernel, mode="full")[half: half + n_steps]

    feats = {
        "object_motion": robust_normalize(objects),
        "camera_motion": robust_normalize(camera),
        "shot_density": np.clip(shot_density / 3.0, 0, 1),   # >=3 cut trong 6 s -> bão hòa
        "hist_diff": robust_normalize(hist_diff),
    }
    wsum = sum(weights.values()) or 1.0
    visual_score = sum(weights[k] * feats[k] for k in weights) / wsum

    if progress:
        progress(1.0)
    return {
        "timestamps": (np.arange(n_steps) + 0.5) * hop_s,
        "motion": robust_normalize(motion),
        "motion_raw": motion,
        "camera_motion": feats["camera_motion"],
        "object_motion": feats["object_motion"],
        "hist_diff": hist_diff,
        "ecr": ecr,
        "cuts": cuts,
        "shot_density": feats["shot_density"],
        "visual_score": robust_normalize(visual_score),
        "cut_times": (np.flatnonzero(cuts) + 1) * hop_s,   # cắt xảy ra ở đầu frame i+1
        "decoded_s": min(float(duration), n_frames * hop_s),
    }


def extract_keyframe(video_path: str | Path, t: float, out_path: str | Path, width: int = 480) -> Path:
    """Keyframe Selection (middle frame): lấy 1 frame tại thời điểm t bằng FFmpeg (seek nhanh)."""
    out_path = Path(out_path)
    run_cmd([
        "ffmpeg", "-y", "-v", "error", "-ss", f"{max(0.0, t):.3f}", "-i", str(video_path),
        "-frames:v", "1", "-vf", f"scale={width}:-2", "-q:v", "3", str(out_path),
    ])
    return out_path
