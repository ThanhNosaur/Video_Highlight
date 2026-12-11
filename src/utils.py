"""Tiện ích dùng chung: gọi FFmpeg/FFprobe, chuẩn hóa tín hiệu, làm mượt."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

# Bước thời gian chung của mọi đặc trưng: 0.5 s (tương ứng lấy mẫu video 2 fps).
DEFAULT_HOP_S = 0.5


def setup_console() -> None:
    """Console Windows mặc định cp1252 -> ép UTF-8 để in được tiếng Việt."""
    import sys
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


# --------------------------------------------------------------------------- #
# FFmpeg helpers
# --------------------------------------------------------------------------- #
def require_ffmpeg() -> None:
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            raise RuntimeError(
                f"Không tìm thấy '{tool}' trên PATH. Cài FFmpeg (vd: winget install Gyan.FFmpeg)."
            )


def run_cmd(cmd: list[str]) -> subprocess.CompletedProcess:
    """Chạy lệnh, ném lỗi kèm stderr nếu thất bại."""
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        tail = "\n".join(proc.stderr.strip().splitlines()[-15:])
        raise RuntimeError(f"Lệnh thất bại ({proc.returncode}): {' '.join(cmd[:6])} ...\n{tail}")
    return proc


def probe_video(path: str | Path) -> dict:
    """Đọc thông tin video bằng ffprobe: duration, fps, width, height, has_audio."""
    require_ffmpeg()
    proc = run_cmd([
        "ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path),
    ])
    info = json.loads(proc.stdout)
    vstream = next((s for s in info["streams"] if s.get("codec_type") == "video"), None)
    astream = next((s for s in info["streams"] if s.get("codec_type") == "audio"), None)
    if vstream is None:
        raise ValueError(f"File không có luồng video: {path}")
    num, den = (vstream.get("avg_frame_rate") or "0/1").split("/")
    fps = float(num) / float(den) if float(den) else 0.0
    duration = float(info["format"].get("duration") or vstream.get("duration") or 0.0)
    return {
        "duration": duration,
        "fps": fps,
        "width": int(vstream["width"]),
        "height": int(vstream["height"]),
        "video_codec": vstream.get("codec_name"),
        "has_audio": astream is not None,
        "audio_codec": astream.get("codec_name") if astream else None,
        "audio_sr": int(astream["sample_rate"]) if astream else None,
        "size_bytes": int(info["format"].get("size", 0)),
        "bit_rate": int(info["format"].get("bit_rate", 0) or 0),
    }


# --------------------------------------------------------------------------- #
# Signal helpers
# --------------------------------------------------------------------------- #
def robust_normalize(x: np.ndarray, lo_pct: float = 2.0, hi_pct: float = 98.0) -> np.ndarray:
    """Chuẩn hóa robust về [0, 1]: cắt theo phân vị 2%-98% để loại giá trị ngoại lai."""
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return x
    lo, hi = np.percentile(x, [lo_pct, hi_pct])
    if hi - lo < 1e-12:
        return np.zeros_like(x)
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)


def smooth(x: np.ndarray, sigma: float) -> np.ndarray:
    """Làm mượt Gaussian (sigma tính theo số bước thời gian)."""
    x = np.asarray(x, dtype=np.float64)
    if sigma <= 0 or x.size < 3:
        return x
    return gaussian_filter1d(x, sigma=sigma, mode="nearest")


def local_contrast(x: np.ndarray, window: int) -> np.ndarray:
    """Độ nổi bật so với nền cục bộ: x - median trượt (cửa sổ `window` bước), cắt âm về 0.

    Ý nghĩa: trận đấu luôn có tiếng bình luận/khán giả nền; khoảnh khắc highlight là lúc
    âm lượng *vọt lên so với xung quanh*, không phải lúc to tuyệt đối.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return x
    window = max(3, int(window) | 1)  # số lẻ
    base = median_filter(x, size=window, mode="nearest")
    return np.clip(x - base, 0.0, None)


def resample_to(values: np.ndarray, n: int) -> np.ndarray:
    """Nội suy tuyến tính một chuỗi về đúng n phần tử (để đồng bộ trục thời gian)."""
    values = np.asarray(values, dtype=np.float64)
    if values.size == n:
        return values
    if values.size == 0:
        return np.zeros(n)
    if values.size == 1:
        return np.full(n, values[0])
    src = np.linspace(0.0, 1.0, values.size)
    dst = np.linspace(0.0, 1.0, n)
    return np.interp(dst, src, values)


def fmt_time(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    m, s = divmod(seconds, 60)
    h, m = divmod(int(m), 60)
    return f"{h:d}:{m:02d}:{s:04.1f}" if h else f"{m:02d}:{s:04.1f}"
