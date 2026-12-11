"""[Thành viên A] Nhánh Âm thanh: trích xuất đặc trưng "độ gay cấn" từ audio.

Liên hệ slide CS232:
  - [6] Lấy mẫu (sampling) & lượng tử hóa: audio được giải mã và *downsample* về 16 kHz mono.
  - [6] Biên độ (amplitude) -> năng lượng RMS, đổi sang dB.
  - [8] Miền thời gian vs miền tần số, Spectrogram, Mel-Spectrogram -> STFT, Spectral Flux,
        tỷ lệ năng lượng dải tần cao (1.5-4 kHz, đặc trưng tiếng hò reo / còi / vỗ tay).

Đầu ra: dict các chuỗi đặc trưng trên một trục thời gian chung (bước `hop_s` giây).
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

from .utils import DEFAULT_HOP_S, local_contrast, require_ffmpeg, robust_normalize

SR = 16_000          # tần số lấy mẫu sau khi downsample (Hz)
N_FFT = 1024         # cửa sổ STFT = 64 ms
HOP = 256            # bước STFT = 16 ms
HF_BAND = (1500.0, 4000.0)   # dải tần "hò reo"
CONTRAST_WINDOW_S = 60.0     # cửa sổ nền cục bộ để tính độ "vọt" âm lượng

# Trọng số mặc định khi gộp các đặc trưng âm thanh thành S_audio(t)
AUDIO_WEIGHTS = {"loudness": 0.30, "loud_contrast": 0.30, "flux": 0.20, "hf_energy": 0.20}


def load_audio(video_path: str | Path, sr: int = SR) -> np.ndarray:
    """Tách audio bằng FFmpeg: giải mã -> trộn mono -> resample `sr` Hz -> float32 [-1, 1].

    Đọc trực tiếp qua pipe (không tạo file tạm). Trả về mảng rỗng nếu video không có tiếng.
    """
    require_ffmpeg()
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(video_path),
        "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", "replace")
        if "does not contain any stream" in err or "Output file #0 does not contain" in err \
                or "matches no streams" in err:
            return np.zeros(0, dtype=np.float32)
        raise RuntimeError(f"FFmpeg tách audio lỗi: {err[-500:]}")
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def _stft_power(y: np.ndarray) -> np.ndarray:
    import librosa
    return np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP, center=True)) ** 2


def frame_features(y: np.ndarray, sr: int = SR) -> dict[str, np.ndarray]:
    """Đặc trưng ở mức khung STFT (16 ms): rms, spectral flux, hf_ratio."""
    import librosa

    power = _stft_power(y)                                   # (1 + N_FFT/2, T)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)

    # 1) Năng lượng RMS (miền thời gian) – biên độ trung bình bình phương
    rms = librosa.feature.rms(y=y, frame_length=N_FFT, hop_length=HOP, center=True)[0]

    # 2) Spectral flux trên Mel-spectrogram (log): tổng phần *tăng* năng lượng giữa 2 khung
    mel = librosa.feature.melspectrogram(S=power, sr=sr, n_mels=64)
    log_mel = librosa.power_to_db(mel, ref=np.max)
    diff = np.diff(log_mel, axis=1, prepend=log_mel[:, :1])
    flux = np.maximum(diff, 0.0).mean(axis=0)

    # 3) Tỷ lệ năng lượng dải 1.5–4 kHz trên tổng năng lượng (miền tần số)
    band = (freqs >= HF_BAND[0]) & (freqs <= HF_BAND[1])
    total = power.sum(axis=0) + 1e-10
    hf_ratio = power[band].sum(axis=0) / total

    n = min(len(rms), len(flux), len(hf_ratio))
    return {"rms": rms[:n], "flux": flux[:n], "hf_ratio": hf_ratio[:n]}


def _aggregate(frame_vals: np.ndarray, n_steps: int, frames_per_step: float, how: str = "mean") -> np.ndarray:
    out = np.zeros(n_steps)
    for i in range(n_steps):
        a = int(round(i * frames_per_step))
        b = max(a + 1, int(round((i + 1) * frames_per_step)))
        chunk = frame_vals[a:b]
        if chunk.size:
            out[i] = chunk.max() if how == "max" else chunk.mean()
    return out


def analyze_audio(
    video_path: str | Path,
    duration: float | None = None,
    hop_s: float = DEFAULT_HOP_S,
    weights: dict[str, float] | None = None,
    y: np.ndarray | None = None,
) -> dict:
    """Phân tích âm thanh của video, trả về đặc trưng theo trục thời gian bước `hop_s`.

    Returns:
        dict(timestamps, loudness_db, loudness, loud_contrast, flux, hf_ratio, hf_energy,
             audio_score, has_audio)
    """
    weights = weights or AUDIO_WEIGHTS
    if y is None:
        y = load_audio(video_path)
    if duration is None:
        duration = len(y) / SR
    n_steps = max(1, int(np.ceil(duration / hop_s)))
    timestamps = (np.arange(n_steps) + 0.5) * hop_s

    if y.size < N_FFT or float(np.abs(y).max(initial=0.0)) < 1e-6:
        zeros = np.zeros(n_steps)
        return {
            "timestamps": timestamps, "loudness_db": zeros - 80.0, "loudness": zeros,
            "loud_contrast": zeros, "flux": zeros, "hf_ratio": zeros, "hf_energy": zeros,
            "audio_score": zeros, "has_audio": False,
        }

    ff = frame_features(y)
    frames_per_step = hop_s * SR / HOP

    rms = _aggregate(ff["rms"], n_steps, frames_per_step)
    loudness_db = 20.0 * np.log10(rms + 1e-6)          # biên độ -> decibel (dBFS)
    flux = _aggregate(ff["flux"], n_steps, frames_per_step)
    hf_ratio = _aggregate(ff["hf_ratio"], n_steps, frames_per_step)

    loudness = robust_normalize(loudness_db)
    contrast_steps = int(CONTRAST_WINDOW_S / hop_s)
    loud_contrast = robust_normalize(local_contrast(loudness_db, contrast_steps))
    flux_n = robust_normalize(flux)
    # Tỷ lệ tần cao chỉ có ý nghĩa khi đủ to (tránh nhiễu nền lúc im lặng có hf_ratio cao)
    hf_energy = robust_normalize(hf_ratio * loudness)

    feats = {"loudness": loudness, "loud_contrast": loud_contrast, "flux": flux_n, "hf_energy": hf_energy}
    wsum = sum(weights.values()) or 1.0
    audio_score = sum(weights[k] * feats[k] for k in weights) / wsum

    return {
        "timestamps": timestamps,
        "loudness_db": loudness_db,
        "loudness": loudness,
        "loud_contrast": loud_contrast,
        "flux": flux_n,
        "hf_ratio": hf_ratio,
        "hf_energy": hf_energy,
        "audio_score": robust_normalize(audio_score),
        "has_audio": True,
    }


def mel_spectrogram_db(y: np.ndarray, sr: int = SR, n_mels: int = 64, max_cols: int = 2000):
    """Mel-spectrogram (dB) để hiển thị trên giao diện; giảm số cột để vẽ nhanh.

    Returns: (S_db [n_mels, T'], times [T'], mel_freqs [n_mels])
    """
    import librosa

    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP, n_mels=n_mels)
    s_db = librosa.power_to_db(mel, ref=np.max)
    times = librosa.frames_to_time(np.arange(s_db.shape[1]), sr=sr, hop_length=HOP)
    if s_db.shape[1] > max_cols:
        step = int(np.ceil(s_db.shape[1] / max_cols))
        cut = (s_db.shape[1] // step) * step
        s_db = s_db[:, :cut].reshape(n_mels, -1, step).mean(axis=2)
        times = times[:cut:step]
    freqs = librosa.mel_frequencies(n_mels=n_mels, fmax=sr / 2)
    return s_db, times, freqs
