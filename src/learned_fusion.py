"""Learned Fusion – mô hình AI học cách kết hợp đặc trưng Âm thanh + Hình ảnh.

Thay vì đặt tay trọng số w_a, w_v, ta học một hàm f: x(t) -> độ quan trọng(t) từ nhãn của con người
(TVSum: 20 người chấm / video). Đây là "early fusion" ở mức đặc trưng (feature-level fusion),
đối chiếu với "late fusion" ở mức điểm số của `fusion_cutter.fuse_scores`.

Mô hình (đều chạy CPU, huấn luyện vài giây):
  - Ridge Regression: tuyến tính, hệ số đọc được -> giải thích được "đặc trưng nào quan trọng".
  - HistGradientBoosting: cây quyết định tăng cường, học được tương tác phi tuyến giữa 2 modality.
Nhãn: thứ hạng (percentile) điểm trung bình của 20 người trong từng video (`make_target`).

Liên hệ Mục tiêu 3 của môn học: "Tích hợp các dạng dữ liệu vào việc xây dựng các mô hình AI".
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .utils import robust_normalize, smooth

AUDIO_FEATURES = ["loudness", "loud_contrast", "flux", "hf_energy"]
VIDEO_FEATURES = ["object_motion", "camera_motion", "shot_density", "hist_diff", "ecr"]
CONTEXT_SIGMAS_S = (2.0, 8.0)   # thêm ngữ cảnh thời gian: làm mượt ở 2 thang (ngắn / dài)

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "learned_fusion.joblib"


def feature_names(include_audio: bool = True, include_video: bool = True) -> list[str]:
    base = (AUDIO_FEATURES if include_audio else []) + (VIDEO_FEATURES if include_video else [])
    names = list(base)
    for s in CONTEXT_SIGMAS_S:
        names += [f"{b}@{s:g}s" for b in base]
    return names


def build_features(audio: dict, video: dict, hop_s: float, include_audio=True, include_video=True) -> np.ndarray:
    """Ma trận đặc trưng (n_steps, d). Mỗi đặc trưng đã chuẩn hóa robust trong phạm vi từng video."""
    n = min(len(audio["timestamps"]), len(video["timestamps"]))
    cols = []
    if include_audio:
        cols += [np.asarray(audio[k][:n], float) for k in AUDIO_FEATURES]
    if include_video:
        for k in VIDEO_FEATURES:
            v = np.asarray(video[k][:n], float)
            cols.append(robust_normalize(v) if k in ("hist_diff", "ecr") else v)
    base = np.stack(cols, axis=1)
    ctx = [np.stack([smooth(base[:, j], s / hop_s) for j in range(base.shape[1])], axis=1)
           for s in CONTEXT_SIGMAS_S]
    return np.concatenate([base, *ctx], axis=1)


def make_model(kind: str = "gbm", seed: int = 0):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if kind == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    # Regularize mạnh (lá >= 200 mẫu, sâu 3): chỉ 50 video -> tránh học thuộc nhiễu của từng video.
    # Siêu tham số chọn bằng 5-fold CV trên TVSum (xem báo cáo, mục 4).
    return HistGradientBoostingRegressor(max_iter=150, max_depth=3, learning_rate=0.05,
                                         min_samples_leaf=200, random_state=seed)


def make_target(mean_user_score: np.ndarray) -> np.ndarray:
    """Nhãn huấn luyện: thứ hạng (percentile) của điểm trung bình 20 người trong từng video.

    Dùng thứ hạng thay vì giá trị tuyệt đối vì mỗi video/người chấm dùng thang 1–5 khác nhau;
    điều ta cần là *đoạn nào quan trọng hơn đoạn nào* trong cùng video.
    """
    from scipy.stats import rankdata
    return rankdata(mean_user_score) / len(mean_user_score)


def predict_score(model, X: np.ndarray, hop_s: float, sigma_s: float = 1.5) -> np.ndarray:
    return robust_normalize(smooth(model.predict(X), sigma_s / hop_s), 0.0, 100.0)


def save_model(model, meta: dict, path: Path = MODEL_PATH) -> Path:
    import joblib
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "meta": meta}, path)
    return path


def load_model(path: Path = MODEL_PATH):
    import joblib
    if not Path(path).exists():
        return None
    return joblib.load(path)
