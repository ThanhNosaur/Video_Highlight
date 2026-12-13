"""[Thành viên A] Đánh giá định lượng.

1. Metric trên khoảng thời gian (dùng cho video tự gán nhãn, format ground_truth.json):
     Precision, Recall, F1 (theo thời lượng chồng lấp), Temporal IoU, Compression Ratio.
2. Giao thức benchmark TVSum (Song et al., CVPR 2015) – dataset được nhắc trong slide [14]:
     - 50 video, 10 thể loại, mỗi video 20 người chấm điểm quan trọng 1–5 cho từng đoạn 2 s.
     - F-score: tóm tắt máy (knapsack 15%) so với tóm tắt của từng người (knapsack 15% trên cùng shot),
       lấy trung bình trên 20 người (Zhang et al., ECCV 2016).
     - Kendall τ / Spearman ρ giữa điểm dự đoán và điểm của từng người (Otani et al., CVPR 2019),
       vì F-score knapsack bị biết là ít nhạy với chất lượng điểm số.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, spearmanr, wilcoxon

from .fusion_cutter import select_by_knapsack, segments_to_mask

# --------------------------------------------------------------------------- #
# Metric cơ bản
# --------------------------------------------------------------------------- #
def f1_overlap(pred_mask: np.ndarray, gt_mask: np.ndarray) -> tuple[float, float, float]:
    """Precision/Recall/F1 theo số bước thời gian chồng lấp giữa 2 mask nhị phân."""
    pred_mask = np.asarray(pred_mask, bool)
    gt_mask = np.asarray(gt_mask, bool)
    n = min(len(pred_mask), len(gt_mask))
    pred_mask, gt_mask = pred_mask[:n], gt_mask[:n]
    tp = float(np.sum(pred_mask & gt_mask))
    p = tp / pred_mask.sum() if pred_mask.sum() else 0.0
    r = tp / gt_mask.sum() if gt_mask.sum() else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def temporal_iou(pred, gt, duration: float, hop_s: float = 0.1) -> float:
    """IoU theo thời gian giữa 2 tập khoảng [(start, end), ...]."""
    n = int(np.ceil(duration / hop_s))
    a = segments_to_mask(pred, n, hop_s)
    b = segments_to_mask(gt, n, hop_s)
    union = np.sum(a | b)
    return float(np.sum(a & b) / union) if union else 0.0


def interval_metrics(pred, gt, duration: float, hop_s: float = 0.1) -> dict:
    n = int(np.ceil(duration / hop_s))
    pm, gm = segments_to_mask(pred, n, hop_s), segments_to_mask(gt, n, hop_s)
    p, r, f = f1_overlap(pm, gm)
    pred_len = float(pm.sum() * hop_s)
    return {"precision": p, "recall": r, "f1": f, "iou": temporal_iou(pred, gt, duration, hop_s),
            "highlight_s": pred_len, "compression_ratio": duration / pred_len if pred_len else float("inf")}


def load_ground_truth(path: str | Path) -> dict[str, list[tuple[float, float]]]:
    """Format: {"video.mp4": [[start_s, end_s], ...], ...}"""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {k: [tuple(map(float, iv)) for iv in v] for k, v in data.items() if not k.startswith("_")}


# --------------------------------------------------------------------------- #
# Cross-validation lặp lại & kiểm định
# --------------------------------------------------------------------------- #
def assign_folds(categories: dict[str, str], repeat: int = 0, n_folds: int = 5) -> dict[str, int]:
    """Chia fold phân tầng theo thể loại (mỗi fold có 1 video / thể loại với TVSum): {video_id: fold}.

    repeat = 0 chia theo thứ tự tên; repeat >= 1 xáo trộn trong từng thể loại (tái lập được). Chạy nhiều lần chia
    để biết điểm CV dao động bao nhiêu, vì với 50 video một lần chia duy nhất có thể may hoặc rủi.
    """
    rng = np.random.default_rng(repeat)
    folds = {}
    for cat in sorted(set(categories.values())):
        vids = sorted(v for v, c in categories.items() if c == cat)
        if repeat:
            rng.shuffle(vids)
        folds.update({v: i % n_folds for i, v in enumerate(vids)})
    return folds


def paired_test(a, b, n_boot: int = 10_000) -> dict:
    """So sánh 2 phương pháp theo cặp trên cùng tập video: hiệu trung bình a - b, khoảng tin cậy 95% (bootstrap
    theo video), p-value Wilcoxon signed-rank và số video a thắng."""
    d = np.asarray(a, float) - np.asarray(b, float)
    boot = d[np.random.default_rng(0).integers(0, len(d), (n_boot, len(d)))].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"diff": float(d.mean()), "ci_low": float(lo), "ci_high": float(hi),
            "p_value": float(wilcoxon(d).pvalue), "wins": int((d > 0).sum()), "n": len(d)}


# --------------------------------------------------------------------------- #
# TVSum
# --------------------------------------------------------------------------- #
TVSUM_CATEGORIES = {
    "VT": "Changing Vehicle Tire", "VU": "Getting Vehicle Unstuck", "GA": "Grooming an Animal",
    "MS": "Making Sandwich", "PK": "Parkour", "PR": "Parade", "FM": "Flash Mob Gathering",
    "BK": "Bee Keeping", "BT": "Attempting Bike Tricks", "DS": "Dog Show",
}


@dataclass
class TVSumVideo:
    video_id: str
    category: str
    title: str
    path: Path
    user_scores: np.ndarray     # (20, n_frames) điểm 1–5 theo từng frame

    def step_scores(self, fps: float, n_steps: int, hop_s: float) -> np.ndarray:
        """Đưa điểm từng frame về trục thời gian bước hop_s: (20, n_steps)."""
        n_frames = self.user_scores.shape[1]
        step_idx = np.minimum((np.arange(n_frames) / fps / hop_s).astype(int), n_steps - 1)
        out = np.zeros((self.user_scores.shape[0], n_steps))
        cnt = np.bincount(step_idx, minlength=n_steps).astype(float)
        for u in range(self.user_scores.shape[0]):
            out[u] = np.bincount(step_idx, weights=self.user_scores[u], minlength=n_steps)
        filled = cnt > 0
        out[:, filled] /= cnt[filled]
        # các bước không có frame (hiếm, ở cuối video) -> lấy giá trị bước trước
        for i in np.flatnonzero(~filled):
            out[:, i] = out[:, i - 1] if i > 0 else 1.0
        return out


def find_tvsum_root(base: str | Path) -> Path:
    base = Path(base)
    for p in [base, *base.rglob("*")]:
        if p.is_dir() and (p / "data" / "ydata-tvsum50-anno.tsv").exists():
            return p
    raise FileNotFoundError(f"Không tìm thấy TVSum (ydata-tvsum50-anno.tsv) trong {base}")


def load_tvsum(root: str | Path) -> list[TVSumVideo]:
    root = find_tvsum_root(root)
    info = {}
    with open(root / "data" / "ydata-tvsum50-info.tsv", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            info[row["video_id"]] = row
    scores: dict[str, list[np.ndarray]] = {}
    cats: dict[str, str] = {}
    with open(root / "data" / "ydata-tvsum50-anno.tsv", encoding="utf-8") as f:
        for line in f:
            vid, cat, s = line.rstrip("\n").split("\t")
            scores.setdefault(vid, []).append(np.array([float(x) for x in s.split(",")]))
            cats[vid] = cat
    videos = []
    for vid, rows in scores.items():
        n = min(len(r) for r in rows)
        videos.append(TVSumVideo(
            video_id=vid, category=cats[vid], title=info.get(vid, {}).get("title", vid),
            path=root / "video" / f"{vid}.mp4", user_scores=np.stack([r[:n] for r in rows]),
        ))
    videos.sort(key=lambda v: (v.category, v.video_id))
    return videos


def user_summaries(user_steps: np.ndarray, hop_s: float, shots, budget: float = 0.15) -> np.ndarray:
    """Tóm tắt nhị phân của từng người (knapsack trên cùng tập shot): (n_users, n_steps)."""
    return np.stack([select_by_knapsack(u, hop_s, shots, budget) for u in user_steps])


def tvsum_scores(pred_score: np.ndarray, user_steps: np.ndarray, hop_s: float, shots,
                 budget: float = 0.15, user_masks: np.ndarray | None = None) -> dict:
    """F-score (trung bình theo người) + Kendall τ + Spearman ρ (trung bình theo người)."""
    n = min(len(pred_score), user_steps.shape[1])
    pred_score, user_steps = pred_score[:n], user_steps[:, :n]
    if user_masks is None:
        user_masks = user_summaries(user_steps, hop_s, shots, budget)
    pred_mask = select_by_knapsack(pred_score, hop_s, shots, budget)
    prf = np.array([f1_overlap(pred_mask, m[:n]) for m in user_masks])
    taus, rhos = [], []
    for u in user_steps:
        if np.std(pred_score) < 1e-12 or np.std(u) < 1e-12:
            taus.append(0.0)
            rhos.append(0.0)
            continue
        taus.append(kendalltau(pred_score, u).statistic)
        rhos.append(spearmanr(pred_score, u).statistic)
    return {
        "precision": float(prf[:, 0].mean()), "recall": float(prf[:, 1].mean()),
        "f1": float(prf[:, 2].mean()), "f1_max": float(prf[:, 2].max()),
        "kendall": float(np.nanmean(taus)), "spearman": float(np.nanmean(rhos)),
    }


def human_upper_bound(user_steps: np.ndarray, hop_s: float, shots, budget: float = 0.15) -> dict:
    """Leave-one-out giữa người với người: mỗi người được chấm như một "mô hình" so với 19 người còn lại."""
    masks = user_summaries(user_steps, hop_s, shots, budget)
    res = []
    for u in range(user_steps.shape[0]):
        others = np.delete(np.arange(user_steps.shape[0]), u)
        r = tvsum_scores(user_steps[u], user_steps[others], hop_s, shots, budget, masks[others])
        res.append(r)
    return {k: float(np.mean([r[k] for r in res])) for k in res[0]}
