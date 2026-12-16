"""[Thành viên A] Đánh giá định lượng.

1. Metric trên khoảng thời gian (dùng cho video tự gán nhãn, format ground_truth.json):
     Precision, Recall, F1 (theo thời lượng chồng lấp), Temporal IoU, Compression Ratio.
2. Benchmark highlight thể thao: Olympic Highlights v1.1 (M. Rodrigo, C. Cuevas, N. García – UPM).
     - Nhãn theo frame: Highlight (HL), Uncertainty (UN: dải dung sai 15 frame trước, 30 frame sau mỗi highlight),
       Not a highlight (NHL).
     - P/R/F1 theo frame, bỏ frame UN (giao thức không xét danh tính của Olympic Highlights).
     - P/R/F1 theo lượt thi: ghép 1-1 theo thứ tự thời gian với lượt chưa ghép có IoU lớn nhất, IoU >= 0.3.
       Giao thức gốc còn yêu cầu đúng tên vận động viên; pipeline không nhận diện người nên bỏ điều kiện này.
     - AP theo frame (nhóm bổ sung): đo thứ tự điểm S(t), không phụ thuộc ngưỡng cắt.
     Mỗi metric tính trên từng video rồi lấy trung bình các video.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from .fusion_cutter import segments_to_mask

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
    """Chia fold phân tầng theo môn (Olympic Highlights: mỗi fold có 1 video / môn): {video_id: fold}.

    repeat = 0 chia theo thứ tự tên; repeat >= 1 xáo trộn trong từng môn (tái lập được). Chạy nhiều lần chia
    để biết điểm CV dao động bao nhiêu, vì với 20 video một lần chia duy nhất có thể may hoặc rủi.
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
# Nhãn theo frame: Olympic Highlights
# --------------------------------------------------------------------------- #
HL, NHL, UN = 1, 0, -1
EVENT_CODES = {"Highlight": HL, "Not a highlight": NHL, "Uncertainty": UN}


def load_annotation_csv(path: str | Path) -> list[tuple[int, int, int]]:
    """Đọc file nhãn: các dòng (loại, frame đầu, frame cuối) – frame cuối được tính vào đoạn."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        return [(EVENT_CODES[r["Event type"].strip()], int(r["First frame"]), int(r["Last frame"]))
                for r in csv.DictReader(f)]


@dataclass
class SportVideo:
    video_id: str
    sport: str
    path: Path | None
    fps: float                              # fps gốc mà chỉ số frame trong nhãn dựa vào
    events: list[tuple[int, int, int]]      # (HL | NHL | UN, frame đầu, frame cuối)
    competition: str = ""                   # giải đấu (vd: "World Championships London 2017")

    @property
    def n_frames(self) -> int:
        return max((b for _, _, b in self.events), default=-1) + 1

    def frame_labels(self) -> np.ndarray:
        """Nhãn từng frame. Tô theo thứ tự NHL -> UN -> HL: dải UN chồng lên lượt thi kế tiếp không che mất lượt đó.
        Frame không thuộc dòng nào được coi là UN (bỏ qua khi chấm)."""
        labels = np.full(self.n_frames, UN, np.int8)
        for code in (NHL, UN, HL):
            for c, a, b in self.events:
                if c == code:
                    labels[a: b + 1] = code
        return labels

    def step_labels(self, n_steps: int, hop_s: float) -> np.ndarray:
        """Nhãn trên trục thời gian bước hop_s: lấy nhãn của frame nằm giữa bước (ngoài phạm vi nhãn -> UN)."""
        labels = self.frame_labels()
        centre = ((np.arange(n_steps) + 0.5) * hop_s * self.fps).astype(int)
        out = np.full(n_steps, UN, np.int8)
        ok = centre < len(labels)
        out[ok] = labels[centre[ok]]
        return out

    def highlights_s(self) -> list[tuple[float, float]]:
        """Các lượt thi (Highlight) theo giây: [frame đầu / fps, (frame cuối + 1) / fps)."""
        return [(a / self.fps, (b + 1) / self.fps) for c, a, b in self.events if c == HL]


def find_olympic_root(base: str | Path) -> Path:
    base = Path(base)
    for p in [base, *sorted(base.rglob("*"))]:
        if p.is_dir() and (p / "videos.csv").exists():
            return p
    raise FileNotFoundError(f"Không tìm thấy Olympic Highlights (videos.csv) trong {base}")


def load_olympic(root: str | Path) -> list[SportVideo]:
    """Olympic Highlights v1.1: videos.csv + <Môn>/<tên>.csv; video tải về đặt ở <root>/videos/<tên>.mp4."""
    root = find_olympic_root(root)
    videos = []
    with open(root / "videos.csv", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            gt = root / row["sport"] / row["ground_truth_file"]
            vid = Path(row["ground_truth_file"]).stem
            videos.append(SportVideo(video_id=vid, sport=row["sport"], path=root / "videos" / f"{vid}.mp4",
                                     fps=float(row["fps"]), events=load_annotation_csv(gt),
                                     competition=row.get("competition", "")))
    videos.sort(key=lambda v: (v.sport, v.video_id))
    return videos


def holdout_split(videos: list[SportVideo], competition: str) -> tuple[list[SportVideo], list[SportVideo]]:
    """Tách tập test là mọi video của một giải đấu, phần còn lại để huấn luyện.

    Giữ nguyên cả giải: mô hình học cả cách nhà đài quay và cắt cảnh, nên video cùng giải nằm ở tập huấn luyện sẽ làm
    điểm test cao hơn thực tế."""
    test = [v for v in videos if v.competition == competition]
    if not test:
        raise ValueError(f"Không có video nào của giải '{competition}'")
    return [v for v in videos if v.competition != competition], test


# --------------------------------------------------------------------------- #
# Metric của benchmark thể thao
# --------------------------------------------------------------------------- #
def frame_prf(pred: np.ndarray, labels: np.ndarray) -> tuple[float, float, float]:
    """P/R/F1 theo frame, bỏ các frame UN."""
    labels = np.asarray(labels)
    keep = labels != UN
    return f1_overlap(np.asarray(pred, bool)[keep], labels[keep] == HL)


def average_precision(score: np.ndarray, labels: np.ndarray) -> float:
    """AP của điểm số với nhãn HL/NHL (bỏ UN). NaN nếu video không có highlight nào."""
    from sklearn.metrics import average_precision_score
    labels = np.asarray(labels)
    keep = labels != UN
    y = labels[keep] == HL
    if not y.any():
        return float("nan")
    return float(average_precision_score(y, np.asarray(score, float)[keep]))


def _iou(a: tuple[float, float], b: tuple[float, float]) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = (a[1] - a[0]) + (b[1] - b[0]) - inter
    return inter / union if union > 0 else 0.0


def event_prf(pred, gt, iou_thr: float = 0.3) -> tuple[float, float, float]:
    """P/R/F1 theo lượt thi: duyệt đoạn dự đoán theo thời gian, ghép với lượt chưa ghép có IoU lớn nhất (>= ngưỡng)."""
    used: set[int] = set()
    tp = 0
    for p in sorted(pred):
        best, best_iou = None, iou_thr
        for j, g in enumerate(gt):
            iou = _iou(p, g)
            if j not in used and iou >= best_iou and (best is None or iou > best_iou):
                best, best_iou = j, iou
        if best is not None:
            used.add(best)
            tp += 1
    prec = tp / len(pred) if len(pred) else 0.0
    rec = tp / len(gt) if len(gt) else 0.0
    f = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return prec, rec, f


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


def sports_scores(score: np.ndarray, video: SportVideo, hop_s: float, budget_s: float | None = None) -> dict:
    """Mọi metric của 1 video từ điểm S(t) theo bước hop_s.

    Ngân sách mặc định = tổng thời lượng highlight thật (giống evaluate_custom.py). Dự đoán theo bước được trải ra
    từng frame gốc để chấm ở đúng độ phân giải của nhãn.
    """
    score = np.asarray(score, float)
    gt = video.highlights_s()
    budget = sum(e - s for s, e in gt) if budget_s is None else budget_s
    mask = select_budget(score, hop_s, budget)
    segments = mask_segments(mask, hop_s)

    labels = video.frame_labels()
    step_of_frame = np.minimum((np.arange(len(labels)) / video.fps / hop_s).astype(int), len(score) - 1)
    p, r, f = frame_prf(mask[step_of_frame], labels)
    ep, er, ef = event_prf(segments, gt)
    return {"precision": p, "recall": r, "f1": f, "ev_precision": ep, "ev_recall": er, "ev_f1": ef,
            "ap": average_precision(score[step_of_frame], labels), "n_segments": len(segments)}
