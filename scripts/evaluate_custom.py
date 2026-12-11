"""Đánh giá trên video tự gán nhãn (vd: clip bóng đá/esports nhóm tự chọn).

Định dạng sample_data/ground_truth.json:
    {"ten_video.mp4": [[start_s, end_s], [start_s, end_s], ...], ...}
(đường dẫn video tương đối so với file JSON)

Chạy:
    python scripts/evaluate_custom.py --gt sample_data/ground_truth.json --preset football
Kết quả: results/custom_eval.csv + results/figures/custom_eval.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluate import interval_metrics, load_ground_truth  # noqa: E402
from src.pipeline import analyze, preset_params, select_highlights  # noqa: E402
from src.utils import setup_console  # noqa: E402

CONFIGS = {"Audio-only": (1.0, 0.0), "Video-only": (0.0, 1.0), "Multimodal Fusion": None}


def main():
    setup_console()
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", default=str(ROOT / "sample_data" / "ground_truth.json"))
    ap.add_argument("--preset", default="football")
    ap.add_argument("--target", type=float, default=None,
                    help="thời lượng highlight; mặc định = tổng thời lượng ground-truth của video")
    args = ap.parse_args()

    gt_all = load_ground_truth(args.gt)
    base_dir = Path(args.gt).parent
    rows = []
    for name, gt in gt_all.items():
        path = base_dir / name
        if not path.exists():
            print(f"!! Bỏ qua {name}: không tìm thấy file")
            continue
        a = analyze(path)
        for cfg, w in CONFIGS.items():
            p = preset_params(args.preset)
            if w is not None:
                p.w_audio, p.w_video = w
            p.target_duration = args.target or sum(e - s for s, e in gt)
            _, segs = select_highlights(a, p)
            m = interval_metrics([(s.start, s.end) for s in segs], gt, a.duration)
            rows.append(dict(video=name, config=cfg, w_audio=p.w_audio, **m))
            print(f"{name:30s} {cfg:18s} P={m['precision']:.3f} R={m['recall']:.3f} "
                  f"F1={m['f1']:.3f} IoU={m['iou']:.3f}")
    if not rows:
        print("Không có video nào để đánh giá.")
        return
    df = pd.DataFrame(rows)
    out = ROOT / "results"
    (out / "figures").mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "custom_eval.csv", index=False, float_format="%.4f")
    mean = df.groupby("config")[["precision", "recall", "f1", "iou"]].mean().loc[list(CONFIGS)]
    print("\nTrung bình:\n", mean.round(3).to_string())

    import matplotlib.pyplot as plt
    import numpy as np
    fig, ax = plt.subplots(figsize=(6, 3.2))
    x = np.arange(4)
    for i, (cfg, col) in enumerate(zip(CONFIGS, ("#257de0", "#f47230", "#00b894"))):
        ax.bar(x + (i - 1) * 0.27, mean.loc[cfg].values, width=0.25, color=col, label=cfg)
    ax.set_xticks(x, ["Precision", "Recall", "F1", "IoU"])
    ax.set_ylim(0, 1)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title(f"Video tự gán nhãn ({df.video.nunique()} video): Audio vs Video vs Fusion", loc="left", fontsize=10)
    fig.savefig(out / "figures" / "custom_eval.png", dpi=300, bbox_inches="tight")
    print("Đã lưu results/custom_eval.csv và results/figures/custom_eval.png")


if __name__ == "__main__":
    main()
