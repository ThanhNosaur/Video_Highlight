"""Benchmark trên TVSum: Audio-only vs Video-only vs Multimodal Fusion (heuristic & learned).

Chạy:
    python scripts/run_benchmark.py --tvsum data/tvsum50     (lần đầu ~5-10 phút để trích đặc trưng)

Kết quả:
    results/tvsum_summary.csv, results/tvsum_per_video.csv, results/tvsum_per_category.csv,
    results/tvsum_weight_sweep.csv, results/tvsum_feature_ablation.csv, results/figures/*.png
    results/tvsum_repeated_cv.csv    (điểm trung bình của từng lần chia fold)
    results/tvsum_significance.csv   (so sánh theo cặp: hiệu, khoảng tin cậy 95%, p Wilcoxon)
    models/learned_fusion.joblib   (mô hình GBM huấn luyện trên toàn bộ 50 video cho Web Demo)
"""
from __future__ import annotations

import argparse
import sys
import warnings
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluate import (TVSUM_CATEGORIES, assign_folds, human_upper_bound, load_tvsum, paired_test,  # noqa: E402
                          tvsum_scores, user_summaries)
from src.fusion_cutter import fuse_scores, shot_segments  # noqa: E402
from src.learned_fusion import build_features, feature_names, make_model, make_target, predict_score, save_model  # noqa: E402
from src.pipeline import analyze  # noqa: E402
from src.utils import robust_normalize, smooth  # noqa: E402
from src.utils import setup_console  # noqa: E402

RESULTS = ROOT / "results"
FIG = RESULTS / "figures"
N_FOLDS = 5
N_REPEATS = 20          # số lần chia fold khác nhau; báo cáo trung bình ± độ lệch chuẩn giữa các lần
METRICS = ["precision", "recall", "f1", "kendall", "spearman"]
SIGMA_S = 1.5
WEIGHT_GRID = np.round(np.linspace(0, 1, 11), 2)

# Màu theo modality (cố định, không đổi theo thứ hạng)
C_AUDIO, C_VIDEO, C_FUSION, C_BASE, C_HUMAN = "#257de0", "#f47230", "#00b894", "#b5b5b5", "#666666"
CAT_VI = {"BK": "Nuôi\nong", "BT": "Xe đạp\nmạo hiểm", "DS": "Dog\nshow", "FM": "Flash\nmob", "GA": "Chải lông\nthú cưng",
          "MS": "Làm\nsandwich", "PK": "Parkour", "PR": "Diễu\nhành", "VT": "Thay\nlốp xe", "VU": "Kéo xe\nsa lầy"}


def _analyze_one(path: str):
    import cv2
    cv2.setNumThreads(2)      # nhiều tiến trình song song -> giới hạn luồng nội bộ của OpenCV
    a = analyze(path)
    return path, a


def extract_all(videos, workers: int):
    out = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_analyze_one, str(v.path)): v.video_id for v in videos}
        for i, f in enumerate(as_completed(futs), 1):
            vid = futs[f]
            _, a = f.result()
            out[vid] = a
            t = a.timings
            print(f"  [{i:2d}/{len(videos)}] {vid}  {a.duration:6.1f}s  "
                  f"audio {t.get('audio_s', 0):5.1f}s  video {t.get('video_s', 0):5.1f}s", flush=True)
    return out


def fused(a, w_a):
    n = a.n_steps
    return fuse_scores(a.audio["audio_score"][:n], a.video["visual_score"][:n], w_a, 1 - w_a,
                       sigma_steps=SIGMA_S / a.hop_s, has_audio=bool(a.audio.get("has_audio", True)))


def main():
    setup_console()
    warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
    ap = argparse.ArgumentParser()
    ap.add_argument("--tvsum", default=str(ROOT / "data" / "tvsum50"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--repeats", type=int, default=N_REPEATS, help="số lần lặp lại 5-fold CV")
    ap.add_argument("--limit", type=int, default=0, help="chỉ chạy N video đầu (debug)")
    args = ap.parse_args()

    RESULTS.mkdir(exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    videos = load_tvsum(args.tvsum)
    if args.limit:
        videos = videos[: args.limit]
    print(f"TVSum: {len(videos)} video")

    t0 = time.perf_counter()
    analyses = extract_all(videos, args.workers)
    print(f"Trích đặc trưng xong trong {time.perf_counter() - t0:.0f}s")

    # ---------- Chuẩn bị nhãn theo trục thời gian 0.5 s ----------
    data = {}
    for k, v in enumerate(videos):
        a = analyses[v.video_id]
        n, hop = a.n_steps, a.hop_s
        fps_eff = v.user_scores.shape[1] / a.duration
        users = v.step_scores(fps_eff, n, hop)
        shots = shot_segments(a.video["cut_times"], a.duration)
        data[v.video_id] = dict(
            video=v, a=a, users=users, shots=shots, masks=user_summaries(users, hop, shots),
            target=make_target(users.mean(axis=0)),
        )
    categories = {vid: d["video"].category for vid, d in data.items()}
    splits = [assign_folds(categories, r, N_FOLDS) for r in range(args.repeats)]

    def score_video(vid, pred):
        d = data[vid]
        return tvsum_scores(pred, d["users"], d["a"].hop_s, d["shots"], user_masks=d["masks"])

    rows = []
    cv_rows = []      # điểm từng video ở từng lần chia fold (chỉ các phương pháp có huấn luyện / chọn tham số)

    def add(method, group, vid, pred):
        r = score_video(vid, pred)
        rows.append(dict(method=method, group=group, video_id=vid, category=categories[vid], **r))

    def add_cv_mean(method, group):
        """Điểm của mỗi video = trung bình qua các lần chia fold."""
        m = pd.DataFrame([r for r in cv_rows if r["method"] == method])
        for vid, r in m.drop(columns=["method", "repeat"]).groupby("video_id").mean().iterrows():
            rows.append(dict(method=method, group=group, video_id=vid, category=categories[vid], **r))

    # ---------- Baselines ----------
    print("Đánh giá baselines & heuristic…")
    rng = np.random.default_rng(0)
    for vid, d in data.items():
        n = d["a"].n_steps
        rand = [score_video(vid, rng.random(n)) for _ in range(10)]
        rows.append(dict(method="Random", group="baseline", video_id=vid, category=d["video"].category,
                         **{k: float(np.mean([r[k] for r in rand])) for k in rand[0]}))
        hub = human_upper_bound(d["users"], d["a"].hop_s, d["shots"])
        rows.append(dict(method="Human (leave-one-out)", group="human", video_id=vid,
                         category=d["video"].category, **hub))

    # ---------- Heuristic: audio-only / video-only / fusion ----------
    sweep = []
    for w in WEIGHT_GRID:
        for vid, d in data.items():
            r = score_video(vid, fused(d["a"], w))
            sweep.append(dict(w_audio=w, video_id=vid, **r))
    sweep = pd.DataFrame(sweep)
    sweep.groupby("w_audio")[["f1", "kendall", "spearman"]].mean().reset_index().to_csv(
        RESULTS / "tvsum_weight_sweep.csv", index=False)

    for vid, d in data.items():
        add("Audio-only (heuristic)", "audio", vid, fused(d["a"], 1.0))
        add("Video-only (heuristic)", "video", vid, fused(d["a"], 0.0))
        add("Fusion 0.5/0.5 (heuristic)", "fusion", vid, fused(d["a"], 0.5))
    # Fusion với w_a chọn bằng cross-validation (chọn trên 4 fold, đánh giá trên fold còn lại)
    by_w = sweep.set_index(["w_audio", "video_id"]).to_dict("index")
    chosen_w = []
    for rep, split in enumerate(splits):
        fold = sweep["video_id"].map(split)
        for f in range(N_FOLDS):
            w = float(sweep[fold != f].groupby("w_audio")["kendall"].mean().idxmax())
            chosen_w.append(w)
            for vid in (v for v in data if split[v] == f):
                cv_rows.append(dict(method="Fusion w tuned-CV (heuristic)", repeat=rep, video_id=vid, **by_w[w, vid]))
    add_cv_mean("Fusion w tuned-CV (heuristic)", "fusion")
    print("  w_audio được chọn (số lần):", pd.Series(chosen_w).value_counts().sort_index().to_dict())

    # ---------- Learned fusion (cross-validation 5 fold theo video) ----------
    print(f"Huấn luyện Learned Fusion ({N_FOLDS}-fold CV × {args.repeats} lần chia)…")
    configs = [
        ("Learned GBM – Audio feats", "audio", "gbm", True, False),
        ("Learned GBM – Video feats", "video", "gbm", False, True),
        ("Learned Ridge – Video feats", "video", "ridge", False, True),
        ("Learned Ridge – Audio+Video", "fusion", "ridge", True, True),
        ("Learned GBM – Audio+Video", "fusion", "gbm", True, True),
    ]
    cv_preds: dict[str, dict[str, np.ndarray]] = {}      # dự đoán ở lần chia đầu tiên (vẽ ví dụ)
    feats = {cfg[0]: {vid: build_features(d["a"].audio, d["a"].video, d["a"].hop_s, cfg[3], cfg[4])
                      for vid, d in data.items()} for cfg in configs}
    for name, group, kind, inc_a, inc_v in configs:
        for rep, split in enumerate(splits):
            for f in range(N_FOLDS):
                tr = [vid for vid in data if split[vid] != f]
                X = np.concatenate([feats[name][v] for v in tr])
                y = np.concatenate([data[v]["target"][: len(feats[name][v])] for v in tr])
                model = make_model(kind, seed=rep).fit(X, y)
                for vid in (v for v in data if split[v] == f):
                    pred = predict_score(model, feats[name][vid], data[vid]["a"].hop_s, SIGMA_S)
                    if rep == 0:
                        cv_preds.setdefault(name, {})[vid] = pred
                    cv_rows.append(dict(method=name, repeat=rep, video_id=vid, **score_video(vid, pred)))
        add_cv_mean(name, group)
        print(f"  xong {name} ({time.perf_counter() - t0:.0f}s)", flush=True)

    # ---------- Ablation từng đặc trưng đơn lẻ ----------
    abl = []
    single = {"loudness": "audio", "loud_contrast": "audio", "flux": "audio", "hf_energy": "audio",
              "object_motion": "video", "camera_motion": "video", "shot_density": "video",
              "hist_diff": "video", "ecr": "video"}
    for feat, mod in single.items():
        for vid, d in data.items():
            src = d["a"].audio if mod == "audio" else d["a"].video
            pred = robust_normalize(smooth(np.asarray(src[feat][: d["a"].n_steps], float), SIGMA_S / d["a"].hop_s))
            abl.append(dict(feature=feat, modality=mod, video_id=vid, **score_video(vid, pred)))
    abl = pd.DataFrame(abl)
    object_motion = abl[abl["feature"] == "object_motion"].set_index("video_id")
    abl = abl.groupby(["feature", "modality"])[["f1", "kendall", "spearman"]].mean()
    abl.sort_values("kendall", ascending=False).reset_index().to_csv(RESULTS / "tvsum_feature_ablation.csv", index=False)

    # ---------- Tổng hợp ----------
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "tvsum_per_video.csv", index=False)
    order = list(dict.fromkeys(df["method"]))
    summ = df.groupby("method")[METRICS].agg(["mean", "std"])      # std: giữa các video
    summ = summ.loc[order]
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    by_split = pd.DataFrame(cv_rows).groupby(["method", "repeat"])[METRICS].mean()
    split_std = by_split.groupby("method").std()                     # độ lệch chuẩn giữa các lần chia fold
    for m in ("f1", "kendall", "spearman"):
        summ[f"{m}_split_std"] = split_std[m]                        # trống nếu phương pháp không cần huấn luyện
    by_split.reset_index().to_csv(RESULTS / "tvsum_repeated_cv.csv", index=False, float_format="%.4f")
    summ.reset_index().to_csv(RESULTS / "tvsum_summary.csv", index=False, float_format="%.4f")
    cat = df.pivot_table(index="category", columns="method", values="f1", aggfunc="mean")[order]
    cat.index = [f"{c} – {TVSUM_CATEGORIES.get(c, c)}" for c in cat.index]
    cat.to_csv(RESULTS / "tvsum_per_category.csv", float_format="%.4f")
    cat_tau = df.pivot_table(index="category", columns="method", values="kendall", aggfunc="mean")[order]
    cat_tau.to_csv(RESULTS / "tvsum_per_category_kendall.csv", float_format="%.4f")

    # ---------- So sánh theo cặp trên cùng các video ----------
    gbm, gbm_v = "Learned GBM – Audio+Video", "Learned GBM – Video feats"
    ridge_av, ridge_v, video = "Learned Ridge – Audio+Video", "Learned Ridge – Video feats", "Video-only (heuristic)"
    per_video = {m: g.set_index("video_id") for m, g in df.groupby("method")}
    per_video["object_motion (1 đặc trưng)"] = object_motion
    tests = []
    for a, b in ((video, "Random"), (gbm, gbm_v), (ridge_av, ridge_v), (gbm, video), (gbm, ridge_v),
                 (gbm, "object_motion (1 đặc trưng)")):
        for metric in ("kendall", "f1"):
            t = paired_test(per_video[a][metric].loc[list(data)], per_video[b][metric].loc[list(data)])
            both_cv = a in split_std.index and b in split_std.index
            t["split_wins"] = int((by_split.loc[a, metric] > by_split.loc[b, metric]).sum()) if both_cv else None
            tests.append(dict(a=a, b=b, metric=metric, **t))
    tests = pd.DataFrame(tests).astype({"split_wins": "Int64"})
    tests.to_csv(RESULTS / "tvsum_significance.csv", index=False, float_format="%.6g")

    print(f"\n=== KẾT QUẢ TVSum (trung bình {len(data)} video; split_std: giữa {args.repeats} lần chia fold) ===")
    print(summ[["f1_mean", "f1_split_std", "kendall_mean", "kendall_split_std", "spearman_mean",
                "spearman_split_std"]].round(4).to_string(na_rep="–"))
    print("\n=== So sánh theo cặp (a − b) ===")
    print(tests.round(4).to_string(index=False))

    # ---------- Mô hình cuối cùng cho Web Demo ----------
    name = "Learned GBM – Audio+Video"
    X = np.concatenate([feats[name][v] for v in data])
    y = np.concatenate([data[v]["target"][: len(feats[name][v])] for v in data])
    final = make_model("gbm").fit(X, y)
    ridge = make_model("ridge").fit(X, y)
    coefs = dict(zip(feature_names(), ridge[-1].coef_.round(4).tolist()))
    pd.Series(coefs, name="ridge_coef").sort_values(key=np.abs, ascending=False).to_csv(
        RESULTS / "ridge_coefficients.csv")
    save_model(final, {"features": feature_names(), "hop_s": 0.5, "trained_on": "TVSum50 (50 videos)",
                       "cv_kendall": float(summ.loc[name, "kendall_mean"]),
                       "cv_kendall_std": float(summ.loc[name, "kendall_split_std"]),
                       "cv_repeats": args.repeats,
                       "cv_f1": float(summ.loc[name, "f1_mean"])})
    print("Đã lưu mô hình: models/learned_fusion.joblib")

    make_figures(df, order, pd.read_csv(RESULTS / "tvsum_weight_sweep.csv"), abl.reset_index(), data, cv_preds, split_std)
    print(f"Hoàn tất trong {time.perf_counter() - t0:.0f}s. Kết quả ở {RESULTS}")


# --------------------------------------------------------------------------- #
# Figures (300 DPI cho báo cáo)
# --------------------------------------------------------------------------- #
def _style():
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#888888", "axes.labelcolor": "#333333", "xtick.color": "#555555",
        "ytick.color": "#555555", "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
        "axes.axisbelow": True, "figure.dpi": 100, "savefig.dpi": 300, "savefig.bbox": "tight",
    })
    return plt


def _color(group):
    return {"audio": C_AUDIO, "video": C_VIDEO, "fusion": C_FUSION, "baseline": C_BASE, "human": C_HUMAN}[group]


def make_figures(df, order, sweep, abl, data, cv_preds, split_std):
    plt = _style()
    groups = df.drop_duplicates("method").set_index("method")["group"]

    # 1) So sánh các phương pháp: F1 và Kendall tau (2 biểu đồ riêng, không dùng 2 trục y)
    for metric, label, fname in (("f1", "F1-score (knapsack 15%, trung bình 20 người)", "fig1_methods_f1.png"),
                                 ("kendall", "Kendall τ với điểm của người chấm", "fig2_methods_kendall.png")):
        m = df.groupby("method")[metric].mean().loc[order]
        fig, ax = plt.subplots(figsize=(7.2, 3.8))
        y = np.arange(len(m))[::-1]
        err = split_std[metric].reindex(m.index).fillna(0.0).values
        ax.barh(y, m.values, color=[_color(groups[k]) for k in m.index], height=0.62)
        has_err = err > 0        # vạch sai số: ± độ lệch chuẩn giữa các lần chia fold
        ax.errorbar(m.values[has_err], y[has_err], xerr=err[has_err], fmt="none", ecolor="#333333", elinewidth=1,
                    capsize=2.5)
        ax.set_yticks(y, m.index)
        pad = 0.012 * float(np.nanmax(np.abs(m.values)))
        for yi, v, e in zip(y, m.values, err):
            ax.text(max(v, 0) + e + pad, yi, f"{v:.3f}", va="center", ha="left", fontsize=8, color="#333333")
        ax.set_xlabel(label)
        ax.axvline(0, color="#888888", lw=0.8)
        ax.grid(axis="y", visible=False)
        ax.set_title(f"TVSum (50 video): {label.split(' (')[0]} theo phương pháp", loc="left", fontsize=10)
        handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (C_AUDIO, C_VIDEO, C_FUSION, C_BASE, C_HUMAN)]
        ax.legend(handles, ["Âm thanh", "Hình ảnh", "Đa phương thức", "Baseline", "Con người"],
                  loc="lower left", bbox_to_anchor=(1.02, 0.0), fontsize=7.5, frameon=False)
        fig.savefig(FIG / fname)
        plt.close(fig)

    # 2) Quét trọng số w_audio của late fusion
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    ax.plot(sweep["w_audio"], sweep["kendall"], color=C_FUSION, lw=2, marker="o", ms=5)
    best = sweep.loc[sweep["kendall"].idxmax()]
    ax.annotate(f"tốt nhất w_a={best.w_audio:.1f}\nτ={best.kendall:.3f}", (best.w_audio, best.kendall),
                textcoords="offset points", xytext=(10, -28), fontsize=8, color="#333333",
                arrowprops=dict(arrowstyle="-", color="#888888", lw=0.8))
    ax.set_xlabel("w_audio  (w_video = 1 − w_audio)")
    ax.set_ylabel("Kendall τ trung bình")
    ax.set_title("Late fusion: ảnh hưởng của trọng số âm thanh (0 = chỉ hình, 1 = chỉ tiếng)", loc="left", fontsize=10)
    fig.savefig(FIG / "fig3_weight_sweep.png")
    plt.close(fig)

    # 3) Theo thể loại: Audio vs Video vs Fusion (learned GBM)
    trio = ["Learned GBM – Audio feats", "Learned GBM – Video feats", "Learned GBM – Audio+Video"]
    cat = df[df.method.isin(trio)].pivot_table(index="category", columns="method", values="kendall")[trio]
    fig, ax = plt.subplots(figsize=(8.6, 3.8))
    x = np.arange(len(cat))
    wbar = 0.26
    for i, (mth, col, lab) in enumerate(zip(trio, (C_AUDIO, C_VIDEO, C_FUSION), ("Âm thanh", "Hình ảnh", "Đa phương thức"))):
        ax.bar(x + (i - 1) * (wbar + 0.02), cat[mth].values, width=wbar, color=col, label=lab)
    ax.set_xticks(x, [f"{c}\n{CAT_VI.get(c, c)}" for c in cat.index], fontsize=7.5)
    ax.axhline(0, color="#888888", lw=0.8)
    ax.set_ylabel("Kendall τ")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(top=float(np.nanmax(cat.values)) * 1.28)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper right")
    ax.set_title("Kendall τ theo thể loại TVSum (Learned GBM, 5-fold CV lặp lại)", loc="left", fontsize=10)
    fig.savefig(FIG / "fig4_per_category.png")
    plt.close(fig)

    # 4) Ablation đặc trưng đơn lẻ
    abl = abl.sort_values("kendall")
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    ax.barh(abl["feature"], abl["kendall"], color=[C_AUDIO if m == "audio" else C_VIDEO for m in abl["modality"]],
            height=0.6)
    ax.axvline(0, color="#888888", lw=0.8)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Kendall τ khi chỉ dùng 1 đặc trưng")
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in (C_AUDIO, C_VIDEO)], ["Âm thanh", "Hình ảnh"],
              frameon=False, fontsize=8, loc="lower right")
    ax.set_title("Mức đóng góp của từng đặc trưng (TVSum)", loc="left", fontsize=10)
    fig.savefig(FIG / "fig5_feature_ablation.png")
    plt.close(fig)

    # 5) Ví dụ đường thời gian trên 1 video
    best_vid = (df[df.method == "Learned GBM – Audio+Video"].set_index("video_id")["kendall"].idxmax())
    d = data[best_vid]
    a, hop = d["a"], d["a"].hop_s
    t = (np.arange(a.n_steps) + 0.5) * hop
    fig, axes = plt.subplots(2, 1, figsize=(8.6, 4.4), sharex=True)
    axes[0].plot(t, robust_normalize(a.audio["audio_score"][: a.n_steps]), color=C_AUDIO, lw=1.0, label="S_audio")
    axes[0].plot(t, robust_normalize(a.video["visual_score"][: a.n_steps]), color=C_VIDEO, lw=1.0, label="S_visual")
    axes[0].set_ylabel("Điểm (chưa\nlàm mượt)")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    pred = cv_preds["Learned GBM – Audio+Video"][best_vid]       # dự đoán khi video nằm ở fold test
    axes[1].fill_between(t, d["target"], color="#d9d9d9", label="Điểm TB của\n20 người", step="mid")
    axes[1].plot(t, pred, color=C_FUSION, lw=1.6, label="Dự đoán\nLearned Fusion\n(5-fold CV)")
    axes[1].set_ylabel("Độ quan trọng")
    axes[1].set_xlabel("Thời gian (s)")
    axes[1].legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    title = d["video"].title[:60]
    axes[0].set_title(f"Ví dụ: {title} ({best_vid}, thể loại {d['video'].category})", loc="left", fontsize=10)
    fig.savefig(FIG / "fig6_timeline_example.png")
    plt.close(fig)
    print("Đã lưu biểu đồ vào", FIG)


if __name__ == "__main__":
    main()
