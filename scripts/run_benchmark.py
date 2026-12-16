"""Benchmark highlight thể thao trên Olympic Highlights: Audio-only vs Video-only vs Multimodal Fusion (heuristic & learned).

Chia dữ liệu:
    - Tập test: 4 video của giải World Championships London 2017 (1 video / môn). Giữ nguyên cả giải để mô hình
      không được thấy cách quay của nhà đài này khi huấn luyện. Chỉ dùng một lần để báo kết quả cuối.
    - Tập huấn luyện: 16 video còn lại (4 video / môn). Mọi lựa chọn (trọng số w_a, so sánh mô hình) làm bằng
      4-fold CV trên tập này, mỗi fold có 1 video của mỗi môn, lặp lại 20 lần chia.
Metric: xem src/evaluate.py.

Chạy:
    uv run --with yt-dlp python scripts/prepare_data.py --download    (một lần: giải nén nhãn, tải 20 video)
    python scripts/run_benchmark.py                                    (lần đầu ~5 phút để trích đặc trưng)

Kết quả (results/):
    olympic_cv_summary.csv, olympic_cv_per_video.csv, olympic_cv_per_sport.csv, olympic_repeated_cv.csv,
    olympic_significance.csv, olympic_weight_sweep.csv, olympic_feature_ablation.csv, ridge_coefficients.csv,
    olympic_cut_sweep.csv, olympic_cut_nested_cv.csv (chọn cách cắt đoạn bằng CV),
    olympic_test_summary.csv, olympic_test_per_video.csv, figures/*.png
    models/learned_fusion.joblib   (GBM âm thanh + hình ảnh huấn luyện trên 16 video, chính là mô hình được chấm test)
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluate import (HL, SPORT_VI, TEST_COMPETITION, UN, assign_folds, event_prf, holdout_split,  # noqa: E402
                          load_olympic, paired_test, sports_scores)
from src.fusion_cutter import cut_segments, fuse_scores  # noqa: E402
from src.learned_fusion import MODEL_PATH, build_features, feature_names, make_model, predict_score, save_model  # noqa: E402
from src.pipeline import analyze  # noqa: E402
from src.utils import robust_normalize, setup_console, smooth  # noqa: E402

N_FOLDS = 4             # tập huấn luyện có 4 video / môn
N_REPEATS = 20          # số lần chia fold khác nhau; báo cáo trung bình ± độ lệch chuẩn giữa các lần
METRICS = ["precision", "recall", "f1", "ev_precision", "ev_recall", "ev_f1", "ap"]
MAIN = [("f1", "F1 theo frame"), ("ev_f1", "F1 theo lượt thi (IoU ≥ 0.3)"), ("ap", "AP theo frame")]
SIGMA_S = 1.5
WEIGHT_GRID = np.round(np.linspace(0, 1, 11), 2)
GAP_GRID = (0.0, 1.0, 2.0, 3.0, 4.0, 6.0)          # nối 2 đoạn cách nhau dưới mức này (giây)
MINLEN_GRID = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0)  # bỏ đoạn ngắn hơn mức này (giây)
PRE_GRID = (3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0)    # cắt theo đỉnh: lấy trước đỉnh (giây)
POST_GRID = (2.0, 3.0, 4.0, 5.0, 6.0)             # cắt theo đỉnh: lấy sau đỉnh (giây)
DIST_GRID = (6.0, 8.0, 10.0, 12.0, 15.0)          # cắt theo đỉnh: hai đỉnh cách nhau tối thiểu (giây)

# Màu theo modality (cố định, không đổi theo thứ hạng)
C_AUDIO, C_VIDEO, C_FUSION, C_BASE = "#257de0", "#f47230", "#00b894", "#b5b5b5"

LEARNED = [   # (tên, nhóm, loại mô hình, dùng đặc trưng âm thanh, dùng đặc trưng hình ảnh)
    ("Learned GBM – Audio feats", "audio", "gbm", True, False),
    ("Learned GBM – Video feats", "video", "gbm", False, True),
    ("Learned Ridge – Video feats", "video", "ridge", False, True),
    ("Learned Ridge – Audio+Video", "fusion", "ridge", True, True),
    ("Learned GBM – Audio+Video", "fusion", "gbm", True, True),
]
GBM, GBM_A, GBM_V = "Learned GBM – Audio+Video", "Learned GBM – Audio feats", "Learned GBM – Video feats"
TUNED = "Fusion w tuned (heuristic)"
SINGLE = {"loudness": "audio", "loud_contrast": "audio", "flux": "audio", "hf_energy": "audio",
          "object_motion": "video", "camera_motion": "video", "shot_density": "video",
          "hist_diff": "video", "ecr": "video"}


def _analyze_one(path: str):
    import cv2
    cv2.setNumThreads(2)      # nhiều tiến trình song song -> giới hạn luồng nội bộ của OpenCV
    return path, analyze(path)


def extract_all(videos, workers: int) -> dict:
    out = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_analyze_one, str(v.path)): v.video_id for v in videos}
        for i, f in enumerate(as_completed(futs), 1):
            path, a = f.result()
            out[path] = a
            t = a.timings
            print(f"  [{i:2d}/{len(videos)}] {futs[f]:14s} {a.duration:7.1f}s  "
                  f"audio {t.get('audio_s', 0):6.1f}s  video {t.get('video_s', 0):6.1f}s", flush=True)
    return out


def prepare(videos, analyses) -> dict:
    data = {}
    for v in videos:
        a = analyses[str(v.path)]
        if abs(a.duration - v.n_frames / v.fps) > 5.0:
            print(f"!! {v.video_id}: video dài {a.duration:.1f}s nhưng nhãn dài {v.n_frames / v.fps:.1f}s "
                  "(tải nhầm bản khác?)")
        data[v.video_id] = dict(video=v, a=a, labels=v.step_labels(a.n_steps, a.hop_s))
    return data


def fused(a, w_a):
    n = a.n_steps
    return fuse_scores(a.audio["audio_score"][:n], a.video["visual_score"][:n], w_a, 1 - w_a,
                       sigma_steps=SIGMA_S / a.hop_s, has_audio=bool(a.audio.get("has_audio", True)))


def single_feature(a, feat):
    src = a.audio if SINGLE[feat] == "audio" else a.video
    return robust_normalize(smooth(np.asarray(src[feat][: a.n_steps], float), SIGMA_S / a.hop_s))


def training_set(feats: dict, data: dict, vids) -> tuple[np.ndarray, np.ndarray]:
    """Ghép các bước của nhiều video; nhãn 1 = Highlight, 0 = không; bỏ các bước thuộc dải Uncertainty."""
    X, y = [], []
    for v in vids:
        lab = data[v]["labels"][: len(feats[v])]
        keep = lab != UN
        X.append(feats[v][: len(lab)][keep])
        y.append((lab[keep] == HL).astype(float))
    return np.concatenate(X), np.concatenate(y)


def cut_grid() -> list[dict]:
    topk = [{"mode": "budget", "merge_gap_s": g, "min_len_s": m} for g in GAP_GRID for m in MINLEN_GRID]
    peaks = [{"mode": "peaks", "pre_s": a, "post_s": b, "min_dist_s": d}
             for a in PRE_GRID for b in POST_GRID for d in DIST_GRID]
    return topk + peaks


def _cut_f1_table(videos: list[tuple], grid: list[dict]) -> np.ndarray:
    """F1 lượt thi của từng cách cắt (hàng) trên từng video (cột) với một bộ dự đoán out-of-fold."""
    out = np.zeros((len(grid), len(videos)))
    for j, (score, hop, gt) in enumerate(videos):
        budget = sum(e - s for s, e in gt)
        for i, cut in enumerate(grid):
            segs = cut_segments(score, hop, len(score) * hop, budget, cut)
            out[i, j] = event_prf([(x.start, x.end) for x in segs], gt)[2]
    return out


def choose_cut(tr: dict, splits, n_folds: int, workers: int) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Chọn cách cắt S(t) thành đoạn (top-k + nối/bỏ đoạn ngắn, hoặc đỉnh + cửa sổ cố định) theo F1 lượt thi trung
    bình, dùng dự đoán out-of-fold của GBM âm thanh + hình ảnh trên tập huấn luyện. Tập test không tham gia.

    Ngoài cách được chọn (trên cả 16 video), còn trả về CV lồng: mỗi họ cách cắt chọn tham số trên 3 fold rồi chấm
    fold còn lại, để so hai họ mà không lạc quan vì việc chọn tham số."""
    feats = {vid: build_features(d["a"].audio, d["a"].video, d["a"].hop_s) for vid, d in tr.items()}
    vids = sorted(tr)
    oof = []
    for rep, split in enumerate(splits):
        pred = {}
        for f in range(n_folds):
            model = make_model("gbm", seed=rep).fit(*training_set(feats, tr, [v for v in tr if split[v] != f]))
            for vid in (v for v in tr if split[v] == f):
                pred[vid] = predict_score(model, feats[vid], tr[vid]["a"].hop_s, SIGMA_S)
        oof.append(pred)
    grid = cut_grid()
    jobs = [[(pred[v], tr[v]["a"].hop_s, tr[v]["video"].highlights_s()) for v in vids] for pred in oof]
    tables = Parallel(n_jobs=workers)(delayed(_cut_f1_table)(j, grid) for j in jobs)      # [rep] -> (cfg, video)

    mean_f1 = np.mean([t.mean(axis=1) for t in tables], axis=0)
    sweep = pd.DataFrame(grid).assign(ev_f1=mean_f1)
    best = grid[int(np.argmax(mean_f1))]                  # hòa điểm -> cấu hình đứng trước trong lưới

    family = np.array([c["mode"] for c in grid])
    nested = []
    for rep, split in enumerate(splits):
        for f in range(n_folds):
            inner = [j for j, v in enumerate(vids) if split[v] != f]
            for mode in ("budget", "peaks"):
                rows = np.flatnonzero(family == mode)
                pick = rows[np.argmax(tables[rep][rows][:, inner].mean(axis=1))]
                nested += [dict(rep=rep, video=v, mode=mode, ev_f1=tables[rep][pick, j], **{"cut": str(grid[pick])})
                           for j, v in enumerate(vids) if split[v] == f]
    return best, sweep, pd.DataFrame(nested)


def summarize(df: pd.DataFrame, order: list[str]) -> pd.DataFrame:
    summ = df.groupby("method")[METRICS].agg(["mean", "std"]).loc[order]      # std: giữa các video
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    return summ


def main(argv=None):
    setup_console()
    warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
    ap = argparse.ArgumentParser()
    ap.add_argument("--olympic", default=str(ROOT / "data" / "olympic_highlights"))
    ap.add_argument("--test-competition", default=TEST_COMPETITION, help="giải đấu giữ lại làm tập test")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--repeats", type=int, default=N_REPEATS, help="số lần lặp lại k-fold CV trên tập huấn luyện")
    ap.add_argument("--folds", type=int, default=N_FOLDS, help="số fold (tập huấn luyện có 4 video mỗi môn)")
    ap.add_argument("--results", default=str(ROOT / "results"), help="thư mục lưu kết quả")
    ap.add_argument("--model", default=str(MODEL_PATH), help="nơi lưu mô hình cuối cho Web Demo")
    args = ap.parse_args(argv)

    results, fig_dir = Path(args.results), Path(args.results) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    videos = load_olympic(args.olympic)
    missing = [v.video_id for v in videos if not v.path.exists()]
    if missing:
        sys.exit(f"Thiếu {len(missing)} video Olympic ({', '.join(missing)}). Chạy: "
                 "uv run --with yt-dlp python scripts/prepare_data.py --download")
    train_v, test_v = holdout_split(videos, args.test_competition)
    print(f"Huấn luyện: {len(train_v)} video · Test ({args.test_competition}): "
          f"{', '.join(v.video_id for v in test_v)}")

    t0 = time.perf_counter()
    analyses = extract_all(train_v + test_v, args.workers)
    print(f"Trích đặc trưng xong trong {time.perf_counter() - t0:.0f}s")
    DS = {"cv": prepare(train_v, analyses), "test": prepare(test_v, analyses)}
    tr, te = DS["cv"], DS["test"]
    sports = {vid: d["video"].sport for vid, d in tr.items()}
    splits = [assign_folds(sports, r, args.folds) for r in range(args.repeats)]
    n_folds = max(max(s.values()) for s in splits) + 1
    print("Chọn cách cắt đoạn bằng CV trên tập huấn luyện…")
    cut, cut_sweep, cut_nested = choose_cut(tr, splits, n_folds, args.workers)
    cut_sweep.to_csv(results / "olympic_cut_sweep.csv", index=False, float_format="%.4f")
    cut_nested.to_csv(results / "olympic_cut_nested_cv.csv", index=False, float_format="%.4f")
    per_video = cut_nested.groupby(["mode", "video"]).ev_f1.mean().unstack(0)
    cut_test = paired_test(per_video["peaks"].values, per_video["budget"].values)
    print(f"  chọn: {cut} (F1 lượt thi CV {cut_sweep['ev_f1'].max():.4f})")
    print(f"  CV lồng – F1 lượt thi: đỉnh {per_video['peaks'].mean():.4f} · top-k {per_video['budget'].mean():.4f} "
          f"(đỉnh − top-k = {cut_test['diff']:+.4f}, p = {cut_test['p_value']:.4f}, thắng {cut_test['wins']}/{cut_test['n']})")

    rows = {"cv": [], "test": []}
    cv_rows = []      # điểm từng video huấn luyện ở từng lần chia fold (phương pháp có huấn luyện / chọn tham số)

    def score(ds, vid, pred):
        d = DS[ds][vid]
        return sports_scores(pred, d["video"], d["a"].hop_s, cut=cut)

    def add(ds, method, group, vid, pred=None, res=None):
        res = score(ds, vid, pred) if res is None else res
        rows[ds].append(dict(method=method, group=group, video_id=vid, sport=DS[ds][vid]["video"].sport, **res))

    def add_cv_mean(method, group):
        """Điểm CV của mỗi video huấn luyện = trung bình qua các lần chia fold."""
        m = pd.DataFrame([r for r in cv_rows if r["method"] == method])
        for vid, r in m.drop(columns=["method", "repeat"]).groupby("video_id").mean().iterrows():
            add("cv", method, group, vid, res=r.to_dict())

    # ---------- Baseline ngẫu nhiên ----------
    print("Đánh giá baseline & heuristic…")
    rng = np.random.default_rng(0)
    for ds, data in DS.items():
        for vid, d in data.items():
            rand = [score(ds, vid, rng.random(d["a"].n_steps)) for _ in range(10)]
            add(ds, "Random", "baseline", vid, res={k: float(np.nanmean([r[k] for r in rand])) for k in rand[0]})

    # ---------- Heuristic: audio-only / video-only / fusion ----------
    for ds, data in DS.items():
        for vid, d in data.items():
            add(ds, "Audio-only (heuristic)", "audio", vid, fused(d["a"], 1.0))
            add(ds, "Video-only (heuristic)", "video", vid, fused(d["a"], 0.0))
            add(ds, "Fusion 0.5/0.5 (heuristic)", "fusion", vid, fused(d["a"], 0.5))
    sweep = pd.DataFrame([dict(w_audio=w, video_id=vid, **score("cv", vid, fused(d["a"], w)))
                          for w in WEIGHT_GRID for vid, d in tr.items()])
    sweep_mean = sweep.groupby("w_audio")[["f1", "ev_f1", "ap"]].mean().reset_index()
    sweep_mean.to_csv(results / "olympic_weight_sweep.csv", index=False, float_format="%.4f")
    # w_a chọn theo AP: điểm CV chọn trên các fold huấn luyện; điểm test dùng w chọn trên toàn bộ 16 video
    by_w = sweep.set_index(["w_audio", "video_id"]).to_dict("index")
    chosen_w = []
    for rep, split in enumerate(splits):
        fold = sweep["video_id"].map(split)
        for f in range(n_folds):
            w = float(sweep[fold != f].groupby("w_audio")["ap"].mean().idxmax())
            chosen_w.append(w)
            for vid in (v for v in tr if split[v] == f):
                cv_rows.append(dict(method=TUNED, repeat=rep, video_id=vid, **by_w[w, vid]))
    add_cv_mean(TUNED, "fusion")
    w_all = float(sweep_mean.loc[sweep_mean["ap"].idxmax(), "w_audio"])
    for vid, d in te.items():
        add("test", TUNED, "fusion", vid, fused(d["a"], w_all))
    print("  w_audio được chọn trong CV (số lần):", pd.Series(chosen_w).value_counts().sort_index().to_dict(),
          f"· trên toàn bộ tập huấn luyện: {w_all}")

    # ---------- Learned fusion ----------
    print(f"Huấn luyện Learned Fusion ({n_folds}-fold CV × {args.repeats} lần chia trên {len(tr)} video)…")
    test_preds: dict[str, dict[str, np.ndarray]] = {}
    feats, final_models = {}, {}
    for name, group, kind, inc_a, inc_v in LEARNED:
        feats[name] = {ds: {vid: build_features(d["a"].audio, d["a"].video, d["a"].hop_s, inc_a, inc_v)
                            for vid, d in data.items()} for ds, data in DS.items()}
        ftr = feats[name]["cv"]
        for rep, split in enumerate(splits):
            for f in range(n_folds):
                model = make_model(kind, seed=rep).fit(*training_set(ftr, tr, [v for v in tr if split[v] != f]))
                for vid in (v for v in tr if split[v] == f):
                    pred = predict_score(model, ftr[vid], tr[vid]["a"].hop_s, SIGMA_S)
                    cv_rows.append(dict(method=name, repeat=rep, video_id=vid, **score("cv", vid, pred)))
        add_cv_mean(name, group)
        model = final_models[name] = make_model(kind).fit(*training_set(ftr, tr, list(tr)))    # 16 video -> test
        for vid, d in te.items():
            pred = predict_score(model, feats[name]["test"][vid], d["a"].hop_s, SIGMA_S)
            test_preds.setdefault(name, {})[vid] = pred
            add("test", name, group, vid, pred)
        print(f"  xong {name} ({time.perf_counter() - t0:.0f}s)", flush=True)

    # ---------- Ablation từng đặc trưng đơn lẻ (tập huấn luyện) ----------
    abl = pd.DataFrame([dict(feature=feat, modality=mod, video_id=vid, **score("cv", vid, single_feature(d["a"], feat)))
                        for feat, mod in SINGLE.items() for vid, d in tr.items()])
    abl = abl.groupby(["feature", "modality"])[["f1", "ev_f1", "ap"]].mean().sort_values("ap", ascending=False)
    abl.reset_index().to_csv(results / "olympic_feature_ablation.csv", index=False, float_format="%.4f")

    # ---------- Tổng hợp ----------
    df = pd.DataFrame(rows["cv"])
    order = list(dict.fromkeys(df["method"]))
    df.to_csv(results / "olympic_cv_per_video.csv", index=False, float_format="%.4f")
    summ = summarize(df, order)
    by_split = pd.DataFrame(cv_rows).groupby(["method", "repeat"])[METRICS].mean()
    split_std = by_split.groupby("method").std()                   # độ lệch chuẩn giữa các lần chia fold
    for m, _ in MAIN:
        summ[f"{m}_split_std"] = split_std[m]                      # trống nếu phương pháp không cần huấn luyện
    summ.reset_index().to_csv(results / "olympic_cv_summary.csv", index=False, float_format="%.4f")
    by_split.reset_index().to_csv(results / "olympic_repeated_cv.csv", index=False, float_format="%.4f")
    per_sport = df.pivot_table(index="sport", columns="method", values=["f1", "ev_f1", "ap"], aggfunc="mean")
    per_sport.reindex(columns=order, level=1).to_csv(results / "olympic_cv_per_sport.csv", float_format="%.4f")

    tdf = pd.DataFrame(rows["test"])
    tdf.to_csv(results / "olympic_test_per_video.csv", index=False, float_format="%.4f")
    t_summ = summarize(tdf, order)
    t_summ.reset_index().to_csv(results / "olympic_test_summary.csv", index=False, float_format="%.4f")

    # ---------- So sánh theo cặp trên các video huấn luyện (điểm CV) ----------
    per_video = {m: g.set_index("video_id") for m, g in df.groupby("method")}
    tests = []
    for a, b in (("Video-only (heuristic)", "Random"), ("Audio-only (heuristic)", "Random"),
                 (TUNED, "Video-only (heuristic)"), (GBM, GBM_V), (GBM, GBM_A),
                 ("Learned Ridge – Audio+Video", "Learned Ridge – Video feats"), (GBM, TUNED)):
        for metric in ("ap", "f1", "ev_f1"):
            va, vb = per_video[a][metric].loc[list(tr)], per_video[b][metric].loc[list(tr)]
            if np.allclose(va, vb, atol=1e-9):      # cùng một dự đoán (vd: CV luôn chọn w_a = 0) -> không có gì để so
                continue
            t = paired_test(va, vb)
            both_cv = a in split_std.index and b in split_std.index
            t["split_wins"] = int((by_split.loc[a, metric] > by_split.loc[b, metric]).sum()) if both_cv else None
            tests.append(dict(a=a, b=b, metric=metric, **t))
    tests = pd.DataFrame(tests).astype({"split_wins": "Int64"})
    tests.to_csv(results / "olympic_significance.csv", index=False, float_format="%.6g")

    cols = [c for m, _ in MAIN for c in (f"{m}_mean", f"{m}_split_std")]
    print(f"\n=== CV TRÊN TẬP HUẤN LUYỆN ({len(tr)} video, {n_folds}-fold × {args.repeats} lần chia) ===")
    print(summ[cols].round(4).to_string(na_rep="–"))
    print(f"\n=== TẬP TEST ({args.test_competition}, {len(te)} video, mô hình huấn luyện trên {len(tr)} video) ===")
    print(t_summ[[f"{m}_mean" for m, _ in MAIN]].round(4).to_string())
    print("\n=== So sánh theo cặp trên tập huấn luyện (điểm CV, a − b) ===")
    print(tests.round(4).to_string(index=False))

    # ---------- Mô hình cho Web Demo: chính mô hình đã được chấm trên tập test ----------
    X, y = training_set(feats[GBM]["cv"], tr, list(tr))
    ridge = make_model("ridge").fit(X, y)
    pd.Series(dict(zip(feature_names(), ridge[-1].coef_.round(4).tolist())), name="ridge_coef").sort_values(
        key=np.abs, ascending=False).to_csv(results / "ridge_coefficients.csv")
    save_model(final_models[GBM], {
        "features": feature_names(), "hop_s": 0.5,
        "trained_on": f"Olympic Highlights ({len(tr)} video, trừ {args.test_competition})",
        "cv_ap": float(summ.loc[GBM, "ap_mean"]), "cv_ap_std": float(summ.loc[GBM, "ap_split_std"]),
        "cv_f1": float(summ.loc[GBM, "f1_mean"]), "cv_ev_f1": float(summ.loc[GBM, "ev_f1_mean"]),
        "cv_repeats": args.repeats, "test_competition": args.test_competition, "cut": cut,
        "test_ap": float(t_summ.loc[GBM, "ap_mean"]), "test_f1": float(t_summ.loc[GBM, "f1_mean"]),
        "test_ev_f1": float(t_summ.loc[GBM, "ev_f1_mean"])}, Path(args.model))
    print(f"Đã lưu mô hình: {args.model}")

    make_figures(fig_dir, df, tdf, order, split_std, sweep_mean, abl.reset_index(), te, test_preds,
                 args.test_competition)
    print(f"Hoàn tất trong {time.perf_counter() - t0:.0f}s. Kết quả ở {results}")


# --------------------------------------------------------------------------- #
# Figures (300 DPI cho báo cáo)
# --------------------------------------------------------------------------- #
def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#888888", "axes.labelcolor": "#333333", "xtick.color": "#555555",
        "ytick.color": "#555555", "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
        "axes.axisbelow": True, "figure.dpi": 100, "savefig.dpi": 300, "savefig.bbox": "tight",
    })
    return plt


def _color(group):
    return {"audio": C_AUDIO, "video": C_VIDEO, "fusion": C_FUSION, "baseline": C_BASE}[group]


def _methods_figure(plt, df, order, err, title, path):
    """3 biểu đồ cột ngang cạnh nhau (F1 frame, F1 lượt thi, AP), chung danh sách phương pháp."""
    groups = df.drop_duplicates("method").set_index("method")["group"]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.0), sharey=True)
    y = np.arange(len(order))[::-1]
    for ax, (metric, label) in zip(axes, MAIN):
        m = df.groupby("method")[metric].mean().loc[order]
        e = err[metric].reindex(order).fillna(0.0).values if err is not None else np.zeros(len(order))
        ax.barh(y, m.values, color=[_color(groups[k]) for k in order], height=0.62)
        has = e > 0                       # vạch sai số: ± độ lệch chuẩn giữa các lần chia fold
        ax.errorbar(m.values[has], y[has], xerr=e[has], fmt="none", ecolor="#333333", elinewidth=1, capsize=2.5)
        for yi, v, ei in zip(y, m.values, e):
            ax.text(v + ei + 0.01, yi, f"{v:.3f}", va="center", ha="left", fontsize=7.5, color="#333333")
        ax.set_xlim(0, min(1.0, float(np.nanmax(m.values + e)) * 1.25 + 0.02))
        ax.set_xlabel(label)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, order)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (C_AUDIO, C_VIDEO, C_FUSION, C_BASE)]
    axes[-1].legend(handles, ["Âm thanh", "Hình ảnh", "Đa phương thức", "Baseline"], loc="lower left",
                    bbox_to_anchor=(1.02, 0.0), fontsize=7.5, frameon=False)
    fig.suptitle(title, x=0.01, ha="left", fontsize=10)
    fig.savefig(path)
    plt.close(fig)


def make_figures(fig_dir, df, tdf, order, split_std, sweep, abl, te, test_preds, competition):
    plt = _style()
    for old in ("fig1_olympic_methods.png", "fig2_sportclip_methods.png"):   # tên file của phiên bản trước
        (fig_dir / old).unlink(missing_ok=True)

    # 1-2) So sánh các phương pháp: CV trên tập huấn luyện và tập test
    _methods_figure(plt, df, order, split_std,
                    f"Olympic Highlights – CV trên {df['video_id'].nunique()} video huấn luyện: so sánh các phương pháp",
                    fig_dir / "fig1_cv_methods.png")
    _methods_figure(plt, tdf, order, None,
                    f"Olympic Highlights – tập test ({competition}, {tdf['video_id'].nunique()} video)",
                    fig_dir / "fig2_test_methods.png")

    # 3) Quét trọng số w_audio của late fusion
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    for (metric, label), col in zip(MAIN, ("#7a5195", "#ef5675", C_FUSION)):
        ax.plot(sweep["w_audio"], sweep[metric], color=col, lw=2, marker="o", ms=4, label=label)
    ax.set_xlabel("w_audio  (w_video = 1 − w_audio)")
    ax.set_ylabel("Điểm trung bình")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Late fusion (tập huấn luyện): ảnh hưởng của trọng số âm thanh (0 = chỉ hình, 1 = chỉ tiếng)",
                 loc="left", fontsize=9.5)
    fig.savefig(fig_dir / "fig3_weight_sweep.png")
    plt.close(fig)

    # 4) Theo môn: Audio vs Video vs Fusion (learned GBM), AP
    trio = [GBM_A, GBM_V, GBM]
    sp = df[df.method.isin(trio)].pivot_table(index="sport", columns="method", values="ap")[trio]
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    x = np.arange(len(sp))
    for i, (mth, col, lab) in enumerate(zip(trio, (C_AUDIO, C_VIDEO, C_FUSION), ("Âm thanh", "Hình ảnh", "Đa phương thức"))):
        ax.bar(x + (i - 1) * 0.27, sp[mth].values, width=0.25, color=col, label=lab)
    ax.set_xticks(x, [SPORT_VI.get(s, s) for s in sp.index])
    ax.set_ylabel("AP theo frame")
    ax.set_ylim(0, 1)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper right")
    ax.set_title("AP theo môn (Learned GBM, CV lặp lại trên tập huấn luyện)", loc="left", fontsize=10)
    fig.savefig(fig_dir / "fig4_per_sport.png")
    plt.close(fig)

    # 5) Ablation đặc trưng đơn lẻ
    abl = abl.sort_values("ap")
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    ax.barh(abl["feature"], abl["ap"], color=[C_AUDIO if m == "audio" else C_VIDEO for m in abl["modality"]], height=0.6)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("AP theo frame khi chỉ dùng 1 đặc trưng")
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in (C_AUDIO, C_VIDEO)], ["Âm thanh", "Hình ảnh"],
              frameon=False, fontsize=8, loc="lower right")
    ax.set_title("Mức đóng góp của từng đặc trưng (tập huấn luyện)", loc="left", fontsize=10)
    fig.savefig(fig_dir / "fig5_feature_ablation.png")
    plt.close(fig)

    # 6) Ví dụ đường thời gian: 5 phút đầu có lượt thi của 1 video test
    vid = next((v for v in te if te[v]["video"].sport == "Long Jump"), next(iter(te)))
    d = te[vid]
    a, hop = d["a"], d["a"].hop_s
    first = d["video"].highlights_s()[0][0]
    t0 = max(0.0, first - 30.0)
    sl = slice(int(t0 / hop), min(a.n_steps, int((t0 + 300.0) / hop)))
    t = (np.arange(a.n_steps) + 0.5)[sl] * hop
    fig, axes = plt.subplots(2, 1, figsize=(8.6, 4.4), sharex=True)
    for ax in axes:
        for s, e in d["video"].highlights_s():
            if e > t[0] and s < t[-1]:
                ax.axvspan(max(s, t[0]), min(e, t[-1]), color="#e3e3e3", lw=0)
    axes[0].plot(t, robust_normalize(a.audio["audio_score"][: a.n_steps])[sl], color=C_AUDIO, lw=1.0, label="S_audio")
    axes[0].plot(t, robust_normalize(a.video["visual_score"][: a.n_steps])[sl], color=C_VIDEO, lw=1.0, label="S_visual")
    axes[0].set_ylabel("Điểm (chưa\nlàm mượt)")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    axes[1].plot(t, test_preds[GBM][vid][sl], color=C_FUSION, lw=1.6, label="Learned GBM\n(16 video\nhuấn luyện)")
    axes[1].fill_between([], [], color="#e3e3e3", label="Lượt thi\n(nhãn)")
    axes[1].set_ylabel("Dự đoán")
    axes[1].set_xlabel("Thời gian (s)")
    axes[1].legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    axes[0].set_title(f"Ví dụ tập test: {vid} ({SPORT_VI.get(d['video'].sport, '')}, 5 phút); nền xám = lượt thi",
                      loc="left", fontsize=10)
    fig.savefig(fig_dir / "fig6_timeline_example.png")
    plt.close(fig)
    print("Đã lưu biểu đồ vào", fig_dir)


if __name__ == "__main__":
    main()
