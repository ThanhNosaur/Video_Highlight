"""Test cho metric benchmark thể thao, đọc nhãn Olympic Highlights, tách tập test, chia fold và kiểm định theo cặp."""
from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from src.evaluate import (HL, NHL, UN, SportVideo, assign_folds, average_precision, event_prf, frame_prf,
                          holdout_split, match_events, load_annotation_csv, load_olympic, mask_segments, paired_test, select_budget,
                          sports_scores)
from src.learned_fusion import make_model

SPORTS = {f"{s}_{i}": s for s in ("high_jump", "javelin", "long_jump", "pole_vault") for i in range(1, 6)}

CSV_HEADER = "Event type,First frame,Last frame,Num. frames,Identity\n"


def write_csv(path, rows):
    path.write_text(CSV_HEADER + "".join(f"{t},{a},{b},{b - a + 1},{n}\n" for t, a, b, n in rows), encoding="utf-8")
    return path


def video(events, fps=10.0, vid="v", sport="test", competition=""):
    return SportVideo(video_id=vid, sport=sport, path=None, fps=fps, events=events, competition=competition)


# ---------------------------------------------------------------- chia fold & kiểm định
@pytest.mark.parametrize("repeat", [0, 1, 7])
def test_each_fold_has_one_video_per_sport(repeat):
    folds = assign_folds(SPORTS, repeat)
    assert Counter((SPORTS[v], f) for v, f in folds.items()) == {(s, f): 1 for s in set(SPORTS.values()) for f in range(5)}


def test_folds_are_reproducible_and_vary_between_repeats():
    assert assign_folds(SPORTS, 3) == assign_folds(dict(reversed(SPORTS.items())), 3)
    assert len({tuple(sorted(assign_folds(SPORTS, r).items())) for r in range(6)}) == 6


def test_paired_test_detects_consistent_difference():
    b = np.random.default_rng(0).normal(size=50)
    r = paired_test(b + 0.1 + 0.01 * np.arange(50) / 50, b)
    assert r["diff"] == pytest.approx(0.1049)
    assert 0.1 < r["ci_low"] < r["diff"] < r["ci_high"] < 0.11
    assert r["p_value"] < 1e-6 and r["wins"] == r["n"] == 50


def test_paired_test_on_noise_is_not_significant():
    rng = np.random.default_rng(1)
    r = paired_test(rng.normal(size=50), rng.normal(size=50))
    assert r["p_value"] > 0.05 and r["ci_low"] < 0 < r["ci_high"]


def test_model_seed_is_configurable():
    assert make_model("gbm").random_state == 0
    assert make_model("gbm", seed=4).random_state == 4


# ---------------------------------------------------------------- đọc nhãn
def test_annotation_csv_and_frame_labels(tmp_path):
    p = write_csv(tmp_path / "a.csv", [("Not a highlight", 0, 9, ""), ("Uncertainty", 10, 11, ""),
                                       ("Highlight", 12, 19, "Tentoglou"), ("Uncertainty", 20, 23, ""),
                                       ("Not a highlight", 24, 29, "")])
    v = video(load_annotation_csv(p))
    labels = v.frame_labels()
    assert len(labels) == 30
    assert list(labels[9:13]) == [NHL, UN, UN, HL] and labels[19] == HL and labels[20] == UN
    assert v.highlights_s() == [(1.2, 2.0)]


def test_highlight_wins_over_overlapping_uncertainty_and_gaps_are_ignored():
    # dải UN sau lượt 1 chồng lên lượt 2 (có trong pole_vault_4.csv); frame 30–31 không có dòng nào
    v = video([(NHL, 0, 9), (HL, 10, 14), (UN, 15, 19), (HL, 18, 22), (NHL, 23, 29), (NHL, 32, 35)])
    labels = v.frame_labels()
    assert list(labels[15:23]) == [UN, UN, UN, HL, HL, HL, HL, HL]
    assert list(labels[30:32]) == [UN, UN]


def test_step_labels_use_frame_at_step_centre():
    v = video([(NHL, 0, 9), (HL, 10, 19), (UN, 20, 24)], fps=10.0)
    # bước 0.5 s = 5 frame; tâm các bước: frame 2, 7, 12, 17, 22, 27 (ngoài nhãn -> UN)
    assert list(v.step_labels(6, 0.5)) == [NHL, NHL, HL, HL, UN, UN]


def test_load_olympic(tmp_path):
    root = tmp_path / "olympic"
    (root / "Long Jump").mkdir(parents=True)
    write_csv(root / "Long Jump" / "long_jump_1.csv", [("Not a highlight", 0, 49, ""), ("Highlight", 50, 99, "Shi")])
    (root / "videos.csv").write_text(
        "sport,ground_truth_file,url,competition,fps,frames,duration_s\n"
        "Long Jump,long_jump_1.csv,https://x,World Championships London 2017,25,100,4.0\n", encoding="utf-8")
    [v] = load_olympic(tmp_path)
    assert (v.video_id, v.sport, v.fps) == ("long_jump_1", "Long Jump", 25.0)
    assert v.competition == "World Championships London 2017"
    assert v.path == root / "videos" / "long_jump_1.mp4" and v.highlights_s() == [(2.0, 4.0)]


def test_holdout_split_keeps_one_competition_for_test():
    vids = [video([], vid=f"{s}_{i}", sport=s, competition=c)
            for s in ("high_jump", "javelin") for i, c in enumerate(("London 2017", "Doha 2019", "Oregon 2022"))]
    train, test = holdout_split(vids, "London 2017")
    assert sorted(v.video_id for v in test) == ["high_jump_0", "javelin_0"]
    assert len(train) == 4 and all(v.competition != "London 2017" for v in train)
    with pytest.raises(ValueError):
        holdout_split(vids, "Paris 2024")


# ---------------------------------------------------------------- metric
def test_frame_prf_ignores_uncertainty():
    labels = np.array([HL, HL, UN, UN, NHL, NHL])
    pred = np.array([1, 0, 1, 1, 1, 0], bool)
    p, r, f = frame_prf(pred, labels)
    assert (p, r) == (0.5, 0.5) and f == pytest.approx(0.5)


def test_average_precision_ranks_and_ignores_uncertainty():
    labels = np.array([HL, NHL, HL, UN, NHL])
    assert average_precision(np.array([0.9, 0.1, 0.8, 1.0, 0.2]), labels) == pytest.approx(1.0)
    # thứ tự H, N, H -> AP = (1 + 2/3) / 2
    assert average_precision(np.array([0.9, 0.8, 0.7, 1.0, 0.1]), labels) == pytest.approx(5 / 6)
    assert np.isnan(average_precision(np.array([0.1, 0.2]), np.array([NHL, UN])))


def test_event_prf_one_to_one_matching_with_iou_threshold():
    gt = [(10.0, 20.0), (30.0, 40.0)]
    # đoạn 1 khớp lượt 1 (IoU 0.8); đoạn 2 cũng chồng lượt 1 nhưng lượt 1 đã được ghép; đoạn 3 IoU 0.25 < 0.3
    pred = [(10.0, 18.0), (12.0, 20.0), (35.0, 37.5)]
    assert event_prf(pred, gt) == (pytest.approx(1 / 3), 0.5, pytest.approx(0.4))
    assert event_prf([], gt) == (0.0, 0.0, 0.0)


def test_event_prf_picks_largest_iou_among_unmatched():
    gt = [(0.0, 10.0), (8.0, 12.0)]
    # đoạn [5, 12] đến trước, đạt ngưỡng với cả 2 lượt (IoU 0.42 và 0.57) -> phải ghép lượt 2;
    # nhờ vậy lượt 1 còn cho đoạn [5.5, 9] (IoU 0.35; với lượt 2 chỉ 0.15)
    assert event_prf([(5.5, 9.0), (5.0, 12.0)], gt)[:2] == (1.0, 1.0)


def test_select_budget_keeps_exact_budget():
    score = np.random.default_rng(0).random(200)
    mask = select_budget(score, 0.5, budget_s=30.0)
    assert mask.sum() == 60 and score[mask].min() >= score[~mask].max()


def test_mask_segments_fills_short_gaps_and_drops_short_runs():
    mask = np.zeros(40, bool)
    mask[5:15] = True
    mask[16:20] = True        # cách đoạn trên 0.5 s -> được nối
    mask[30] = True           # 1 bước lẻ (0.5 s) -> bị bỏ
    assert mask_segments(mask, 0.5, merge_gap_s=2.0, min_len_s=1.0) == [(2.5, 10.0)]


def test_random_scores_do_not_beat_budget_through_gap_filling():
    # điểm ngẫu nhiên rải rác: nếu lấp khoảng hở trước khi chấm frame, gần như cả video được chọn và F1 bị thổi phồng
    v = video([(NHL, 0, 699), (HL, 700, 999), (NHL, 1000, 2999)], fps=10.0)
    score = np.random.default_rng(0).random(600)
    r = sports_scores(score, v, 0.5)
    assert r["recall"] < 0.3 and r["precision"] < 0.3


def test_sports_scores_perfect_prediction():
    v = video([(NHL, 0, 99), (UN, 100, 101), (HL, 102, 149), (UN, 150, 155), (NHL, 156, 299)], fps=10.0)
    score = np.zeros(60)
    score[20:30] = 1.0         # bước 0.5 s: 10.0–15.0 s; highlight 10.2–15.0 s, 10.0–10.2 s là UN
    r = sports_scores(score, v, 0.5)
    assert r["ap"] == pytest.approx(1.0)
    assert r["recall"] > 0.9 and r["precision"] > 0.9
    assert (r["ev_precision"], r["ev_recall"]) == (1.0, 1.0)



def test_sports_scores_event_metrics_follow_post_processing():
    v = video([(NHL, 0, 99), (HL, 100, 199), (NHL, 200, 399)], fps=10.0)     # 1 lượt thi: 10–20 s
    score = np.zeros(80)
    score[20:40] = 1.0                      # trúng lượt thi
    score[60:63] = 0.9                      # mẩu 1.5 s ở 30–31.5 s: nhiễu
    loose = sports_scores(score, v, 0.5, budget_s=11.5, cut={"mode": "budget", "merge_gap_s": 0.0, "min_len_s": 1.0})
    strict = sports_scores(score, v, 0.5, budget_s=11.5, cut={"mode": "budget", "merge_gap_s": 0.0, "min_len_s": 3.0})
    assert (loose["n_segments"], loose["ev_precision"]) == (2, 0.5)
    assert (strict["n_segments"], strict["ev_precision"]) == (1, 1.0)
    assert strict["f1"] == loose["f1"]      # metric theo frame không đổi
    peaks = sports_scores(score, v, 0.5, budget_s=11.5,
                          cut={"mode": "peaks", "pre_s": 5.0, "post_s": 5.0, "min_dist_s": 10.0})
    assert (peaks["n_segments"], peaks["ev_precision"], peaks["f1"]) == (1, 1.0, loose["f1"])

def test_match_events_reports_pairs_in_input_order():
    gt = [(0.0, 10.0), (20.0, 30.0), (40.0, 50.0)]
    pred = [(21.0, 29.0), (100.0, 110.0), (1.0, 9.0)]          # không theo thứ tự thời gian
    m = match_events(pred, gt)
    assert set(m) == {0, 2}
    assert m[0][0] == 1 and m[2][0] == 0
    assert m[0][1] == pytest.approx(0.8)
