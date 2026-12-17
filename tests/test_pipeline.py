"""Kiểm thử end-to-end trên video tổng hợp (pha gay cấn biết trước ở 12–18 s).

Chạy:  pytest tests/ -v
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.audio_analyzer import analyze_audio  # noqa: E402
from src.evaluate import f1_overlap, temporal_iou  # noqa: E402
from src.fusion_cutter import (  # noqa: E402
    cut_segments, knapsack_select, segments_to_mask, select_by_budget, select_by_knapsack, shot_segments,
)
from src.pipeline import HighlightParams, analyze, run, select_highlights  # noqa: E402
from src.synthetic import make_synthetic_video  # noqa: E402
from src.utils import probe_video  # noqa: E402
from src.video_analyzer import analyze_video  # noqa: E402

HL = (12.0, 18.0)


@pytest.fixture(scope="session")
def synth_video(tmp_path_factory):
    return make_synthetic_video(tmp_path_factory.mktemp("data") / "synth.mp4", duration=30.0, highlights=[HL])


def _ratio(ts, score):
    inside = (ts >= HL[0] + 1) & (ts <= HL[1] - 1)
    outside = (ts < HL[0] - 2) | (ts > HL[1] + 2)
    return score[inside].mean() / (score[outside].mean() + 1e-6)


def test_probe(synth_video):
    info = probe_video(synth_video)
    assert abs(info["duration"] - 30.0) < 0.5
    assert info["has_audio"]


def test_audio_scores_highlight_higher(synth_video):
    a = analyze_audio(synth_video)
    assert a["has_audio"]
    assert _ratio(a["timestamps"], a["audio_score"]) > 2.0


def test_video_scores_highlight_higher(synth_video):
    v = analyze_video(synth_video)
    assert _ratio(v["timestamps"], v["visual_score"]) > 2.0
    # phải phát hiện được các lần chuyển cảnh trong đoạn highlight
    cuts_in = [t for t in v["cut_times"] if HL[0] - 0.5 <= t <= HL[1] + 0.5]
    assert len(cuts_in) >= 4


def test_fusion_selects_highlight_and_renders(synth_video, tmp_path):
    params = HighlightParams(target_duration=6.0, pre_pad=3.0, post_pad=3.0, min_peak_distance_s=5.0)
    out = tmp_path / "hl.mp4"
    res = run(synth_video, out, params)
    pred = [(s.start, s.end) for s in res["segments"]]
    assert temporal_iou(pred, [HL], duration=30.0) >= 0.6
    info = probe_video(out)
    assert info["duration"] > 3.0 and info["has_audio"]


def test_knapsack_mode(synth_video):
    analysis = analyze(synth_video)
    params = HighlightParams(mode="knapsack", budget_ratio=0.2)
    score, segs = select_highlights(analysis, params)
    mask = segments_to_mask(segs, analysis.n_steps, analysis.hop_s)
    assert mask.sum() <= 0.2 * analysis.n_steps + 1
    gt = segments_to_mask([HL], analysis.n_steps, analysis.hop_s)
    assert f1_overlap(mask, gt)[2] > 0.6


def test_knapsack_optimal_small():
    picked = knapsack_select(np.array([6.0, 10.0, 12.0]), np.array([1, 2, 3]), 5)
    assert picked.tolist() == [False, True, True]


def test_shot_segments_cover_video():
    shots = shot_segments(np.array([5.0, 5.3, 20.0]), 30.0, max_shot_s=6.0)
    assert shots[0][0] == 0.0 and abs(shots[-1][1] - 30.0) < 1e-9
    assert all(e - s <= 6.0 + 1e-9 for s, e in shots)
    assert all(abs(shots[i][1] - shots[i + 1][0]) < 1e-9 for i in range(len(shots) - 1))


# ---------------------------------------------------------------- chọn theo ngân sách (giống benchmark)
def test_select_by_budget_matches_benchmark_selection():
    score = np.zeros(100)
    score[20:30] = 1.0
    score[33:40] = 0.9                                   # hai cụm cách nhau 1.5 s -> nối thành một đoạn
    segs = select_by_budget(score, 0.5, budget_s=8.5)
    assert [(s.start, s.end) for s in segs] == [(10.0, 20.0)]
    assert segs[0].rank == 1 and segs[0].peak_score == 1.0


def test_select_by_budget_flat_score_selects_nothing():
    assert select_by_budget(np.full(100, 0.3), 0.5, budget_s=10.0) == []


def test_cut_segments_peaks_puts_fixed_window_around_each_peak():
    score = np.zeros(200)                                     # 100 s, bước 0.5 s
    score[39:42] = [0.5, 1.0, 0.5]                            # đỉnh ở bước 40 -> t = 20.25 s
    score[119:122] = [0.4, 0.8, 0.4]                          # đỉnh ở bước 120 -> t = 60.25 s
    cut = {"mode": "peaks", "pre_s": 6.0, "post_s": 4.0, "min_dist_s": 10.0}
    segs = [(s.start, s.end) for s in cut_segments(score, 0.5, 100.0, 20.0, cut)]
    assert segs == [pytest.approx((14.25, 24.25)), pytest.approx((54.25, 64.25))]
    budget = {"mode": "budget", "merge_gap_s": 0.0, "min_len_s": 1.0}
    assert [(s.start, s.end) for s in cut_segments(score, 0.5, 100.0, 3.0, budget)] == [(19.5, 21.0), (59.5, 61.0)]
    assert cut_segments(np.full(200, 0.3), 0.5, 100.0, 20.0, cut) == []          # điểm phẳng -> không chọn gì


def test_default_params_cut_like_the_benchmark():
    from src.fusion_cutter import DEFAULT_CUT
    p = HighlightParams()
    assert p.cut_spec() == DEFAULT_CUT
    assert HighlightParams(mode="budget", merge_gap_s=1.0, min_len_s=3.0).cut_spec() == \
        {"mode": "budget", "merge_gap_s": 1.0, "min_len_s": 3.0}


def test_budget_is_ratio_of_duration_unless_target_given():
    assert HighlightParams(keep_ratio=0.25).budget_s(40.0) == 10.0
    assert HighlightParams(target_duration=6.0).budget_s(40.0) == 6.0
    assert HighlightParams(keep_ratio=0.5, target_duration=99.0).budget_s(10.0) == 10.0
