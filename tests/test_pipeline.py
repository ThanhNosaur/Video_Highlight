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
    knapsack_select, segments_to_mask, select_by_knapsack, shot_segments,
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
