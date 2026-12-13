"""Các lệnh trong README phải cho ra đúng dữ liệu đã mô tả và không ghi đè kết quả của nhau."""
from __future__ import annotations

import subprocess
import sys
import warnings

import pandas as pd
import pytest

from src.evaluate import load_ground_truth
from src.learned_fusion import load_model
from src.pipeline import ROOT, analyze, preset_params, select_highlights
from src.utils import probe_video


def test_synthetic_command_matches_ground_truth(tmp_path):
    out = tmp_path / "synthetic_demo.mp4"
    subprocess.run([sys.executable, "-m", "src.synthetic", str(out)], cwd=ROOT, check=True, capture_output=True)
    assert probe_video(out)["duration"] == pytest.approx(60.0, abs=0.5)

    gt = load_ground_truth(ROOT / "sample_data" / "ground_truth.json")["synthetic_demo.mp4"]
    params = preset_params("event")
    params.target_duration = sum(e - s for s, e in gt)
    _, segments = select_highlights(analyze(out), params)
    assert len(segments) == len(gt)
    for seg, (start, end) in zip(sorted(segments, key=lambda s: s.start), gt):
        assert start - 1 <= seg.start and seg.end <= end + 1


def test_custom_eval_keeps_results_of_each_preset(tmp_path, monkeypatch):
    monkeypatch.setenv("MPLBACKEND", "Agg")
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import evaluate_custom
    for preset in ("event", "football"):
        evaluate_custom.main(["--preset", preset, "--out-dir", str(tmp_path)])
    event = pd.read_csv(tmp_path / "custom_eval_event.csv")
    assert event["f1"].min() > 0.9                       # số liệu trong báo cáo, mục 4.7
    assert (tmp_path / "custom_eval_football.csv").exists()
    assert (tmp_path / "figures" / "custom_eval_event.png").exists()


def test_model_matches_installed_sklearn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")                   # InconsistentVersionWarning -> lỗi
        assert load_model() is not None
