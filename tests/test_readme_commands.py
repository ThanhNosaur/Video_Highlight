"""Các lệnh trong README phải cho ra đúng dữ liệu đã mô tả và không ghi đè kết quả của nhau."""
from __future__ import annotations

import subprocess
import sys
import warnings

import pandas as pd
import pytest

from src.evaluate import load_ground_truth
from src.learned_fusion import load_model
from src.pipeline import ROOT, HighlightParams, analyze, select_highlights
from src.utils import probe_video


def test_synthetic_command_matches_ground_truth(tmp_path):
    out = tmp_path / "synthetic_demo.mp4"
    subprocess.run([sys.executable, "-m", "src.synthetic", str(out)], cwd=ROOT, check=True, capture_output=True)
    assert probe_video(out)["duration"] == pytest.approx(60.0, abs=0.5)

    gt = load_ground_truth(tmp_path / "ground_truth.json")["synthetic_demo.mp4"]     # lệnh ghi luôn file nhãn
    params = HighlightParams(w_audio=0.5, w_video=0.5, mode="budget", target_duration=sum(e - s for s, e in gt))
    _, segments = select_highlights(analyze(out), params)
    assert len(segments) == len(gt)
    for seg, (start, end) in zip(sorted(segments, key=lambda s: s.start), gt):
        assert start - 1 <= seg.start and seg.end <= end + 1


def test_custom_eval_writes_results(tmp_path, monkeypatch, demo_video):
    monkeypatch.setenv("MPLBACKEND", "Agg")
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import evaluate_custom
    evaluate_custom.main(["--gt", str(demo_video.with_name("ground_truth.json")), "--out-dir", str(tmp_path)])
    df = pd.read_csv(tmp_path / "custom_eval.csv")
    assert df.loc[df.config == "Multimodal Fusion", "f1"].min() > 0.9        # số liệu trong báo cáo, mục 4.7
    assert (tmp_path / "figures" / "custom_eval.png").exists()


def test_model_matches_installed_sklearn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")                   # InconsistentVersionWarning -> lỗi
        assert load_model() is not None


def test_default_cut_is_the_one_benchmark_chose():
    from src.fusion_cutter import DEFAULT_CUT
    assert load_model()["meta"]["cut"] == DEFAULT_CUT      # chạy lại benchmark thì sửa DEFAULT_CUT theo
