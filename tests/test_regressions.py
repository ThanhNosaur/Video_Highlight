"""Test hồi quy cho các lỗi đã tái hiện: video ngắn, chọn đoạn, knapsack rỗng, kết quả xuất cũ trên web."""
from __future__ import annotations

import shutil

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from src.fusion_cutter import select_by_peaks
from src.pipeline import ROOT, Analysis, HighlightParams, main, select_highlights
from src.synthetic import make_synthetic_video
from src.utils import run_cmd
from src.video_analyzer import analyze_video

HOP = 0.5


def bump(n: int, center: int, width: float = 5.0) -> np.ndarray:
    return np.exp(-(((np.arange(n) - center) / width) ** 2))


@pytest.fixture(scope="module")
def static_silent_video(tmp_path_factory):
    """Video đứng yên, không tiếng: không có tín hiệu nổi bật nào."""
    path = tmp_path_factory.mktemp("static") / "static.mp4"
    run_cmd(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=gray:s=320x240:r=25:d=10", str(path)])
    return path


# ---------------------------------------------------------------- video ngắn
@pytest.mark.parametrize("duration", [1.0, 2.0, 6.0])
def test_short_video_is_analyzed(tmp_path, duration):
    path = make_synthetic_video(tmp_path / "short.mp4", duration=duration, highlights=[(0.5, duration)])
    v = analyze_video(path)
    assert len(v["shot_density"]) == len(v["visual_score"]) == len(v["timestamps"])


# ---------------------------------------------------------------- chọn theo đỉnh
@pytest.mark.parametrize("edge", [0, 199])
def test_peak_at_video_edge_is_selected(edge):
    score = np.maximum(0.5 * bump(200, 80), bump(200, edge))
    segments = select_by_peaks(score, HOP, duration=100.0, target_duration=60.0)
    edge_time = (edge + 0.5) * HOP
    assert any(s.start <= edge_time <= s.end for s in segments)


def test_flat_score_has_no_highlight():
    assert select_by_peaks(np.zeros(200), HOP, duration=100.0, min_score=0.0) == []


def test_first_peak_respects_min_score():
    assert select_by_peaks(0.5 * bump(200, 100), HOP, duration=100.0, min_score=0.9) == []


def test_single_segment_is_trimmed_to_target_around_peak():
    segments = select_by_peaks(bump(200, 100), HOP, duration=100.0, target_duration=7.0, pre_pad=8.0, post_pad=6.0)
    assert len(segments) == 1
    assert segments[0].duration == pytest.approx(7.0)
    peak = 100.5 * HOP                                   # giữ đúng tỷ lệ lùi/kéo 8:6
    assert peak - segments[0].start == pytest.approx(4.0)


# ---------------------------------------------------------------- knapsack
def test_knapsack_selects_within_budget_when_video_has_no_cuts():
    n = 60                                               # 30 s, một cảnh duy nhất: ngân sách 4.5 s < shot 6 s
    analysis = Analysis("x.mp4", {"duration": 30.0}, HOP, {"timestamps": np.zeros(n)},
                        {"timestamps": np.zeros(n), "cut_times": np.array([])})
    _, segments = select_highlights(analysis, HighlightParams(mode="knapsack"), bump(n, 30))
    assert 0 < sum(s.duration for s in segments) <= 0.15 * 30.0


# ---------------------------------------------------------------- không có highlight
def test_cli_reports_no_highlight_cleanly(static_silent_video, tmp_path):
    out = tmp_path / "out.mp4"
    with pytest.raises(SystemExit) as err:
        main([str(static_silent_video), "--out", str(out)])
    assert "Không tìm thấy đoạn highlight" in str(err.value)
    assert not out.exists()


# ---------------------------------------------------------------- web
def open_app(tmp_path, video) -> AppTest:
    """Chạy bản sao app.py trong thư mục tạm để không ghi đè outputs/ của dự án."""
    shutil.copy(ROOT / "app.py", tmp_path / "app.py")
    (tmp_path / "sample_data").mkdir()
    shutil.copy(video, tmp_path / "sample_data" / "clip.mp4")
    app = AppTest.from_file(str(tmp_path / "app.py"), default_timeout=120)
    app.query_params["video"] = "sample_data/clip.mp4"
    return app.run()


def test_app_hides_render_after_segments_change(tmp_path):
    app = open_app(tmp_path, ROOT / "sample_data" / "synthetic_demo.mp4")
    next(b for b in app.button if "Cắt & ghép" in b.label).click().run()
    assert len(app.success) == 1

    target = next(s for s in app.sidebar.slider if "mục tiêu" in s.label)
    target.set_value(10).run()
    assert not app.exception
    assert len(app.success) == 0
    assert any("đã thay đổi" in i.value for i in app.info)

    next(s for s in app.sidebar.slider if "mục tiêu" in s.label).set_value(90).run()
    assert len(app.success) == 1                         # quay lại đúng cấu hình đã xuất


def test_app_explains_when_no_highlight(tmp_path, static_silent_video):
    app = open_app(tmp_path, static_silent_video)
    assert not app.exception
    assert any("Không tìm thấy đoạn highlight" in i.value for i in app.info)
    assert next(m for m in app.metric if "nén" in m.label).value == "—"
