"""Test cho file đầu vào bất thường: cache hỏng, video hỏng/cụt, upload trùng tên, link ?video=."""
from __future__ import annotations

import shutil

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from src import pipeline
from src.pipeline import ROOT, HighlightParams, analyze, file_fingerprint, main, select_highlights
from src.synthetic import make_synthetic_video
from src.utils import run_cmd



@pytest.fixture(scope="module")
def clips(tmp_path_factory):
    """Hai clip thật, khác thời lượng."""
    d = tmp_path_factory.mktemp("clips")
    return (make_synthetic_video(d / "a.mp4", duration=8.0, highlights=[(3.0, 5.0)]),
            make_synthetic_video(d / "b.mp4", duration=12.0, highlights=[(5.0, 8.0)]))


def truncated_copy(demo, out, keep):
    """Bản sao bị cụt của video demo: phần đầu file (moov) còn nguyên nên vẫn khai báo đủ 60 s."""
    full = out.with_name("faststart.mp4")
    run_cmd(["ffmpeg", "-y", "-v", "error", "-i", str(demo), "-c", "copy", "-movflags", "+faststart", str(full)])
    data = full.read_bytes()
    out.write_bytes(data[: data.index(b"mdat") + 8 + int(keep * len(data))])
    return out


# ---------------------------------------------------------------- cache
@pytest.mark.parametrize("damage", [lambda b: b[:1000], lambda b: b"", lambda b: b[:500] + bytes(400) + b[900:]],
                         ids=["truncated", "empty", "overwritten"])
def test_damaged_cache_is_recomputed(clips, damage):
    first = analyze(clips[0])
    cache = next(pipeline.CACHE_DIR.glob("*.npz"))
    good = cache.read_bytes()
    cache.write_bytes(damage(good))
    again = analyze(clips[0])
    np.testing.assert_array_equal(again.video["visual_score"], first.video["visual_score"])
    assert analyze(clips[0]).timings == again.timings       # cache đã được ghi lại, lần này đọc từ cache
    assert [p.name for p in pipeline.CACHE_DIR.iterdir()] == [cache.name]   # không sót file tạm


def test_fingerprint_sees_changes_anywhere_in_medium_file(tmp_path):
    data = bytearray(6 << 20)
    (tmp_path / "a.bin").write_bytes(data)
    data[-100] = 1
    (tmp_path / "b.bin").write_bytes(data)
    assert file_fingerprint(tmp_path / "a.bin") != file_fingerprint(tmp_path / "b.bin")


# ---------------------------------------------------------------- video hỏng
def test_intact_video_has_no_warning(demo_video):
    assert analyze(demo_video).warning is None


def test_truncated_video_is_reported(demo_video, tmp_path):
    path = truncated_copy(demo_video, tmp_path / "cut.mp4", keep=1 / 3)
    assert "chỉ đọc được" in analyze(path).warning
    assert "chỉ đọc được" in analyze(path).warning          # vẫn còn khi đọc lại từ cache


@pytest.mark.parametrize("mode", ["budget", "peaks", "knapsack"])
def test_highlights_stay_in_readable_part(demo_video, tmp_path, mode):
    analysis = analyze(truncated_copy(demo_video, tmp_path / "cut.mp4", keep=1 / 3))
    rising = np.linspace(0.0, 1.0, analysis.n_steps)        # điểm cao nhất nằm ở phần không có hình
    _, segments = select_highlights(analysis, HighlightParams(mode=mode), rising)
    assert segments
    assert max(s.end for s in segments) <= analysis.video["decoded_s"] < 25.0


def test_cli_prints_truncation_warning(demo_video, tmp_path, capsys):
    path = truncated_copy(demo_video, tmp_path / "cut.mp4", keep=1 / 3)
    main([str(path), "--out", str(tmp_path / "out.mp4")])
    assert "chỉ đọc được" in capsys.readouterr().out


def test_video_without_decodable_frames_fails_clearly(demo_video, tmp_path):
    path = truncated_copy(demo_video, tmp_path / "head.mp4", keep=0)
    with pytest.raises(RuntimeError, match="Không giải mã được khung hình"):
        analyze(path)


# ---------------------------------------------------------------- web
def start_app(tmp_path, videos=(), link=None) -> AppTest:
    shutil.copy(ROOT / "app.py", tmp_path / "app.py")
    (tmp_path / "sample_data").mkdir()
    for v in videos:
        shutil.copy(v, tmp_path / "sample_data")
    app = AppTest.from_file(str(tmp_path / "app.py"), default_timeout=120)
    if link:
        app.query_params["video"] = link
    return app.run()


def duration_shown(app) -> str:
    return next(m.value for m in app.metric if m.label == "Thời lượng")


def test_uploads_with_same_name_and_size_stay_separate(tmp_path, clips):
    a, b = (c.read_bytes() for c in clips)
    size = max(len(a), len(b))                              # đệm cho bằng kích thước; MP4 bỏ qua phần đệm
    app = start_app(tmp_path)
    for data, expected in ((a, "00:08.0"), (b, "00:12.0"), (a, "00:08.0")):
        app.file_uploader[0].set_value(("clip.mp4", data.ljust(size, b"\0"), "video/mp4")).run()
        assert not app.exception
        assert duration_shown(app) == expected
    assert len(list((tmp_path / ".cache" / "uploads").rglob("*.mp4"))) == 2    # tải lại file cũ không tạo bản thứ 3


def test_sidebar_choice_overrides_video_link(tmp_path, clips):
    app = start_app(tmp_path, clips, link="sample_data/b.mp4")
    assert duration_shown(app) == "00:12.0"
    next(s for s in app.sidebar.slider if "Giữ lại" in s.label).set_value(10).run()
    assert duration_shown(app) == "00:12.0"                 # đổi tham số không làm mất video đang mở
    next(r for r in app.sidebar.radio if r.label == "Nguồn video").set_value("Có sẵn trong máy").run()
    next(s for s in app.sidebar.selectbox if s.label == "Video").select_index(0).run()
    assert not app.exception
    assert duration_shown(app) == "00:08.0"


def test_app_warns_about_truncated_video(demo_video, tmp_path):
    truncated_copy(demo_video, tmp_path / "cut.mp4", keep=1 / 3)
    app = start_app(tmp_path, [tmp_path / "cut.mp4"], link="sample_data/cut.mp4")
    assert not app.exception
    assert any("chỉ đọc được" in w.value for w in app.warning)


@pytest.mark.parametrize("kind", ["not_a_video", "no_frames"])
def test_app_shows_error_for_unreadable_video(demo_video, tmp_path, kind):
    path = tmp_path / "bad.mp4"
    if kind == "not_a_video":
        path.write_bytes(b"not a video" * 100)
    else:
        truncated_copy(demo_video, path, keep=0)
    app = start_app(tmp_path, [path], link="sample_data/bad.mp4")
    assert not app.exception
    assert any("Không đọc được video" in e.value for e in app.error)
