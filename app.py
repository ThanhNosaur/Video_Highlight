"""Web Demo – Tự động tạo video Highlight đa phương thức (CS232 – UIT).

Ba màn hình: chọn video → xem và đối chiếu các đoạn → tải bản đã ghép. CSS và khối HTML nằm ở src/ui.py.
Chọn đoạn đúng như benchmark Olympic Highlights; video có nhãn được chấm điểm ngay trên trang.
Chạy:  streamlit run app.py
"""
from __future__ import annotations

import base64
import hashlib
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src import ui  # noqa: E402
from src.audio_analyzer import load_audio, mel_spectrogram_db  # noqa: E402
from src.evaluate import SPORT_VI, TEST_COMPETITION, load_olympic, match_events, sports_scores  # noqa: E402
from src.fusion_cutter import DEFAULT_CUT, cut_and_concat  # noqa: E402
from src.learned_fusion import build_features, load_model, predict_score  # noqa: E402
from src.pipeline import HighlightParams, analyze, file_fingerprint, fused_score, select_highlights  # noqa: E402
from src.utils import probe_video, smooth  # noqa: E402
from src.video_analyzer import extract_keyframe  # noqa: E402

UPLOAD_DIR = ROOT / ".cache" / "uploads"
OUT_DIR = ROOT / "outputs"
OLYMPIC_DIR = ROOT / "data" / "olympic_highlights"
DEMO_VIDEO = "javelin_2"  # video test chọn sẵn khi mở web
VIDEO_EXT = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v"}
SRC_OLYMPIC, SRC_UPLOAD, SRC_LOCAL = "Olympic Highlights", "Tải video lên", "Video có sẵn"
AI, VIDEO_ONLY, AUDIO_ONLY = "Hình ảnh và âm thanh", "Chỉ hình ảnh", "Chỉ âm thanh"
TAB_PREVIEW, TAB_LABELS, TAB_COMPARE, TAB_SIGNALS = ("Xem trước", "Đối chiếu lượt thi", "So sánh cách chọn",
                                                     "Hình ảnh và âm thanh")
PICK, RESULT, EXPORT = "pick", "result", "export"      # ba màn hình, lưu trong session_state["view"]
PAGE_SIZE = 4            # số đoạn mỗi trang trong danh sách
N_RANDOM = 10            # baseline ngẫu nhiên: trung bình 10 seed, như benchmark
NO_BAR = {"displayModeBar": False}

st.set_page_config(page_title="Video Highlight · CS232", page_icon="🎬", layout="wide", initial_sidebar_state="locked")
ss = st.session_state
st.html(ui.CSS)


# --------------------------------------------------------------------------- #
# Dữ liệu
# --------------------------------------------------------------------------- #
def list_local_videos() -> list[Path]:
    """Video trong sample_data/ và data/ (trừ bộ Olympic, đã có mục riêng)."""
    found = []
    for base in (ROOT / "sample_data", ROOT / "data"):
        if base.exists():
            found += [p for p in base.rglob("*") if p.suffix.lower() in VIDEO_EXT and OLYMPIC_DIR not in p.parents]
    return sorted(found, key=lambda p: (p.parent.name, p.name))


@st.cache_resource(show_spinner=False)
def olympic_videos(root: str) -> dict:
    """{đường dẫn video: SportVideo} của các video Olympic đã tải; rỗng nếu chưa chuẩn bị dữ liệu."""
    if not (Path(root) / "videos.csv").exists():
        return {}
    return {str(v.path.resolve()): v for v in load_olympic(root) if v.path.exists()}


def event_name(v) -> str:
    """'Ném lao nam', 'Nhảy cao nữ'…"""
    return " ".join(filter(None, [SPORT_VI.get(v.sport, v.sport), {"M": "nam", "W": "nữ"}.get(v.sex)]))


def edition(v) -> str:
    """'World Championships London 2017' -> 'London 2017'."""
    return " ".join(v.competition.split()[-2:])


def olympic_labels(videos: dict) -> dict[str, str]:
    """Tên trong hộp chọn; thêm mã video khi hai video trùng tên."""
    names = {k: f"{event_name(v)} · {edition(v)}" for k, v in videos.items()}
    count = list(names.values()).count
    return {k: n if count(n) == 1 else f"{n} · {videos[k].video_id}" for k, n in names.items()}


def save_upload(up) -> Path:
    """Lưu file tải lên theo hash nội dung, để hai file khác nhau nhưng trùng tên không bị nhầm lẫn."""
    up.seek(0)
    digest = hashlib.file_digest(up, "sha1").hexdigest()[:16]
    dest = UPLOAD_DIR / digest / Path(up.name).name
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".part")
        up.seek(0)
        with open(tmp, "wb") as f:
            shutil.copyfileobj(up, f)
        os.replace(tmp, dest)
    return dest


@st.cache_resource(show_spinner=False)
def get_model():
    return load_model()


@st.cache_data(show_spinner=False, max_entries=4)
def get_mel(path: str, fingerprint: str):
    y = load_audio(path)
    return mel_spectrogram_db(y) if y.size else None


@st.cache_data(show_spinner=False, max_entries=500)
def thumbnail(path: str, fingerprint: str, t: float) -> str | None:
    """Khung hình tại thời điểm t, dạng data URI để nhúng vào HTML."""
    img = ROOT / ".cache" / "keyframes" / fingerprint / f"{t:.1f}.jpg"
    if not img.exists():
        img.parent.mkdir(parents=True, exist_ok=True)
        try:
            extract_keyframe(path, t, img)
        except Exception:  # noqa: BLE001 – thiếu ảnh thì hiện biểu tượng thay thế
            return None
    return "data:image/jpeg;base64," + base64.b64encode(img.read_bytes()).decode() if img.exists() else None


def run_analysis(path: str, fingerprint: str):
    if ss.get("analysis") is not None and ss.get("analysis_fp") == fingerprint:
        return ss["analysis"]
    bar = st.progress(0.0, text="Đang phân tích…")
    analysis = analyze(path, progress=lambda f, msg: bar.progress(min(1.0, f), text=msg))
    bar.empty()
    ss.update(analysis=analysis, analysis_fp=fingerprint, rendered=None)
    return analysis


def method_score(method: str, analysis, params: HighlightParams) -> np.ndarray:
    """Điểm S(t) theo 1 cách chấm: mô hình AI hoặc heuristic một nhánh (w_audio = 0 / 1)."""
    if method == AI:
        X = build_features(analysis.audio, analysis.video, analysis.hop_s)
        return predict_score(model_bundle["model"], X, analysis.hop_s, params.sigma_s)
    w_a = 1.0 if method == AUDIO_ONLY and analysis.audio.get("has_audio", True) else 0.0
    return fused_score(analysis, HighlightParams(w_audio=w_a, w_video=1 - w_a, sigma_s=params.sigma_s))


# --------------------------------------------------------------------------- #
# Callback điều hướng
# --------------------------------------------------------------------------- #
def drop_video_link():
    """Người dùng tự chọn video -> bỏ ?video=... để lựa chọn mới có hiệu lực."""
    st.query_params.pop("video", None)


def open_source(source: str, video: str | None = None):
    drop_video_link()
    ss.update(source=source, view=PICK)
    if source == SRC_UPLOAD:
        ss.update(upload=None, upload_round=ss.get("upload_round", 0) + 1)      # ô tải tệp mới, không nhớ tệp cũ
    elif video:
        ss["olympic_video" if source == SRC_OLYMPIC else "local_video"] = video


def change_video():
    """Nút Đổi video: từ kết quả về màn hình chọn video; ở màn hình chọn thì chuyển sang tải lên, và ngược lại."""
    if ss["view"] != PICK:
        drop_video_link()
        ss["view"] = PICK
    elif ss["source"] == SRC_UPLOAD and not ss.get("upload"):
        open_source(sources[0] if sources[0] != SRC_UPLOAD else SRC_LOCAL)
    else:
        open_source(SRC_UPLOAD)


def go_to(tab: str):
    ss.update(view=RESULT, tab=tab)


def pick_segment(i: int):
    ss["segment"] = i


def turn_page(step: int):
    ss["page"] += step


# --------------------------------------------------------------------------- #
# Thành phần dùng lại
# --------------------------------------------------------------------------- #
def value_slider(label: str, key: str, text, *args, **kwargs):
    """Thanh trượt có giá trị hiện ở góc phải của nhãn."""
    with st.container(key=f"val_{key}"):
        value = st.slider(label, *args, key=key, **kwargs)
        st.html(f'<div class="val">{text(value)}</div>', width="content")
    return value


def header(text: str, eyebrow: list[str]):
    """Tiêu đề trang; trả về container để thêm nút ở bên phải."""
    box = st.container(horizontal=True, vertical_alignment="center", key="head")
    box.html(ui.title(text, eyebrow))
    return box


def hit_card(key: str, html: str, label: str, active: bool, on_click, *args):
    """Thẻ HTML bấm được: một nút trong suốt phủ kín thẻ (vẫn dùng được bằng bàn phím)."""
    with st.container(key=f"hit_{'on_' if active else ''}{key}"):
        st.html(html)
        st.button(label, key=f"btn_{key}", on_click=on_click, args=args)


def player(key: str, path: str, tag: str | None = None, **kwargs):
    with st.container(key=f"player_{key}"):
        st.video(path, **kwargs)
        if tag:
            st.html(f'<div class="tag">{tag}</div>', width="content")


def signal_chart(t, y, color: str, fill: str, duration: float, key: str, height: int, hover: list[str], marker=None):
    """Đường điểm theo thời gian, không lề để thẳng hàng với các dải HTML bên dưới. marker: thời điểm đang xem."""
    fig = go.Figure(go.Scatter(x=t, y=y, line=dict(color=color, width=1.8), fill="tozeroy", fillcolor=fill,
                               customdata=hover, hovertemplate="%{customdata}<extra></extra>"))
    if marker is not None:
        fig.add_vline(x=marker, line=dict(color=ui.AMBER, width=2))
        side = "left" if marker < 0.04 * duration else "right" if marker > 0.96 * duration else "center"
        fig.add_annotation(x=marker, y=1, yref="paper", yanchor="top", xanchor=side, text=ui.clock(marker),
                           showarrow=False, bgcolor=ui.AMBER, borderpad=4,
                           font=dict(color="#fff", size=13, family="Source Code Pro"))
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="#fff", plot_bgcolor="#fff",
                      showlegend=False, hovermode="x", hoverlabel=dict(bgcolor=ui.INK, font=dict(color="#fff", size=14)))
    fig.update_xaxes(range=[0, duration], visible=False, fixedrange=True)
    fig.update_yaxes(range=[0, 1.05], tickvals=[0, 0.35, 0.7, 1.04], showticklabels=False, gridcolor=ui.LINE,
                     zeroline=False, fixedrange=True)
    st.plotly_chart(fig, width="stretch", theme=None, config=NO_BAR, key=key)


# --------------------------------------------------------------------------- #
# Cách cắt đoạn
# --------------------------------------------------------------------------- #
model_bundle = get_model()
meta = (model_bundle or {}).get("meta", {})
best_cut = meta.get("cut", DEFAULT_CUT)      # cách cắt benchmark chọn bằng CV (lưu trong mô hình)
if best_cut["mode"] == "peaks":              # tham số HighlightParams: (nhãn, nhỏ nhất, lớn nhất, mặc định)
    CUT_FIELDS = {"pre_pad": ("Thời gian lấy trước đỉnh", 0.0, 15.0, float(best_cut["pre_s"])),
                  "post_pad": ("Thời gian lấy sau đỉnh", 0.0, 15.0, float(best_cut["post_s"])),
                  "min_peak_distance_s": ("Khoảng cách tối thiểu giữa hai đỉnh", 1.0, 30.0, float(best_cut["min_dist_s"]))}
else:
    CUT_FIELDS = {"merge_gap_s": ("Nối các đoạn cách nhau dưới", 0.0, 10.0, float(best_cut["merge_gap_s"])),
                  "min_len_s": ("Độ dài đoạn tối thiểu", 0.0, 10.0, float(best_cut["min_len_s"]))}
CUT_FIELDS["sigma_s"] = ("Mức làm mượt đường điểm", 0.0, 5.0, 1.5)
CUT_DEFAULTS = {k: f[3] for k, f in CUT_FIELDS.items()}


def load_cut_sliders():
    """Mở hộp thoại: thanh trượt bắt đầu từ cách cắt đang áp dụng."""
    ss.update({f"cut_{k}": v for k, v in ss["cut_values"].items()})


@st.dialog("Tùy chỉnh cách cắt", width="medium")
def cut_dialog():
    peaks = best_cut["mode"] == "peaks"
    st.html('<p class="sub">' + ("Mỗi đoạn bắt đầu trước và kết thúc sau thời điểm nổi bật nhất." if peaks else
                                 "Lấy các thời điểm có điểm cao nhất rồi ghép thành đoạn.") + "</p>")
    example = st.container()
    values = {k: value_slider(label, f"cut_{k}", lambda v: f"{ui.num(v)} giây", lo, hi, step=0.5)
              for k, (label, lo, hi, _) in CUT_FIELDS.items()}
    if peaks:
        pre, post, peak = values["pre_pad"], values["post_pad"], ss.get("example_peak")
        left, mid, right = ((ui.clock(peak - pre), f"Đỉnh lúc {ui.clock(peak)}", ui.clock(peak + post))
                            if peak is not None else ("Bắt đầu", "Đỉnh", "Kết thúc"))
        example.html(f'<div class="ex"><div><b>Sớm hơn {ui.num(pre)} giây</b><b>Muộn hơn {ui.num(post)} giây</b></div>'
                     f'<div class="cutbar"><i style="width:{100 * pre / max(pre + post, 0.1):.1f}%"></i></div>'
                     f"<div><code>{left}</code><strong>{mid}</strong><code>{right}</code></div></div>")
    with st.container(horizontal=True, horizontal_alignment="distribute"):
        if st.button("Đặt lại"):
            ss["cut_values"] = dict(CUT_DEFAULTS)
            st.rerun()
        if st.button("Áp dụng", type="primary", width=130):
            ss["cut_values"] = values
            st.rerun()


# --------------------------------------------------------------------------- #
# Trạng thái và thanh bên
# --------------------------------------------------------------------------- #
olympic = olympic_videos(str(OLYMPIC_DIR))
olympic_names = olympic_labels(olympic)
olympic_keys = sorted(olympic, key=lambda k: (olympic[k].competition != TEST_COMPETITION, olympic[k].sport,
                                              olympic[k].video_id))
demo_key = next((k for k in olympic_keys if olympic[k].video_id == DEMO_VIDEO), next(iter(olympic_keys), None))
local_keys = [str(p.resolve()) for p in list_local_videos()]
sources = ([SRC_OLYMPIC] if olympic else []) + [SRC_UPLOAD, SRC_LOCAL]
methods = ([AI] if model_bundle else []) + [VIDEO_ONLY, AUDIO_ONLY]

ss.setdefault("view", PICK)
ss.setdefault("cut_values", dict(CUT_DEFAULTS))
ss.setdefault("keep_pct", 25)

# Link mở thẳng 1 video trong thư mục dự án (tiện khi demo): http://localhost:8501/?video=sample_data/synthetic_demo.mp4
linked = False
if st.query_params.get("video"):
    cand = (ROOT / st.query_params["video"]).resolve()
    if cand.is_file() and ROOT in cand.parents and cand.suffix.lower() in VIDEO_EXT:
        linked = True
        if str(cand) in olympic:
            ss.update(source=SRC_OLYMPIC, olympic_video=str(cand))
        else:
            local_keys += [] if str(cand) in local_keys else [str(cand)]
            ss.update(source=SRC_LOCAL, local_video=str(cand))

video_path: str | None = None
with st.sidebar:
    st.html(ui.BRAND + '<div class="rule"></div>')
    source = st.selectbox("Nguồn video", sources, key="source", on_change=drop_video_link, icon=":material/video_library:")
    if source == SRC_OLYMPIC:
        if ss.get("olympic_video") not in olympic:      # lần đầu mở: chọn sẵn video dùng để demo
            ss["olympic_video"] = demo_key
        video_path = st.selectbox("Video", olympic_keys, key="olympic_video", format_func=lambda k: olympic_names[k],
                                  on_change=drop_video_link, label_visibility="collapsed")
    elif source == SRC_LOCAL and local_keys:
        video_path = st.selectbox("Video", local_keys, key="local_video", format_func=lambda k: Path(k).name,
                                  on_change=drop_video_link, label_visibility="collapsed")
    elif source == SRC_LOCAL:
        st.info("Chưa có video trong sample_data/ hoặc data/. Chạy `python -m src.synthetic` để tạo video mẫu.")
    elif ss.get("upload"):
        video_path = ss["upload"]
    video_meta = st.container()      # container (không phải st.empty) để nội dung không nhấp nháy khi chạy lại
    st.html('<div class="rule"></div>')
    help_ai = ""
    if "cv_ap" in meta:
        help_ai = (f"“{AI}” dùng mô hình GBM học từ {meta.get('trained_on', 'Olympic Highlights')} "
                   f"(AP đánh giá chéo {ui.num(meta['cv_ap'], 3)}, AP tập kiểm tra {ui.num(meta.get('test_ap', 0), 3)}). ")
    method = st.radio("Chọn đoạn dựa trên", methods,
                      help=help_ai + "Hai cách còn lại chỉ dùng một loại tín hiệu, không qua huấn luyện.")
    st.html('<div class="rule"></div>')
    keep_pct = value_slider("Thời lượng giữ lại", "keep_pct", lambda v: f"{v}%", 5, 50, step=1)
    kept_text = st.container()
    open_cut = st.button("Tùy chỉnh cách cắt", icon=":material/tune:", width="stretch", on_click=load_cut_sliders)
    st.html(ui.FOOTER)

if open_cut:
    cut_dialog()
params = HighlightParams(keep_ratio=keep_pct / 100, mode=best_cut["mode"], **ss["cut_values"])
cut = params.cut_spec()


def show_kept(seconds: float):
    kept_text.html(f'<div class="meta" style="font-size:16px">Khoảng <b>{ui.words(seconds)}</b></div>')


# --------------------------------------------------------------------------- #
# Màn hình tải lên
# --------------------------------------------------------------------------- #
if source == SRC_UPLOAD and not video_path:
    ss["view"] = PICK
    header("Tải video lên", ["Video từ máy tính"]).button("Đổi video", icon=":material/refresh:", on_click=change_video)
    with st.container(key="card_drop"), st.container(key="drop"):
        st.html(f'<div class="drop"><span class="tile">{ui.icon("cloud_upload", 38)}</span><h2>Kéo video vào đây</h2>'
                "MP4, MOV, MKV, AVI, WebM hoặc M4V&ensp;·&ensp;Tối đa 2 GB</div>")
        up = st.file_uploader("Chọn video", type=[e[1:] for e in VIDEO_EXT], label_visibility="collapsed",
                              key=f"uploader_{ss.get('upload_round', 0)}")
    if up is not None:
        ss["upload"] = str(save_upload(up))
        st.rerun()
    ready = []
    if demo_key:
        v = olympic[demo_key]
        ready.append((SRC_OLYMPIC, demo_key, f"Chung kết {event_name(v).lower()}", f"Olympic Highlights  ·  {edition(v)}",
                      thumbnail(demo_key, file_fingerprint(demo_key), v.highlights_s()[0][0] + 3)))
    if local_keys:
        sample = next((k for k in local_keys if Path(k).name == "synthetic_demo.mp4"), local_keys[0])
        ready.append((SRC_LOCAL, sample, Path(sample).name, f"Thư mục {Path(sample).parent.name}", None))
    if ready:
        with st.container(key="card_ready"):
            st.html(ui.heading("Hoặc mở video có sẵn"))
            for col, (src, key, name, text, img) in zip(st.columns(2, gap="medium"), ready):
                with col:
                    hit_card(f"ready_{sources.index(src)}", ui.media_card(name, text, img), f"Mở {name}", False,
                             open_source, src, key)
    st.html(ui.note("Video tải lên vẫn có thể cắt và ghép. Phần đối chiếu chỉ hiện khi video có nhãn lượt thi."))
    st.stop()

if not video_path:
    ss["view"] = PICK
    header("Chọn video", ["Video có sẵn"]).button("Đổi video", icon=":material/refresh:", on_click=change_video)
    st.info("Chưa có video nào. Hãy tải video lên hoặc tạo video mẫu bằng `python -m src.synthetic`.")
    st.stop()

# --------------------------------------------------------------------------- #
# Thông tin video đang mở
# --------------------------------------------------------------------------- #
labelled = olympic.get(str(Path(video_path).resolve()))      # SportVideo nếu video có nhãn
if labelled is not None:
    page_title = f"Chung kết {event_name(labelled).lower()}"
    eyebrow, export_eyebrow = ["Điền kinh", edition(labelled)], [edition(labelled), event_name(labelled)]
else:
    page_title = Path(video_path).name
    eyebrow = export_eyebrow = ["Video từ máy tính" if source == SRC_UPLOAD else "Video có sẵn"]

try:
    info = probe_video(video_path)
except (RuntimeError, ValueError) as e:
    header(page_title, eyebrow).button("Đổi video", icon=":material/refresh:", on_click=change_video)
    st.error(f"Không đọc được video: {e}")
    st.stop()

fp = file_fingerprint(video_path)
gt_events = labelled.highlights_s() if labelled is not None else []
if labelled is None:
    kind = "Không có nhãn"
else:      # video huấn luyện thì mô hình đã thấy nhãn, cần nói rõ khi đọc điểm
    kind = "Có nhãn · Tập " + ("kiểm tra" if labelled.competition == TEST_COMPETITION else "huấn luyện")
video_meta.html(f'<div class="meta">{ui.icon("schedule", 17, "#D8E5FF")}<code>{ui.clock(info["duration"])}</code>·'
                f"<span>{kind}</span></div>")

if linked and ss["view"] == PICK:
    ss["view"] = RESULT
analyzed = ss.get("analysis_fp") == fp
if not analyzed and not linked:
    ss["view"] = PICK

# --------------------------------------------------------------------------- #
# Màn hình chọn video
# --------------------------------------------------------------------------- #
if ss["view"] == PICK:
    show_kept(params.budget_s(info["duration"]))
    header(page_title, eyebrow).button("Đổi video", icon=":material/refresh:", on_click=change_video)
    left, right = st.columns([688, 360], gap="medium")
    with left:
        player("source", video_path, "Video gốc")
    with right, st.container(key="card_info"):
        rows = [("Thời lượng", ui.clock(info["duration"])), ("Kích thước", f"{info['width']} × {info['height']} px"),
                ("Tốc độ khung hình", f"{ui.num(round(info['fps'], 2))} fps")]
        rows.append(("Lượt thi có nhãn", f"{len(gt_events)} lượt") if labelled is not None else
                    ("Âm thanh", (info["audio_codec"] or "Không có").upper() if info["has_audio"] else "Không có"))
        st.html(ui.facts("Video gốc", "Thông tin video", rows))
        with st.container(gap="small"):
            start = st.button("Phân tích video", type="primary", icon=":material/play_arrow:", width="stretch")
            st.html(f'<div class="center">Dự kiến giữ lại khoảng {ui.words(params.budget_s(info["duration"]))}.</div>')
    if start:
        try:
            run_analysis(video_path, fp)
        except RuntimeError as e:
            st.error(f"Không đọc được video: {e}")
            st.stop()
        go_to(TAB_PREVIEW)
        st.rerun()
    with st.container(key="card_sources"):
        st.html(ui.heading("Nguồn video"))
        cards = {SRC_OLYMPIC: ("video_library", f"{len(olympic)} video điền kinh có nhãn để kiểm tra các đoạn được chọn."),
                 SRC_UPLOAD: ("cloud_upload", "Chọn video từ máy tính. Mỗi tệp có thể lớn đến 2 GB."),
                 SRC_LOCAL: ("folder_open", "Mở video trong thư mục mẫu trên máy chạy ứng dụng.")}
        for i, (col, src) in enumerate(zip(st.columns(len(sources), gap="small"), sources)):
            with col:
                hit_card(f"source_{i}", ui.source_card(cards[src][0], src, cards[src][1], src == source), src,
                         src == source, open_source, src)
    st.html(ui.note("Bạn có thể đổi tỷ lệ giữ lại và xem kết quả mới mà không cần phân tích lại video."))
    st.stop()

# --------------------------------------------------------------------------- #
# Phân tích, chấm điểm & chọn đoạn (nhanh, chạy lại mỗi khi đổi thanh trượt)
# --------------------------------------------------------------------------- #
head_slot = st.container()
try:
    analysis = run_analysis(video_path, fp)
except RuntimeError as e:
    with head_slot:
        header(page_title, eyebrow).button("Đổi video", icon=":material/refresh:", on_click=change_video)
    st.error(f"Không đọc được video: {e}")
    st.stop()

n, hop, duration = analysis.n_steps, analysis.hop_s, analysis.duration
t = (np.arange(n) + 0.5) * hop
score = method_score(method, analysis, params)
_, segments = select_highlights(analysis, params, score)
segments = sorted(segments, key=lambda s: s.start)
render_key = (fp, tuple((float(s.start), float(s.end)) for s in segments))   # video + các đoạn đang chọn
total = sum(s.duration for s in segments)
budget_s = params.budget_s(min(duration, analysis.video.get("decoded_s", duration)))
seg_names = [f"Đoạn {i + 1:02d}" for i in range(len(segments))]
show_kept(total)

if ss.get("segments_of") != render_key:      # đổi video hoặc đổi cách cắt -> xem lại từ đoạn đầu
    ss.update(segments_of=render_key, segment=0, page=0)
ss["example_peak"] = segments[ss["segment"]].peak_time if segments else None

pairs = match_events([(sg.start, sg.end) for sg in segments], gt_events)      # đoạn -> (lượt thi, IoU)
gt_hit = {j: (i, iou) for i, (j, iou) in pairs.items()}                       # lượt thi -> (đoạn khớp, IoU)
n_miss, n_extra = len(gt_events) - len(gt_hit), len(segments) - len(pairs)

# --------------------------------------------------------------------------- #
# Màn hình tải bản đã ghép
# --------------------------------------------------------------------------- #
rendered = ss.get("rendered")
stale = bool(rendered) and rendered[1] != render_key
if ss["view"] == EXPORT and rendered and not stale and Path(rendered[0]).exists():
    out = rendered[0]
    oi = probe_video(out)
    with head_slot:
        header(f"Đã ghép xong {len(segments)} đoạn", export_eyebrow).button(
            "Xem lại các đoạn", icon=":material/arrow_back:", on_click=go_to, args=(TAB_PREVIEW,))
    left, right = st.columns([688, 360], gap="medium")
    with left:
        player("export", out, "Bản đã ghép")
    with right, st.container(key="card_file"):
        st.html(ui.facts("Bản đã ghép", "Tải bản highlight", [
            ("Đoạn đã ghép", f"{len(segments)} đoạn"), ("Thời lượng", ui.clock(oi["duration"])),
            ("So với video gốc", f"Ngắn hơn {ui.clock(duration - oi['duration'])}"),
            ("Định dạng", "MP4 · H.264" + (" / AAC" if oi["has_audio"] else ""))]))
        with st.container(gap="small"), open(out, "rb") as f:
            st.download_button("Tải video MP4", f, file_name=Path(out).name, mime="video/mp4", type="primary",
                               icon=":material/download:", width="stretch", on_click="ignore")
            st.html(f'<div class="center">{ui.escape(Path(out).name)} · {ui.num(oi["size_bytes"] / 1e6, 1)} MB</div>')
    with st.container(key="card_length"):
        st.html(ui.heading("Thời lượng trước và sau khi cắt", ui.badge(f"Giữ lại {100 * oi['duration'] / duration:.0f}%"))
                + ui.length_bar("Video gốc", duration, duration, ui.MUTED)
                + ui.length_bar("Bản đã ghép", oi["duration"], duration, ui.BLUE)
                + '<p class="sub">Các đoạn được ghép theo thứ tự thời gian, có chuyển cảnh mờ dần ở hai đầu mỗi đoạn.</p>')
    with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
        st.button("Đổi video", icon=":material/refresh:", on_click=change_video)
        if labelled is not None:
            st.button(f"Đối chiếu với {len(gt_events)} lượt thi", type="tertiary", icon=":material/arrow_forward:",
                      icon_position="right", on_click=go_to, args=(TAB_LABELS,))
    st.stop()

# --------------------------------------------------------------------------- #
# Màn hình kết quả
# --------------------------------------------------------------------------- #
with head_slot:
    head = header(page_title, eyebrow)
    head.button("Đổi video", icon=":material/refresh:", on_click=change_video)
    if head.button(f"Ghép {len(segments)} đoạn", type="primary", icon=":material/content_cut:", disabled=not segments):
        with st.status(f"Đang ghép {len(segments)} đoạn bằng FFmpeg…"):
            OUT_DIR.mkdir(exist_ok=True)
            out = OUT_DIR / f"{Path(video_path).stem}_highlight.mp4"
            cut_and_concat(video_path, segments, out)
        ss.update(rendered=(str(out), render_key), view=EXPORT)
        st.rerun()
if stale:
    st.info("Các đoạn được chọn đã thay đổi so với video đã ghép. Bấm **Ghép** để tạo lại video.")
if analysis.warning:
    st.warning(analysis.warning)
if not analysis.audio.get("has_audio", True):
    st.warning("Video không có âm thanh nên hệ thống chỉ dùng hình ảnh để chọn đoạn.")

tab_names = [TAB_PREVIEW] + ([TAB_LABELS, TAB_COMPARE] if labelled is not None else []) + [TAB_SIGNALS]
if ss.get("tab") not in tab_names:
    ss["tab"] = TAB_PREVIEW
tabs = dict(zip(tab_names, st.tabs(tab_names, key="tab", on_change="rerun")))

# ---------------------------------------------------------------- xem trước
if tabs[TAB_PREVIEW].open:
    with tabs[TAB_PREVIEW]:
        if not segments:
            st.info("Không tìm thấy đoạn highlight nào. Hãy thử tăng thời lượng giữ lại ở thanh bên.")
        else:
            cur = ss["segment"]
            left, right = st.columns([688, 360], gap="medium")
            with left:
                player("segment", video_path, seg_names[cur], start_time=int(segments[cur].start),
                       end_time=math.ceil(segments[cur].end))
            with right, st.container(key="card_list"):
                st.html(f'<div class="list-head"><h2>Đoạn đã chọn</h2>{ui.badge(str(len(segments)))}'
                        f'{ui.icon("schedule", 18, ui.SLATE)}<code>{ui.clock(total)}</code></div>')
                first = ss["page"] * PAGE_SIZE
                shown = range(first, min(first + PAGE_SIZE, len(segments)))
                for i in shown:
                    sg = segments[i]
                    hit_card(f"seg_{i}", ui.segment_row(seg_names[i], ui.span(sg.start, sg.end),
                                                        thumbnail(video_path, fp, (sg.start + sg.end) / 2), i == cur),
                             f"Xem {seg_names[i]}", i == cur, pick_segment, i)
                with st.container(horizontal=True, vertical_alignment="center", key="pager"):
                    st.html(f'<span class="sub" style="font-size:15px">{first + 1}–{shown.stop} trong {len(segments)} đoạn</span>')
                    st.button("", key="prev", icon=":material/chevron_left:", help="Trang trước", disabled=first == 0,
                              on_click=turn_page, args=(-1,))
                    st.button("", key="next", icon=":material/chevron_right:", help="Trang sau",
                              disabled=shown.stop >= len(segments), on_click=turn_page, args=(1,))
        with st.container(key="card_timeline"):
            st.html(ui.heading("Dòng thời gian", ui.legend([
                (ui.BLUE, "Độ nổi bật", "line"), (ui.ACTION, "Đoạn giữ lại", "box"), (ui.AMBER, "Đang xem", "dot")])))
            hover = [ui.clock(x) for x in t]
            for i, sg in enumerate(segments):
                for k in range(int(sg.start / hop), min(n, math.ceil(sg.end / hop))):
                    hover[k] = f"{ui.clock(t[k])} · {seg_names[i]}"
            signal_chart(t, score, ui.BLUE, "rgba(47,107,255,0.10)", duration, "timeline", 100, hover,
                         segments[ss["segment"]].start if segments else None)
            st.html(ui.lane([(sg.start, sg.end, ui.AMBER if i == ss["segment"] else ui.ACTION,
                              f"{seg_names[i]} · {ui.span(sg.start, sg.end)}") for i, sg in enumerate(segments)], duration)
                    + ui.axis(duration))
        if labelled is not None:
            with st.container(horizontal=True, vertical_alignment="center", key="summary"):
                st.html(ui.callout("task_alt", f"Khớp {len(gt_hit)} trong {len(gt_events)} lượt thi",
                                   f"Còn {n_miss} lượt bị bỏ sót và {n_extra} đoạn chưa khớp với nhãn."))
                st.button("Xem đối chiếu", type="tertiary", icon=":material/arrow_forward:", icon_position="right",
                          on_click=go_to, args=(TAB_LABELS,))

# ---------------------------------------------------------------- đối chiếu lượt thi
if labelled is not None and tabs[TAB_LABELS].open:
    with tabs[TAB_LABELS]:
        with st.container(key="card_match"):
            truth = [(a, b, ui.TEAL if j in gt_hit else ui.AMBER,
                      f"Lượt {j + 1:02d} · {ui.span(a, b)} · {'Khớp' if j in gt_hit else 'Bỏ sót'}")
                     for j, (a, b) in enumerate(gt_events)]
            chosen = [(sg.start, sg.end, ui.TEAL if i in pairs else ui.RED,
                       f"{seg_names[i]} · {ui.span(sg.start, sg.end)} · {'Khớp' if i in pairs else 'Chọn thừa'}")
                      for i, sg in enumerate(segments)]
            st.html(ui.heading(f"{len(gt_hit)} trong {len(gt_events)} lượt thi được chọn đúng", ui.legend([
                        (ui.TEAL, "Khớp", "box"), (ui.AMBER, "Bỏ sót", "box"), (ui.RED, "Chọn thừa", "box")]))
                    + "".join(f'<div class="gt"><span>{name}</span>{ui.lane(items, duration, 30)}<code>{len(items)}</code></div>'
                              for name, items in (("Nhãn gốc", truth), ("Đoạn đã chọn", chosen)))
                    + f'<div class="row">{ui.badge(f"{n_miss} lượt bị bỏ sót", "amber")}'
                      f'{ui.badge(f"{n_extra} đoạn chọn thừa", "red")}'
                      '<div class="right sub">Mỗi đoạn chỉ được ghép với một lượt thi.</div></div>')
        if gt_events:
            with st.container(key="card_pair"):
                a, b = st.columns([3, 1], vertical_alignment="center")
                a.html(ui.heading("Xem từng lượt thi"))
                j = b.selectbox("Lượt thi", range(len(gt_events)), index=min(gt_hit, default=0), label_visibility="collapsed",
                                format_func=lambda j: f"Lượt {j + 1:02d} · {ui.span(*gt_events[j])}")
                (g0, g1), hit = gt_events[j], gt_hit.get(j)
                v1, v2 = st.columns(2, gap="medium")
                with v1:
                    st.html(f'<div class="cap">Lượt thi có nhãn<code>{ui.span(g0, g1)}</code></div>')
                    player("pair_truth", video_path, start_time=int(g0), end_time=math.ceil(g1))
                with v2:
                    if hit:
                        sg, late = segments[hit[0]], round(segments[hit[0]].start - g0)
                        st.html(f'<div class="cap">{seg_names[hit[0]]}<code>{ui.span(sg.start, sg.end)}</code></div>')
                        player("pair_chosen", video_path, start_time=int(sg.start), end_time=math.ceil(sg.end))
                    else:
                        st.html('<div class="cap">Đoạn đã chọn<code>—</code></div>')
                        st.html('<div class="empty">Không có đoạn nào khớp với lượt thi này.</div>')
                if hit:
                    when = (f"bắt đầu {'muộn' if late > 0 else 'sớm'} hơn {abs(late)} giây so với nhãn." if late else
                            "bắt đầu gần như cùng lúc với nhãn.")
                    st.html(f'<div class="row">{ui.badge("Khớp", "teal")}<span style="font-size:17px">{seg_names[hit[0]]} {when}</span>'
                            f'<div class="right" style="gap:12px"><span class="sub">Độ chồng lấp</span><code style="font-size:17px;'
                            f'font-weight:600;color:{ui.TEAL}">{ui.num(100 * hit[1], 1)}%</code></div></div>')
                else:
                    st.html(f'<div class="row">{ui.badge("Bỏ sót", "amber")}<span style="font-size:17px">Lượt thi này không có đoạn '
                            "nào chồng lấp từ 30% trở lên.</span></div>")
            with st.expander("Bảng tất cả lượt thi và đoạn chọn thừa"):
                st.dataframe(pd.DataFrame([{
                    "Lượt": j + 1, "Nhãn gốc": ui.span(a, b),
                    "Đoạn khớp": f"{seg_names[gt_hit[j][0]]} · {ui.span(segments[gt_hit[j][0]].start, segments[gt_hit[j][0]].end)}"
                    if j in gt_hit else "—",
                    "Độ chồng lấp (%)": round(100 * gt_hit[j][1], 1) if j in gt_hit else None,
                    "Kết quả": "Khớp" if j in gt_hit else "Bỏ sót"} for j, (a, b) in enumerate(gt_events)]),
                    hide_index=True, width="stretch")
                extra = [i for i in range(len(segments)) if i not in pairs]
                if extra:
                    st.dataframe(pd.DataFrame([{
                        "Đoạn chọn thừa": seg_names[i], "Thời gian": ui.span(segments[i].start, segments[i].end),
                        "Điểm đỉnh": round(segments[i].peak_score, 3)} for i in extra]), hide_index=True, width="stretch")

# ---------------------------------------------------------------- so sánh cách chọn
if labelled is not None and tabs[TAB_COMPARE].open:
    with tabs[TAB_COMPARE]:
        rng = np.random.default_rng(0)
        rand = [sports_scores(rng.random(n), labelled, hop, budget_s, cut) for _ in range(N_RANDOM)]
        table = [{"name": "Ngẫu nhiên", "active": False,
                  **{c: float(np.nanmean([r[c] for r in rand])) for c in ("f1", "ev_f1", "ap")}}]
        for mth in methods:
            r = sports_scores(score if mth == method else method_score(mth, analysis, params), labelled, hop, budget_s, cut)
            table.append({"name": mth, "active": mth == method, **{c: r[c] for c in ("f1", "ev_f1", "ap")}})
        table.sort(key=lambda r: -r["ev_f1"])
        with st.container(key="card_compare"):
            st.html(ui.heading("Cách nào tìm đúng lượt thi hơn?", ui.badge(f"Cùng giữ {keep_pct}% thời lượng"))
                    + '<p class="sub">Điểm tính trên video đang mở. Cột càng dài, kết quả càng tốt.</p>')
            st.html(ui.compare_table(table))
            st.html(f'<p class="sub" style="font-size:15px">Điểm ngẫu nhiên là trung bình của {N_RANDOM} lần chọn.'
                    + ("" if labelled.competition == TEST_COMPETITION else
                       f" Video này thuộc tập huấn luyện nên điểm của “{AI}” cao hơn thực tế.") + "</p>")
        with st.container(key="card_meaning"):
            defs = [("flag", "F1 theo lượt thi", "Đánh giá khả năng tìm đủ các lượt thi và hạn chế chọn thừa. Một đoạn được "
                     "tính là khớp khi độ chồng lấp đạt ít nhất 30%."),
                    ("movie", "F1 theo khung hình", "So các thời điểm có điểm cao nhất với nhãn gốc. Chỉ số này bỏ qua vùng "
                     "chưa rõ ở ranh giới mỗi lượt."),
                    ("sort", "AP", "Đánh giá cách xếp hạng các thời điểm nổi bật. Tăng hoặc giảm tỷ lệ giữ lại sẽ không làm "
                     "thay đổi điểm này.")]
            st.html(ui.heading("Các điểm này có nghĩa gì?") + '<div class="defs">' + "".join(
                f"<div><div>{ui.icon(ic)}<strong>{name}</strong></div><p>{text}</p></div>" for ic, name, text in defs) + "</div>")
        with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
            st.html('<span class="sub">Kết quả có thể thay đổi theo môn thi và cách quay.</span>', width="content")
            st.button("Xem từng lượt thi", type="tertiary", icon=":material/arrow_forward:", icon_position="right",
                      on_click=go_to, args=(TAB_LABELS,))

# ---------------------------------------------------------------- hình ảnh và âm thanh
if tabs[TAB_SIGNALS].open:
    with tabs[TAB_SIGNALS]:
        a, v = analysis.audio, analysis.video
        has_audio = a.get("has_audio", True)
        hover = [ui.clock(x) for x in t]

        def signal_head(ic, name, text, color=ui.ACTION):
            st.html(f'<div class="sig">{ui.icon(ic, 22, color)}<strong>{name}</strong><span>{text}</span></div>')

        with st.container(key="card_signals"):
            st.html(ui.heading("Hình ảnh và âm thanh thay đổi thế nào?", f"<code>{ui.span(0, duration)}</code>")
                    + '<p class="sub">Các biểu đồ dùng chung trục thời gian. Điểm càng cao, tín hiệu càng nổi bật so với phần '
                      "còn lại của video.</p>")
            signal_head("movie", "Hình ảnh", "Chuyển động và thay đổi khung hình")
            signal_chart(t, smooth(v["visual_score"][:n], 1.0 / hop), ui.BLUE, "rgba(47,107,255,0.10)", duration, "sig_video",
                         105, hover)
            if has_audio:
                signal_head("graphic_eq", "Âm thanh", "Âm lượng và biến động phổ âm", ui.TEAL)
                signal_chart(t, smooth(a["audio_score"][:n], 1.0 / hop), ui.TEAL, "rgba(3,124,119,0.12)", duration, "sig_audio",
                             105, hover)
            signal_head("split_scene", "Chuyển cảnh", f"{len(v['cut_times'])} mốc cắt cảnh")
            st.html(ui.lane([(float(c), float(c) + duration / 900, ui.SLATE, ui.clock(c)) for c in v["cut_times"]], duration, 32)
                    + ui.axis(duration))

        if has_audio:
            box = st.expander("Phổ âm theo thời gian", icon=":material/equalizer:", key="open_mel", on_change="rerun")
            if box.open:
                with box:
                    mel = get_mel(video_path, fp)
                    if mel is not None:
                        s_db, times, freqs = mel
                        fig = go.Figure(go.Heatmap(z=s_db, x=times, y=np.round(freqs).astype(int), colorscale="Viridis",
                                                   colorbar=dict(title="dB"),
                                                   hovertemplate="%{x:.1f} giây · %{y} Hz · %{z:.0f} dB<extra></extra>"))
                        fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="Thời gian (giây)",
                                          yaxis_title="Tần số (Hz, thang Mel)", yaxis_type="category")
                        fig.update_yaxes(nticks=8)
                        st.plotly_chart(fig, width="stretch", config=NO_BAR)
                        st.caption("Mel-spectrogram 16 kHz, 64 dải Mel. Màu càng sáng, dải tần càng mạnh.")

        box = st.expander("Từng đặc trưng", icon=":material/monitoring:", key="open_features", on_change="rerun")
        if box.open:
            with box:
                rows = [("Âm lượng RMS (dB)", a["loudness_db"], ui.TEAL), ("Spectral Flux", a["flux"], ui.TEAL),
                        ("Năng lượng 1,5–4 kHz", a["hf_energy"], ui.TEAL),
                        ("Chuyển động vật thể (Optical Flow)", v["object_motion"], ui.BLUE),
                        ("Chuyển động camera", v["camera_motion"], ui.BLUE), ("Khoảng cách HSV histogram", v["hist_diff"], ui.BLUE)]
                fig = make_subplots(rows=len(rows), cols=1, shared_xaxes=True, vertical_spacing=0.04,
                                    subplot_titles=[r[0] for r in rows])
                for i, (name, y, c) in enumerate(rows, 1):
                    fig.add_trace(go.Scatter(x=t, y=np.asarray(y)[:n], line=dict(color=c, width=1), name=name,
                                             hovertemplate="%{y:.3f}"), row=i, col=1)
                fig.update_layout(height=760, margin=dict(l=10, r=10, t=30, b=10), hovermode="x unified", showlegend=False)
                fig.update_xaxes(title_text="Thời gian (giây)", row=len(rows), col=1)
                fig.update_annotations(font_size=14, x=0, xanchor="left")
                st.plotly_chart(fig, width="stretch", config=NO_BAR)

        with st.expander("Hệ thống chọn đoạn thế nào?", icon=":material/help:"):
            st.markdown(r"""
| Bước | Kỹ thuật |
|---|---|
| 1. Tách âm thanh | FFmpeg: giải mã → mono → **resample 16 kHz** |
| 2. Đặc trưng âm thanh | **RMS → dB**, **STFT**, **Spectral Flux** trên Mel-spectrogram, tỷ lệ năng lượng **1,5–4 kHz** |
| 3. Lấy mẫu khung hình | FFmpeg `fps=2`, thu nhỏ 320 px |
| 4. Đặc trưng hình ảnh | **Optical Flow Farneback** (tách chuyển động camera), **HSV Histogram Difference** + ECR → mốc cắt cảnh |
| 5. Chấm điểm | **Gradient Boosting** học từ nhãn 16 video Olympic, hoặc heuristic một nhánh $S(t)=G_\sigma * S_{visual}$ / $S_{audio}$ |
| 6. Chọn đoạn | Lấy các đỉnh cao nhất của S(t), mỗi đỉnh một đoạn dài cố định, tới khi đủ thời lượng giữ lại |
| 7. Xuất video | FFmpeg cắt chính xác + fade + **H.264/AAC** + concat |
""")
        st.button("Trở lại các đoạn đã chọn", type="tertiary", icon=":material/arrow_forward:", icon_position="right",
                  on_click=go_to, args=(TAB_PREVIEW,))
