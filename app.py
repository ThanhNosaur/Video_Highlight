"""Web Demo – Tự động tạo video Highlight đa phương thức (CS232 – UIT).

Chọn đoạn đúng như benchmark Olympic Highlights; video có nhãn được chấm điểm ngay trên trang.
Chạy:  streamlit run app.py
"""
from __future__ import annotations

import hashlib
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

from src.audio_analyzer import load_audio, mel_spectrogram_db  # noqa: E402
from src.evaluate import SPORT_VI, TEST_COMPETITION, load_olympic, match_events, sports_scores  # noqa: E402
from src.fusion_cutter import DEFAULT_CUT, cut_and_concat  # noqa: E402
from src.learned_fusion import build_features, load_model, predict_score  # noqa: E402
from src.pipeline import HighlightParams, analyze, file_fingerprint, fused_score, select_highlights  # noqa: E402
from src.utils import fmt_time, probe_video, smooth  # noqa: E402
from src.video_analyzer import extract_keyframe  # noqa: E402

C_AUDIO, C_VIDEO, C_FUSION, C_SEL, C_GT = "#257de0", "#f47230", "#00b894", "rgba(0,184,148,0.22)", "rgba(120,120,120,0.18)"
C_HIT, C_MISS, C_EXTRA = "#00a67e", "#f0a202", "#d64545"     # so với nhãn: trúng / bỏ sót / thừa
UPLOAD_DIR = ROOT / ".cache" / "uploads"
OUT_DIR = ROOT / "outputs"
OLYMPIC_DIR = ROOT / "data" / "olympic_highlights"
DEMO_VIDEO = "javelin_2"  # video test chọn sẵn khi mở web
VIDEO_EXT = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v"}
SRC_OLYMPIC, SRC_UPLOAD, SRC_LOCAL = "Bộ Olympic Highlights", "Tải lên", "Có sẵn trong máy"
AI, VIDEO_ONLY, AUDIO_ONLY = "Mô hình AI (GBM)", "Chỉ hình ảnh", "Chỉ âm thanh"
N_RANDOM = 10            # baseline ngẫu nhiên: trung bình 10 seed, như benchmark

st.set_page_config(page_title="CS232 · Video Highlight AI", page_icon="🎬", layout="wide")


# --------------------------------------------------------------------------- #
# Helpers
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


def olympic_label(v) -> str:
    tag = " · TEST" if v.competition == TEST_COMPETITION else ""
    return f"{SPORT_VI.get(v.sport, v.sport)} · {v.video_id} · {v.competition}{tag}"


def save_upload(up) -> Path:
    """Lưu file tải lên theo hash nội dung, để hai file khác nhau nhưng trùng tên không bị nhầm lẫn."""
    saved = st.session_state.get("upload")
    if saved and saved[0] == up.file_id and saved[1].exists():      # rerun: không hash lại
        return saved[1]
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
    st.session_state["upload"] = (up.file_id, dest)
    return dest


def drop_video_link():
    """Người dùng tự chọn video ở thanh bên -> bỏ ?video=... để lựa chọn mới có hiệu lực."""
    st.query_params.pop("video", None)


@st.cache_resource(show_spinner=False)
def get_model():
    return load_model()


@st.cache_data(show_spinner=False, max_entries=4)
def get_mel(path: str, fingerprint: str):
    y = load_audio(path)
    if y.size == 0:
        return None
    return mel_spectrogram_db(y)


def run_analysis(path: str):
    fp = file_fingerprint(path)
    cached = st.session_state.get("analysis")
    if cached is not None and st.session_state.get("analysis_fp") == fp:
        return cached
    bar = st.progress(0.0, text="Đang phân tích…")
    t0 = time.perf_counter()
    analysis = analyze(path, progress=lambda f, msg: bar.progress(min(1.0, f), text=msg))
    el = time.perf_counter() - t0
    tm = f"audio {analysis.timings.get('audio_s', 0)}s · video {analysis.timings.get('video_s', 0)}s"
    bar.progress(1.0, text=(f"Phân tích xong trong {el:.1f}s ({tm})" if el > 1.0 else
                            f"Dùng lại kết quả phân tích đã lưu (lần đầu mất {tm})"))
    st.session_state.update(analysis=analysis, analysis_fp=fp, rendered=None)
    return analysis


def method_score(method: str, analysis, params: HighlightParams) -> np.ndarray:
    """Điểm S(t) theo 1 cách chấm: mô hình AI hoặc heuristic một nhánh (w_audio = 0 / 1)."""
    if method == AI:
        X = build_features(analysis.audio, analysis.video, analysis.hop_s)
        return predict_score(model_bundle["model"], X, analysis.hop_s, params.sigma_s)
    w_a = 1.0 if method == AUDIO_ONLY and analysis.audio.get("has_audio", True) else 0.0
    return fused_score(analysis, HighlightParams(w_audio=w_a, w_video=1 - w_a, sigma_s=params.sigma_s))


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
st.sidebar.title("🎬 Video Highlight AI")
st.sidebar.caption("CS232 – Tính toán Đa phương tiện · UIT")

olympic = olympic_videos(str(OLYMPIC_DIR))
sources = ([SRC_OLYMPIC] if olympic else []) + [SRC_UPLOAD, SRC_LOCAL]
src_mode = st.sidebar.radio("Nguồn video", sources, on_change=drop_video_link)
video_path: str | None = None
if src_mode == SRC_OLYMPIC:
    keys = sorted(olympic, key=lambda k: (olympic[k].competition != TEST_COMPETITION, olympic[k].sport,
                                          olympic[k].video_id))
    linked = str((ROOT / st.query_params.get("video", "")).resolve())
    if linked in keys:      # mở từ link -> chọn sẵn đúng video; chọn tay sẽ bỏ link nên không bị ghi đè lại
        st.session_state["olympic_video"] = linked
    elif "olympic_video" not in st.session_state:      # lần đầu mở: chọn sẵn video dùng để demo
        st.session_state["olympic_video"] = next((k for k in keys if olympic[k].video_id == DEMO_VIDEO), keys[0])
    video_path = st.sidebar.selectbox("Video", keys, key="olympic_video",      # key cố định: lựa chọn không bị mất
                                      format_func=lambda k: olympic_label(olympic[k]), on_change=drop_video_link)
    st.sidebar.caption(f"TEST = giải {TEST_COMPETITION}, không dùng khi huấn luyện mô hình.")
elif src_mode == SRC_UPLOAD:
    up = st.sidebar.file_uploader("Chọn video (.mp4, .mkv, .mov…)", type=[e[1:] for e in VIDEO_EXT],
                                  on_change=drop_video_link)
    if up is not None:
        video_path = str(save_upload(up))
else:
    vids = list_local_videos()
    if vids:
        choice = st.sidebar.selectbox("Video", vids, format_func=lambda p: f"{p.parent.name}/{p.name}",
                                      on_change=drop_video_link)
        video_path = str(choice)
    else:
        st.sidebar.info("Chưa có video trong sample_data/ hoặc data/. "
                        "Chạy `python -m src.synthetic` để tạo video mẫu.")

# Link mở thẳng 1 video trong thư mục dự án (tiện khi demo): http://localhost:8501/?video=sample_data/synthetic_demo.mp4
auto_analyze = False
qp_video = st.query_params.get("video")
if qp_video:
    cand = (ROOT / qp_video).resolve()
    if cand.is_file() and ROOT in cand.parents and cand.suffix.lower() in VIDEO_EXT:
        video_path, auto_analyze = str(cand), True
        st.sidebar.caption(f"Đang mở từ link: `{qp_video}`")

st.sidebar.divider()
model_bundle = get_model()
methods = ([AI] if model_bundle else []) + [VIDEO_ONLY, AUDIO_ONLY]
method = st.sidebar.radio("Cách chấm điểm S(t)", methods,
                          help="Mô hình AI học từ 16 video Olympic; hai heuristic dùng một nhánh tín hiệu.")
meta = (model_bundle or {}).get("meta", {})
if method == AI and "cv_ap" in meta:
    st.sidebar.caption(f"GBM huấn luyện trên {meta.get('trained_on', 'Olympic Highlights')}. "
                       f"CV AP = {meta['cv_ap']:.3f} · Test AP = {meta.get('test_ap', 0):.3f}")

keep_pct = st.sidebar.slider("Giữ lại (% thời lượng)", 5, 50, 25, 1,
                             help="Bộ Olympic Highlights: lượt thi chiếm khoảng 25% thời lượng video.")
best_cut = meta.get("cut", DEFAULT_CUT)      # cách cắt benchmark chọn bằng CV (lưu trong mô hình)
with st.sidebar.expander("Nâng cao"):
    if best_cut["mode"] == "peaks":
        st.caption("Cắt theo đỉnh: lấy các đỉnh S(t) cao nhất, mỗi đỉnh một đoạn dài cố định.")
        cut_args = dict(
            pre_pad=st.slider("Lấy trước đỉnh (s)", 0.0, 15.0, float(best_cut["pre_s"]), 0.5),
            post_pad=st.slider("Lấy sau đỉnh (s)", 0.0, 15.0, float(best_cut["post_s"]), 0.5),
            min_peak_distance_s=st.slider("Hai đỉnh cách nhau tối thiểu (s)", 1.0, 30.0, float(best_cut["min_dist_s"]), 0.5))
    else:
        st.caption("Cắt theo ngưỡng: lấy các thời điểm điểm cao nhất rồi ghép thành đoạn.")
        cut_args = dict(
            merge_gap_s=st.slider("Nối đoạn cách nhau dưới (s)", 0.0, 10.0, float(best_cut["merge_gap_s"]), 0.5),
            min_len_s=st.slider("Độ dài đoạn tối thiểu (s)", 0.0, 10.0, float(best_cut["min_len_s"]), 0.5))
    sigma = st.slider("Làm mượt σ (s)", 0.0, 5.0, 1.5, 0.5)
params = HighlightParams(sigma_s=sigma, keep_ratio=keep_pct / 100, mode=best_cut["mode"], **cut_args)
cut = params.cut_spec()


def describe_cut(c: dict) -> str:
    if c["mode"] == "peaks":
        return f"mỗi đỉnh lấy {c['pre_s']:g} s trước, {c['post_s']:g} s sau, hai đỉnh cách nhau ≥ {c['min_dist_s']:g} s"
    return f"nối đoạn cách nhau < {c['merge_gap_s']:g} s, bỏ đoạn < {c['min_len_s']:g} s"

# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
st.title("Tự động tạo Video Highlight bằng Âm thanh + Hình ảnh")
st.caption("Nhánh Âm thanh: RMS · Spectral Flux · Tần số cao (STFT)  ⟶  "
           "Nhánh Video: Optical Flow · HSV Histogram Shot Detection  ⟶  S(t)  ⟶  FFmpeg")

if not video_path:
    st.info("⬅️ Chọn hoặc tải lên một video ở thanh bên để bắt đầu.")
    st.stop()

try:
    info = probe_video(video_path)
except (RuntimeError, ValueError) as e:
    st.error(f"Không đọc được video: {e}")
    st.stop()
labelled = olympic.get(str(Path(video_path).resolve()))      # SportVideo nếu video có nhãn
if labelled is not None:
    st.caption(f"**{olympic_label(labelled)}** · nhãn: {len(labelled.highlights_s())} lượt thi")
m = st.columns(5)
m[0].metric("Thời lượng", fmt_time(info["duration"]))
m[1].metric("Độ phân giải", f"{info['width']}×{info['height']}")
m[2].metric("Frame rate", f"{info['fps']:.1f} fps")
m[3].metric("Âm thanh", (info["audio_codec"] or "—").upper() + (f" · {info['audio_sr']/1000:g} kHz" if info["audio_sr"] else ""))
m[4].metric("Dung lượng", f"{info['size_bytes'] / 1e6:.1f} MB")

fp = file_fingerprint(video_path)
if st.session_state.get("analysis_fp") != fp and not auto_analyze:
    with st.expander("Xem video gốc", expanded=False):
        st.video(video_path)
    if not st.button("🚀 Phân tích video", type="primary"):
        st.stop()
try:
    analysis = run_analysis(video_path)
except RuntimeError as e:
    st.error(f"Không đọc được video: {e}")
    st.stop()
if analysis.warning:
    st.warning(analysis.warning)
if not analysis.audio.get("has_audio", True):
    st.warning("Video không có âm thanh → nhánh Âm thanh bị bỏ qua, chỉ dùng hình ảnh.")

# ---- Điểm số & chọn đoạn (nhanh, chạy lại mỗi khi đổi thanh trượt) ----
n, hop = analysis.n_steps, analysis.hop_s
t = (np.arange(n) + 0.5) * hop
score = method_score(method, analysis, params)
_, segments = select_highlights(analysis, params, score)
segments = sorted(segments, key=lambda s: s.start)
render_key = (fp, tuple((float(s.start), float(s.end)) for s in segments))   # video + các đoạn đang chọn
total = sum(s.duration for s in segments)
budget_s = params.budget_s(min(analysis.duration, analysis.video.get("decoded_s", analysis.duration)))

k = st.columns(6 if labelled is not None else 3)
k[0].metric("Số đoạn highlight", len(segments))
k[1].metric("Tổng thời lượng", fmt_time(total))
k[2].metric("Tỷ lệ nén thời gian", f"×{analysis.duration / total:.1f}" if total else "—")
if labelled is not None:
    res = sports_scores(score, labelled, hop, budget_s, cut)
    k[3].metric("F1 theo frame", f"{res['f1']:.3f}", help="Bỏ các frame Uncertainty quanh mỗi lượt thi.")
    k[4].metric("F1 theo lượt thi", f"{res['ev_f1']:.3f}",
                help=f"Đoạn khớp 1–1 với lượt thi khi IoU ≥ 0.3 · P = {res['ev_precision']:.2f}, R = {res['ev_recall']:.2f}")
    k[5].metric("AP", f"{res['ap']:.3f}", help="Average Precision theo frame: chất lượng thứ tự điểm S(t).")

if not segments:
    st.info("Không tìm thấy đoạn highlight nào đạt điều kiện. Thử tăng tỷ lệ giữ lại hoặc giảm độ dài đoạn tối thiểu.")

gt_events = labelled.highlights_s() if labelled is not None else []
pairs = match_events([(sg.start, sg.end) for sg in segments], gt_events) if labelled is not None else {}
gt_hit = {j: (i, iou) for i, (j, iou) in pairs.items()}           # lượt thi -> (đoạn khớp, IoU)

lanes = labelled is not None
fig = make_subplots(rows=2 if lanes else 1, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                    row_heights=[0.72, 0.28] if lanes else None)
for a, b in gt_events:
    fig.add_vrect(x0=a, x1=b, fillcolor=C_GT, line_width=0, layer="below", row=1, col=1)
if not lanes:
    for sg in segments:
        fig.add_vrect(x0=sg.start, x1=sg.end, fillcolor=C_SEL, line_width=0, layer="below")
sig_steps = max(sigma, 0.5) / hop     # vẽ 2 nhánh đã làm mượt cùng σ để dễ so với S(t)
if analysis.audio.get("has_audio", True):
    fig.add_trace(go.Scatter(x=t, y=smooth(analysis.audio["audio_score"][:n], sig_steps), name="S_audio (âm thanh)",
                             line=dict(color=C_AUDIO, width=1), opacity=0.5, visible="legendonly",
                             hovertemplate="%{y:.2f}"), row=1, col=1)
fig.add_trace(go.Scatter(x=t, y=smooth(analysis.video["visual_score"][:n], sig_steps), name="S_visual (hình ảnh)",
                         line=dict(color=C_VIDEO, width=1), opacity=0.5, visible="legendonly", hovertemplate="%{y:.2f}"),
              row=1, col=1)
fig.add_trace(go.Scatter(x=t, y=score, name=f"S(t) · {method}", line=dict(color=C_FUSION, width=2),
                         hovertemplate="%{y:.2f}"), row=1, col=1)
if lanes:      # 2 làn: nhãn (trúng / bỏ sót) và đoạn chọn (đúng / thừa)
    def lane(items, row_name, color, name):
        if items:
            fig.add_trace(go.Bar(y=[row_name] * len(items), base=[a for a, _ in items], x=[b - a for a, b in items],
                                 orientation="h", marker_color=color, name=name, width=0.7,
                                 customdata=[[fmt_time(a), fmt_time(b)] for a, b in items],
                                 hovertemplate="%{customdata[0]}–%{customdata[1]}<extra>" + name + "</extra>"),
                          row=2, col=1)
    seg_iv = [(sg.start, sg.end) for sg in segments]
    lane([g for j, g in enumerate(gt_events) if j in gt_hit], "Nhãn", C_HIT, "Lượt thi được chọn trúng")
    lane([g for j, g in enumerate(gt_events) if j not in gt_hit], "Nhãn", C_MISS, "Lượt thi bị bỏ sót")
    lane([iv for i, iv in enumerate(seg_iv) if i in pairs], "Đoạn chọn", C_HIT, "Đoạn chọn đúng")
    lane([iv for i, iv in enumerate(seg_iv) if i not in pairs], "Đoạn chọn", C_EXTRA, "Đoạn chọn thừa")
    fig.update_layout(barmode="overlay")
    fig.update_yaxes(categoryorder="array", categoryarray=["Đoạn chọn", "Nhãn"], showgrid=False, row=2, col=1)
fig.update_layout(height=470 if lanes else 380, hovermode="x unified" if not lanes else "closest",
                  margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.12, x=0),
                  plot_bgcolor="white")
fig.update_yaxes(title_text="Điểm (0–1)", range=[0, 1.05], showgrid=True, gridcolor="#eee", row=1, col=1)
fig.update_xaxes(showgrid=True, gridcolor="#eee")
fig.update_xaxes(title_text="Thời gian (s)", rangeslider=dict(visible=analysis.duration > 300, thickness=0.06),
                 row=2 if lanes else 1, col=1)
st.plotly_chart(fig, width="stretch")
st.caption(("Kéo thanh dưới biểu đồ để phóng to một khoảng thời gian. " if analysis.duration > 300 else "")
           + ("Nền xám = lượt thi thật. Làn dưới: xanh = trúng, cam = lượt thi bị bỏ sót, đỏ = đoạn chọn thừa "
              "(khớp 1–1, IoU ≥ 0.3). " if lanes else "Nền xanh = đoạn được chọn. ")
           + "Bấm chú giải để hiện S_audio / S_visual.")

tab_names = (["🎯 So với nhãn"] if labelled is not None else []) + ["🎬 Highlight", "🔬 Đặc trưng chi tiết"] \
    + (["⚖️ So sánh phương pháp"] if labelled is not None else []) + ["ℹ️ Cách hoạt động"]
tabs = dict(zip(tab_names, st.tabs(tab_names)))

# ---------------------------------------------------------------- so với nhãn
if labelled is not None:
    with tabs["🎯 So với nhãn"]:
        n_extra = len(segments) - len(pairs)
        c = st.columns(3)
        c[0].metric("Lượt thi được chọn trúng", f"{len(gt_hit)}/{len(gt_events)}")
        c[1].metric("Lượt thi bị bỏ sót", len(gt_events) - len(gt_hit))
        c[2].metric("Đoạn chọn thừa", n_extra, help="Đoạn không khớp lượt thi nào (IoU < 0.3).")
        gt_rows = []
        for j, (a, b) in enumerate(gt_events):
            i, iou = gt_hit.get(j, (None, 0.0))
            sg = segments[i] if i is not None else None
            gt_rows.append({"Lượt": j + 1, "Bắt đầu": fmt_time(a), "Kết thúc": fmt_time(b),
                            "Đoạn chọn khớp": f"{fmt_time(sg.start)}–{fmt_time(sg.end)}" if sg else "—",
                            "IoU": round(iou, 2) if sg else None, "Kết quả": "✅ Trúng" if sg else "❌ Bỏ sót"})
        st.dataframe(pd.DataFrame(gt_rows), hide_index=True, width="stretch", height=280)
        extra = [sg for i, sg in enumerate(segments) if i not in pairs]
        if extra:
            with st.expander(f"Các đoạn chọn thừa ({len(extra)})"):
                st.dataframe(pd.DataFrame([{"Bắt đầu": fmt_time(sg.start), "Kết thúc": fmt_time(sg.end),
                                            "Thời lượng (s)": round(sg.duration, 1),
                                            "Điểm đỉnh": round(sg.peak_score, 3)} for sg in extra]),
                             hide_index=True, width="stretch")
        st.markdown("**Xem lại một lượt thi** – so nhãn với đoạn mô hình chọn:")
        j = st.selectbox("Lượt thi", range(len(gt_events)), format_func=lambda j: (
            f"Lượt {j + 1} · {fmt_time(gt_events[j][0])}–{fmt_time(gt_events[j][1])} · "
            + ("trúng" if j in gt_hit else "bỏ sót")))
        v1, v2 = st.columns(2)
        v1.caption(f"Nhãn: {fmt_time(gt_events[j][0])}–{fmt_time(gt_events[j][1])}")
        v1.video(video_path, start_time=int(gt_events[j][0]))
        if j in gt_hit:
            sg = segments[gt_hit[j][0]]
            v2.caption(f"Đoạn chọn: {fmt_time(sg.start)}–{fmt_time(sg.end)} · IoU {gt_hit[j][1]:.2f}")
            v2.video(video_path, start_time=int(sg.start))
        else:
            v2.info("Mô hình không chọn đoạn nào khớp lượt thi này.")

# ---------------------------------------------------------------- highlight
with tabs["🎬 Highlight"]:
    df = pd.DataFrame([{
        "Hạng": s.rank, "Bắt đầu": fmt_time(s.start), "Kết thúc": fmt_time(s.end),
        "Thời lượng (s)": round(s.duration, 1), "Đỉnh lúc": fmt_time(s.peak_time),
        "Điểm đỉnh": round(s.peak_score, 3), "Điểm TB": round(s.mean_score, 3),
    } for s in segments])
    st.dataframe(df, hide_index=True, width="stretch")

    st.subheader("Keyframe đại diện (frame giữa mỗi đoạn)")
    kf_dir = ROOT / ".cache" / "keyframes" / fp
    kf_dir.mkdir(parents=True, exist_ok=True)
    cols = st.columns(4)
    for i, sg in enumerate(segments[:16]):
        mid = (sg.start + sg.end) / 2
        img = kf_dir / f"{mid:.1f}.jpg"
        if not img.exists():
            try:
                extract_keyframe(video_path, mid, img)
            except Exception:  # noqa: BLE001
                continue
        cols[i % 4].image(str(img), caption=f"#{sg.rank} · {fmt_time(sg.start)}–{fmt_time(sg.end)}")

    st.subheader("Xuất video highlight")
    if st.button("✂️ Cắt & ghép bằng FFmpeg", type="primary", disabled=not segments):
        OUT_DIR.mkdir(exist_ok=True)
        out = OUT_DIR / f"{Path(video_path).stem}_highlight.mp4"
        with st.spinner(f"Đang encode {len(segments)} đoạn (H.264 + AAC, fade 0.4 s)…"):
            t0 = time.perf_counter()
            cut_and_concat(video_path, segments, out)
            st.session_state["rendered"] = (str(out), time.perf_counter() - t0, render_key)
    rendered = st.session_state.get("rendered")
    if rendered and rendered[2] != render_key:
        st.info("Các đoạn được chọn đã thay đổi so với video đã xuất. Bấm **Cắt & ghép** để xuất lại.")
    elif rendered and Path(rendered[0]).exists():
        out, el, _ = rendered
        oi = probe_video(out)
        st.success(f"Xong trong {el:.1f}s · {fmt_time(oi['duration'])} · {oi['size_bytes']/1e6:.1f} MB "
                   f"(gốc {info['size_bytes']/1e6:.1f} MB)")
        st.video(out)
        with open(out, "rb") as f:
            st.download_button("⬇️ Tải highlight .mp4", f, file_name=Path(out).name, mime="video/mp4")

# ---------------------------------------------------------------- đặc trưng
with tabs["🔬 Đặc trưng chi tiết"]:
    a, v = analysis.audio, analysis.video
    rows = [("Âm lượng RMS (dB)", a["loudness_db"], C_AUDIO), ("Spectral Flux", a["flux"], C_AUDIO),
            ("Năng lượng 1.5–4 kHz", a["hf_energy"], C_AUDIO), ("Chuyển động vật thể (Optical Flow)", v["object_motion"], C_VIDEO),
            ("Chuyển động camera", v["camera_motion"], C_VIDEO), ("Khoảng cách HSV histogram", v["hist_diff"], C_VIDEO)]
    fig2 = make_subplots(rows=len(rows), cols=1, shared_xaxes=True, vertical_spacing=0.02,
                         subplot_titles=[r[0] for r in rows])
    for i, (name, y, c) in enumerate(rows, 1):
        fig2.add_trace(go.Scatter(x=t, y=np.asarray(y)[:n], line=dict(color=c, width=1), name=name,
                                  showlegend=False, hovertemplate="%{y:.3f}"), row=i, col=1)
    for ct in v["cut_times"]:
        fig2.add_vline(x=float(ct), line=dict(color="#999", width=0.6, dash="dot"), row=6, col=1)
    fig2.update_layout(height=760, margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="white", hovermode="x unified")
    fig2.update_annotations(font_size=11, x=0, xanchor="left")
    st.plotly_chart(fig2, width="stretch")
    st.caption(f"Đường chấm ở hàng cuối = mốc cắt cảnh (Shot Boundary) phát hiện được: {len(v['cut_times'])} lần.")

    if a.get("has_audio", True):
        mel = get_mel(video_path, fp)
        if mel is not None:
            s_db, times, freqs = mel
            fig3 = go.Figure(go.Heatmap(z=s_db, x=times, y=np.round(freqs).astype(int), colorscale="Viridis",
                                        colorbar=dict(title="dB"),
                                        hovertemplate="t=%{x:.1f}s · %{y} Hz · %{z:.0f} dB<extra></extra>"))
            fig3.update_layout(title="Mel-Spectrogram (16 kHz, 64 dải Mel)", height=320,
                               margin=dict(l=10, r=10, t=40, b=10), xaxis_title="Thời gian (s)",
                               yaxis_title="Tần số (Hz, thang Mel)", yaxis_type="category")
            fig3.update_yaxes(nticks=8)
            st.plotly_chart(fig3, width="stretch")

# ---------------------------------------------------------------- so sánh phương pháp
if labelled is not None:
    with tabs["⚖️ So sánh phương pháp"]:
        rng = np.random.default_rng(0)
        rand = [sports_scores(rng.random(n), labelled, hop, budget_s, cut) for _ in range(N_RANDOM)]
        table = [{"Phương pháp": f"Ngẫu nhiên (TB {N_RANDOM} lần)",
                  **{c: float(np.nanmean([r[c] for r in rand])) for c in ("f1", "ev_f1", "ap")}}]
        for mth in methods:
            r = sports_scores(method_score(mth, analysis, params), labelled, hop, budget_s, cut)
            table.append({"Phương pháp": mth + (" ← đang dùng" if mth == method else ""),
                          "f1": r["f1"], "ev_f1": r["ev_f1"], "ap": r["ap"]})
        st.dataframe(pd.DataFrame(table).rename(columns={"f1": "F1 theo frame", "ev_f1": "F1 theo lượt thi",
                                                         "ap": "AP"}).round(3),
                     hide_index=True, width="stretch")
        st.caption(f"Cùng ngân sách {keep_pct}% thời lượng ({fmt_time(budget_s)}). Metric giống benchmark: F1 theo frame "
                   "bỏ dải Uncertainty; F1 theo lượt thi ghép 1–1 với IoU ≥ 0.3 "
                   f"({describe_cut(cut)}); "
                   "AP không phụ thuộc ngân sách.")

# ---------------------------------------------------------------- cách hoạt động
with tabs["ℹ️ Cách hoạt động"]:
    st.markdown(r"""
**Bài toán:** video chung kết điền kinh dài 20–45 phút → video ngắn chỉ gồm các lượt thi
(*Video Summarization*). Mô hình được đánh giá trên bộ **Olympic Highlights**: 16 video huấn luyện,
4 video giải London 2017 làm test.

| Bước | Kỹ thuật |
|---|---|
| 1. Tách audio | FFmpeg: giải mã → mono → **resample 16 kHz** |
| 2. Đặc trưng âm thanh | **RMS → dB**, **STFT**, **Spectral Flux** trên Mel-spectrogram, tỷ lệ năng lượng **1.5–4 kHz** |
| 3. Lấy mẫu khung hình | FFmpeg `fps=2`, thu nhỏ 320 px |
| 4. Đặc trưng hình ảnh | **Optical Flow Farneback** (tách chuyển động camera), **HSV Histogram Difference** + ECR → Shot Boundary, mật độ cắt cảnh |
| 5. Chấm điểm | **Mô hình AI (Gradient Boosting)** học từ nhãn 16 video Olympic, hoặc heuristic một nhánh $S(t)=G_\sigma * S_{visual}$ / $S_{audio}$ |
| 6. Chọn đoạn | Lấy các đỉnh cao nhất của S(t), mỗi đỉnh một đoạn dài cố định, cho đủ **% thời lượng** (cách cắt và độ dài đoạn chọn bằng CV, giống benchmark) |
| 7. Keyframe | Frame giữa mỗi đoạn |
| 8. Xuất video | FFmpeg cắt chính xác + fade + **H.264/AAC** + concat |

**Metric** (video có nhãn): F1 theo frame (bỏ dải Uncertainty), F1 theo lượt thi (IoU ≥ 0.3), AP theo frame.
""")
