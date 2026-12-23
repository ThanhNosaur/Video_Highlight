"""Giao diện Web Demo: màu, CSS và các khối HTML nhỏ (theo thiết kế Figma của nhóm).

Chỉ dựng chuỗi HTML, không gọi Streamlit. Font Source Sans / Source Code Pro / Material Symbols có sẵn trong Streamlit.
"""
from __future__ import annotations

from html import escape

BLUE, ACTION, INK, SLATE = "#2F6BFF", "#2057DB", "#102348", "#526380"
LINE, MUTED = "#DCE4F0", "#AABCDC"
TEAL, AMBER, RED = "#037C77", "#B44C0B", "#BB3545"      # so với nhãn: khớp / bỏ sót (hoặc đang xem) / chọn thừa


# --------------------------------------------------------------------------- #
# Định dạng số và thời gian
# --------------------------------------------------------------------------- #
def clock(seconds: float) -> str:
    """1447.8 -> '24:08' (làm tròn tới giây)."""
    m, s = divmod(int(max(0.0, seconds) + 0.5), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def words(seconds: float) -> str:
    """362 -> '6 phút 02 giây'."""
    m, s = divmod(int(max(0.0, seconds) + 0.5), 60)
    return f"{m} phút {s:02d} giây" if m else f"{s} giây"


def num(x: float, digits: int | None = None) -> str:
    """Số thập phân kiểu Việt Nam: 0.824 -> '0,824'. Không có `digits` thì bỏ số 0 thừa."""
    return (f"{x:g}" if digits is None else f"{x:.{digits}f}").replace(".", ",")


def span(a: float, b: float) -> str:
    return f"{clock(a)} – {clock(b)}"


# --------------------------------------------------------------------------- #
# Khối HTML
# --------------------------------------------------------------------------- #
def icon(name: str, size: int = 22, color: str = ACTION) -> str:
    return f'<span class="ms" aria-hidden="true" style="font-size:{size}px;color:{color}">{name}</span>'


def title(text: str, eyebrow: list[str]) -> str:
    sep = "<i>/</i>"
    return (f'<div class="eyebrow">{sep.join(escape(e) for e in eyebrow)}</div>'
            f'<h1 class="page-title" title="{escape(text)}">{escape(text)}</h1>')


def heading(text: str, right: str = "") -> str:
    return f'<div class="row"><h2 class="h2">{escape(text)}</h2><div class="right">{right}</div></div>'


def legend(items: list[tuple[str, str, str]]) -> str:
    """items: (màu, nhãn, kiểu 'line' | 'box' | 'dot')."""
    return "".join(f'<span class="lg"><b class="{kind}" style="background:{color}"></b>{escape(text)}</span>'
                   for color, text, kind in items)


def badge(text: str, kind: str = "blue") -> str:
    return f'<span class="badge {kind}">{escape(text)}</span>'


def facts(eyebrow: str, head: str, rows: list[tuple[str, str]]) -> str:
    body = "".join(f"<div><dt>{escape(k)}</dt><dd>{escape(v)}</dd></div>" for k, v in rows)
    return f'<div class="eyebrow">{escape(eyebrow)}</div><h2 class="h2 big">{escape(head)}</h2><dl class="facts">{body}</dl>'


def lane(items: list[tuple[float, float, str, str]], duration: float, height: int = 16) -> str:
    """Dải thời gian. items: (bắt đầu, kết thúc, màu, chú thích khi rê chuột)."""
    k = 100 / max(duration, 1e-6)
    bars = "".join(f'<i style="left:{a * k:.3f}%;width:{(b - a) * k:.3f}%;background:{c}" title="{escape(tip)}"></i>'
                   for a, b, c, tip in items)
    return f'<div class="lane" style="height:{height}px">{bars}</div>'


def ticks(duration: float) -> list[float]:
    """Các mốc trên trục thời gian: tối đa 7 mốc, mốc cuối là thời lượng video."""
    step = next((s for s in (1, 2, 5, 10, 15, 30, 60, 120, 240, 300, 600, 900, 1800) if duration / s <= 6.5), 3600)
    marks = [i * step for i in range(int(duration / step) + 1)]
    while len(marks) > 1 and duration - marks[-1] < 0.6 * step:
        marks.pop()
    return [*marks, duration]


def axis(duration: float) -> str:
    marks = ticks(duration)
    out = []
    for i, t in enumerate(marks):
        shift = 0 if i == 0 else -100 if i == len(marks) - 1 else -50
        out.append(f'<span style="left:{100 * t / max(duration, 1e-6):.3f}%;transform:translateX({shift}%)">{clock(t)}</span>')
    return f'<div class="axis">{"".join(out)}</div>'


def segment_row(name: str, when: str, thumb: str | None, active: bool) -> str:
    img = f'<img src="{thumb}" alt="">' if thumb else f'<div class="noimg">{icon("movie", 24)}</div>'
    mark = icon("equalizer", 22, ACTION) if active else icon("play_arrow", 22, SLATE)
    return f'<div class="seg">{img}<div class="grow"><strong>{escape(name)}</strong><code>{when}</code></div>{mark}</div>'


def source_card(ic: str, name: str, text: str, active: bool) -> str:
    mark = icon("check_circle", 23, BLUE) if active else icon("chevron_right", 21, SLATE)
    return (f'<div class="src"><div><span class="tile">{icon(ic, 21)}</span><strong>{escape(name)}</strong>{mark}</div>'
            f'<p>{escape(text)}</p></div>')


def media_card(name: str, text: str, thumb: str | None) -> str:
    img = f'<img src="{thumb}" alt="">' if thumb else f'<div class="noimg">{icon("movie", 34)}</div>'
    return (f'<div class="seg media">{img}<div class="grow"><strong>{escape(name)}</strong><p>{escape(text)}</p></div>'
            f'{icon("chevron_right", 22, SLATE)}</div>')


def callout(ic: str, head: str, text: str) -> str:
    return f'<div class="callout"><span class="tile">{icon(ic, 25)}</span><div><strong>{escape(head)}</strong><p>{escape(text)}</p></div></div>'


def note(text: str) -> str:
    return f'<div class="note">{icon("info", 22, SLATE)}<span>{escape(text)}</span></div>'


def compare_table(rows: list[dict]) -> str:
    """rows: {name, ev_f1, f1, ap, active}; điểm trong khoảng 0–1."""
    body = "".join(
        f'<tr class="{"on" if r["active"] else ""}"><th scope="row">{escape(r["name"])}</th>'
        f'<td><div class="bar"><span><i style="width:{100 * r["ev_f1"]:.1f}%"></i></span><b>{num(r["ev_f1"], 3)}</b></div></td>'
        f'<td>{num(r["f1"], 3)}</td><td>{num(r["ap"], 3)}</td></tr>' for r in rows)
    return ('<table class="cmp"><thead><tr><th>Cách chọn</th><th>F1 theo lượt thi</th><th>F1 theo khung hình</th>'
            f"<th>AP</th></tr></thead><tbody>{body}</tbody></table>")


def length_bar(name: str, seconds: float, longest: float, color: str) -> str:
    pct = 100 * seconds / max(longest, 1e-6)
    return (f'<div class="len"><span>{escape(name)}</span><div><i style="width:{pct:.1f}%;background:{color}"></i></div>'
            f"<code>{clock(seconds)}</code></div>")


BRAND = f'<div class="brand"><span>{icon("movie_edit", 26, "#fff")}</span>Video Highlight</div>'
FOOTER = '<div class="foot"><div><b>UIT</b><i></i><code>CS232</code></div>Tính toán đa phương tiện</div>'

CSS = """<style>
:root{--blue:#2F6BFF;--action:#2057DB;--ink:#102348;--slate:#526380;--line:#DCE4F0;--bg:#F6F8FC;--ice:#EDF3FF;
 --dim:#ADC9FF;--muted:#AABCDC;--pale:#D8E5FF;--rim:#365078;--deep:#19345F;--mono:"Source Code Pro",monospace}
.ms{font-family:"Material Symbols Rounded";font-weight:400;line-height:1;letter-spacing:normal;text-transform:none;
 white-space:nowrap;display:inline-block;font-feature-settings:"liga";flex:none;user-select:none}
/* ---- khung trang ---- */
[data-testid="stHeader"]{background:transparent;pointer-events:none;height:30px}
[data-testid="stHeader"] button{pointer-events:auto}
[data-testid="stMainBlockContainer"]{max-width:1152px;padding:30px 40px 40px}
[data-testid="stHtml"] h1,[data-testid="stHtml"] h2,[data-testid="stHtml"] p,[data-testid="stHtml"] dl{margin:0;padding:0}
[data-testid="stHtml"] code{font-family:var(--mono);background:none;color:inherit;padding:0;font-size:14px;font-weight:500}
.eyebrow{font-size:13px;line-height:18px;font-weight:700;letter-spacing:1.15px;color:var(--action);text-transform:uppercase}
.eyebrow i{font-style:normal;margin:0 16px}
h1.page-title{font-size:36px;line-height:45px;font-weight:700;letter-spacing:-.85px;color:var(--ink);
 margin-top:3px!important;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.st-key-head{flex-wrap:nowrap!important;gap:12px}
.st-key-head>div:first-child{min-width:0;flex:1 1 auto}
h2.h2{font-size:22px;line-height:30px;font-weight:700;letter-spacing:-.3px;color:var(--ink)}
h2.h2.big{font-size:26px;line-height:34px;letter-spacing:-.5px;margin-top:8px!important}
.row{display:flex;align-items:center;gap:12px;min-height:32px}
.row .right{margin-left:auto;display:flex;align-items:center;gap:20px;color:var(--slate)}
.sub{font-size:16px;line-height:24px;color:var(--slate)}
.lg{display:inline-flex;align-items:center;gap:7px;font-size:15px;font-weight:500;color:var(--slate)}
.lg b{width:12px;height:12px;border-radius:3px}.lg b.line{width:20px;height:3px}.lg b.dot{width:9px;height:9px;border-radius:50%}
.badge{display:inline-flex;align-items:center;height:26px;padding:0 9px;border-radius:6px;font-size:14px;font-weight:600;white-space:nowrap}
.badge.blue{background:var(--ice);color:var(--action)}.badge.teal{background:#E1F6F2;color:#037C77}
.badge.amber{background:#FFF0DB;color:#B44C0B}.badge.red{background:#FFECEF;color:#BB3545}
.tile{display:inline-flex;align-items:center;justify-content:center;width:34px;height:34px;border-radius:8px;background:var(--ice);flex:none}
/* ---- thẻ trắng: container có key bắt đầu bằng card_ ---- */
[class*="st-key-card_"]{background:#fff;border:1px solid var(--line);border-radius:14px;padding:24px;gap:14px}
.st-key-card_list{padding:12px 12px 8px;gap:0}
.st-key-card_info,.st-key-card_file{min-height:387px;justify-content:space-between}
.facts{border-top:1px solid var(--line);margin-top:18px!important;padding-top:16px!important;display:grid;gap:10px}
.facts div{display:flex;justify-content:space-between;align-items:center;gap:12px;min-height:26px}
.facts dt{font-size:16px;font-weight:400;color:var(--slate)}.facts dd{font-size:17px;font-weight:600;color:var(--ink);margin:0;text-align:right}
.center{text-align:center;font-size:15px;line-height:21px;color:var(--slate);overflow-wrap:anywhere}
/* ---- nút ---- */
[data-testid="stMain"] .stButton button,[data-testid="stMain"] .stDownloadButton button,[role="dialog"] .stButton button{
 min-height:46px;padding:0 14px;border-radius:9px;font-weight:600}
.stButton button p,.stDownloadButton button p{font-size:17px;font-weight:600}
button[kind="primary"]{background:var(--action)!important;border-color:var(--action)!important}
button[kind="primary"]:hover{background:#1A48B8!important}
button[kind="primary"]:disabled{opacity:.45}
button[kind="tertiary"]{color:var(--action)!important}button[kind="tertiary"] p{font-size:16px!important}
/* thẻ bấm được: nút trong suốt phủ kín thẻ */
[class*="st-key-hit_"]{position:relative;gap:0}
[class*="st-key-hit_"] .stButton,[class*="st-key-hit_"] [data-testid="stElementContainer"]:has(.stButton){position:absolute;inset:0;width:100%!important;height:100%}
[class*="st-key-hit_"] .stButton button{width:100%;height:100%;min-height:0!important;background:transparent!important;border:0!important;box-shadow:none;color:transparent!important}
[class*="st-key-hit_"] .stButton button p{opacity:0}
[class*="st-key-hit_"] .stButton button:focus-visible{outline:3px solid var(--blue);outline-offset:-1px}
[class*="st-key-hit_"]:hover .seg,[class*="st-key-hit_"]:hover .src{background:var(--bg)}
.seg{display:flex;align-items:center;gap:14px;height:70px;padding:0 14px 0 10px;border-radius:8px;border:1px solid transparent}
.seg img,.seg .noimg{width:88px;height:50px;border-radius:6px;object-fit:cover;flex:none;background:var(--ice)}
.noimg{display:flex;align-items:center;justify-content:center}
.seg .grow{flex:1;min-width:0;display:grid;gap:3px}.seg strong{font-size:17px;line-height:23px;color:var(--ink);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.seg code{line-height:20px;color:var(--slate)!important}.seg p{font-size:15px;color:var(--slate)}
[class*="st-key-hit_on_"] .seg,[class*="st-key-hit_on_"]:hover .seg{background:var(--ice);border-color:var(--dim)}
[class*="st-key-hit_on_"] .seg strong{color:var(--action)}
.seg.media{height:116px;border-color:var(--line);border-radius:10px;padding:0 15px}.seg.media img,.seg.media .noimg{width:122px;height:74px}
.src{border:1px solid var(--line);border-radius:10px;padding:18px;min-height:150px}
.src>div{display:flex;align-items:center;gap:10px}.src strong{flex:1;font-size:18px;color:var(--ink)}
.src p{font-size:16px;line-height:23px;color:var(--slate);margin-top:10px!important}
[class*="st-key-hit_on_"] .src,[class*="st-key-hit_on_"]:hover .src{background:var(--ice);border:1.5px solid var(--blue)}
.st-key-pager{padding:7px 8px}.st-key-pager button{min-height:30px!important;height:30px;width:32px;padding:0!important;border-radius:6px!important}
.list-head{display:flex;align-items:center;gap:8px;height:38px;padding:0 8px;margin-bottom:4px;color:var(--slate)}
.list-head h2{font-size:20px;font-weight:700;letter-spacing:-.25px;color:var(--ink)}.list-head code{font-weight:600!important}
.list-head .badge{margin-right:auto}
/* ---- trình phát ---- */
[class*="st-key-player_"]{position:relative}
[class*="st-key-player_"] video{border-radius:14px;background:#07142A;aspect-ratio:16/9;width:100%;display:block}
[class*="st-key-player_"] [data-testid="stElementContainer"]:has(.tag){position:absolute;top:18px;left:18px;z-index:2;width:auto!important;pointer-events:none}
.tag{background:#07142AC2;color:#fff;border-radius:6px;padding:6px 11px;font-size:15px;line-height:20px;font-weight:600}
[class*="st-key-player_pair"] video{border-radius:10px}
.cap{display:flex;justify-content:space-between;align-items:center;font-size:17px;font-weight:700;color:var(--ink)}
.cap code{font-weight:600!important;color:var(--slate)!important}
.empty{aspect-ratio:16/9;border-radius:10px;background:var(--bg);border:1px dashed var(--dim);display:flex;align-items:center;justify-content:center;color:var(--slate);font-size:16px;text-align:center;padding:24px}
/* ---- tab ---- */
[data-testid="stTabs"] [role="tablist"]{gap:28px;border-bottom:1px solid var(--line)}
[data-testid="stTabs"] [role="tab"]{height:46px;padding:0 2px}
[data-testid="stTabs"] [role="tab"] p{font-size:17px;font-weight:600;color:var(--slate)}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] p{font-weight:700;color:var(--action)}
[data-testid="stTabs"] [role="tabpanel"]{padding-top:24px}
/* ---- thời gian ---- */
.lane{position:relative;background:var(--bg);border-radius:4px;overflow:hidden}
.lane i{position:absolute;top:0;bottom:0;border-radius:2px;min-width:1px}.lane i:hover{filter:brightness(1.25)}
.axis{position:relative;height:22px;font:500 13px/22px var(--mono);color:var(--slate)}.axis span{position:absolute;white-space:nowrap}
.row+.gt{margin-top:12px}.gt+.row{margin-top:10px}.row+.defs{margin-top:12px}.row+.len{margin-top:8px}
.gt{display:grid;grid-template-columns:130px 1fr 30px;gap:14px;align-items:center;height:40px}
.gt span{font-size:16px;font-weight:600;color:var(--slate)}.gt code{text-align:right;font-size:16px!important;font-weight:600!important;color:var(--ink)!important}
.lane+.axis{margin-top:4px}
.sig{margin-top:6px;display:flex;align-items:center;gap:9px}.sig strong{font-size:18px;color:var(--ink)}.sig span:last-child{margin-left:auto;font-size:15px;color:var(--slate)}
/* ---- khung kết quả, bảng ---- */
.st-key-summary{background:var(--ice);border-radius:12px;padding:14px 22px;flex-wrap:nowrap!important}
.callout{display:flex;align-items:center;gap:14px}.callout .tile{width:40px;height:40px;border-radius:10px;background:#fff}
.callout strong{font-size:19px;line-height:25px;color:var(--ink)}.callout p{font-size:16px;line-height:22px;color:var(--slate)}
.note{display:flex;align-items:center;gap:10px;font-size:17px;line-height:24px;color:var(--slate);padding:10px 0}
table.cmp{width:100%;border-collapse:separate;border-spacing:0;margin:0}
table.cmp th,table.cmp td{border:0;padding:0 14px;text-align:left;vertical-align:middle}
table.cmp thead th{height:38px;background:var(--bg);font-size:15px;font-weight:600;color:var(--slate)}
table.cmp tbody th,table.cmp td{height:60px;color:var(--ink)}table.cmp tbody th{font-size:17px;font-weight:600;width:28%}
table.cmp td{font:500 16px var(--mono)}table.cmp tr>:first-child{border-radius:6px 0 0 6px}table.cmp tr>:last-child{border-radius:0 6px 6px 0}
table.cmp td:nth-child(2){width:42%}.bar{display:flex;align-items:center;gap:16px;padding-right:24px}
.bar span{flex:1;height:12px;border-radius:4px;background:var(--bg);overflow:hidden}.bar i{display:block;height:100%;border-radius:4px;background:var(--muted)}
.bar b{font-weight:600}tr.on th,tr.on td{background:var(--ice)}tr.on th,tr.on b{color:var(--action)!important}tr.on th{font-weight:700!important}
tr.on .bar span{background:#fff}tr.on .bar i{background:var(--blue)}
.defs{display:grid;grid-template-columns:repeat(3,1fr);gap:26px}.defs div>div{display:flex;align-items:center;gap:8px}
.defs strong{font-size:18px;color:var(--ink)}.defs p{font-size:16px;line-height:22px;color:var(--slate);margin-top:8px!important}
.len{display:grid;grid-template-columns:126px 1fr 70px;gap:20px;align-items:center;height:44px;font-size:17px;font-weight:600;color:var(--slate)}
.len div{height:14px;border-radius:4px;background:var(--bg);overflow:hidden}.len i{display:block;height:100%;border-radius:4px}
.len code{text-align:right;font-size:15px!important;font-weight:600!important;color:var(--ink)!important}
[data-testid="stExpander"] details{background:#fff;border-color:var(--line);border-radius:12px}
[data-testid="stExpander"] summary{padding:16px 22px}[data-testid="stExpander"] summary p{font-size:18px;font-weight:700;color:var(--ink)}
/* ---- kéo thả tệp ---- */
.st-key-drop{position:relative;border:2px dashed var(--dim);border-radius:12px;background:var(--ice);min-height:354px;padding:66px 24px 0}
.drop{text-align:center;color:var(--slate);font-size:17px;line-height:24px}
.drop .tile{width:68px;height:68px;border-radius:14px;background:#fff}
.drop h2{font-size:28px;line-height:38px;font-weight:700;letter-spacing:-.5px;color:var(--ink);margin:14px 0!important}
.st-key-drop [data-testid="stElementContainer"]:has([data-testid="stFileUploader"]){position:absolute;inset:0;width:100%!important}
.st-key-drop [data-testid="stFileUploader"]{height:100%;width:100%}.st-key-drop [data-testid="stFileUploader"] label{display:none}
.st-key-drop [data-testid="stFileUploaderDropzone"]{height:350px;background:transparent;border:0;justify-content:center;align-items:flex-end;padding:0 0 64px}
.st-key-drop [data-testid="stFileUploaderDropzoneInstructions"]{display:none}
.st-key-drop [data-testid="stFileUploaderDropzone"] button{width:150px;height:46px;border-radius:9px;background:var(--action);border:0;font-size:0}
.st-key-drop [data-testid="stFileUploaderDropzone"] button *{display:none}
.st-key-drop [data-testid="stFileUploaderDropzone"] button::after{content:"Chọn tệp";font-size:17px;font-weight:600;color:#fff}
/* ---- thanh trượt có giá trị ở góc phải: container có key bắt đầu bằng val_ ---- */
[class*="st-key-val_"]{position:relative;gap:0}
[class*="st-key-val_"] [data-testid="stSliderThumbValue"],[class*="st-key-val_"] [data-testid="stSliderTickBar"]{display:none}
[class*="st-key-val_"] [data-rac]:has(>div>input[type="range"]){width:18px;height:18px;background:#fff!important;border:4px solid var(--blue)}
[class*="st-key-val_"] [data-testid="stElementContainer"]:has(.val){position:absolute;top:0;right:0;width:auto!important}
.val{font:600 15px/24px var(--mono);color:var(--action)}[role="dialog"] [class*="st-key-val_"] label p{font-size:17px;font-weight:600}
[role="dialog"]{border-radius:16px}[role="dialog"] h2{font-size:28px;font-weight:700;letter-spacing:-.5px}
.ex{background:var(--ice);border-radius:10px;padding:16px 20px;display:grid;gap:8px}.ex>div{display:flex;justify-content:space-between;align-items:center}
.ex b{font-size:16px;font-weight:600;color:var(--action)}.ex strong{font-size:15px;font-weight:600;color:var(--ink)}.ex code{font-size:13px!important;font-weight:600!important;color:var(--slate)!important}
.ex .cutbar{height:16px;border-radius:4px;overflow:hidden;justify-content:flex-start;background:var(--dim)}.ex .cutbar i{height:100%;background:var(--blue);border-right:3px solid #0E2246}
/* ---- thanh bên ---- */
[data-testid="stSidebar"]{width:288px!important;min-width:288px!important;border:0}
[data-testid="stSidebarHeader"]{display:none}
[data-testid="stSidebarContent"]{display:flex;flex-direction:column;padding:0;scrollbar-gutter:auto;scrollbar-width:thin}
[data-testid="stSidebarUserContent"]{flex:1;display:flex;flex-direction:column;padding:30px 24px 28px}
[data-testid="stSidebarUserContent"]>div,[data-testid="stSidebarUserContent"]>div>[data-testid="stVerticalBlock"]{flex:1;display:flex;flex-direction:column}
[data-testid="stSidebarUserContent"]>div>[data-testid="stVerticalBlock"]{gap:13px}
[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.foot){margin-top:auto}
.brand{display:flex;align-items:center;gap:11px;font-size:24px;font-weight:700;letter-spacing:-.55px;color:#fff;padding-bottom:20px;white-space:nowrap}
.brand>span{width:38px;height:38px;border-radius:10px;background:var(--blue);display:flex;align-items:center;justify-content:center}
.rule{height:1px;background:var(--rim);margin:12px 0}
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p{font-size:13px;line-height:18px;font-weight:700;letter-spacing:1.15px;color:var(--muted);text-transform:uppercase}
[data-testid="stSidebar"] [data-baseweb="select"]>div{min-height:46px;border-radius:8px;font-size:15px;font-weight:600}
[data-testid="stSidebar"] [role="radiogroup"]{gap:12px}[data-testid="stSidebar"] [role="radiogroup"] p{font-size:17px;line-height:24px;color:var(--pale)}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p{font-weight:600;color:#fff}
[data-testid="stSidebar"] .val{font-family:inherit;font-size:20px;font-weight:700;color:#fff}
[data-testid="stSidebar"] .stButton button{min-height:46px;border-radius:8px;background:var(--deep);border-color:var(--rim)}
[data-testid="stSidebar"] .stButton button p{font-size:16px}
.meta{display:flex;align-items:center;gap:8px;font-size:15px;line-height:20px;color:var(--pale)}
.meta b{color:#fff;font-weight:600}
.foot{border-top:1px solid var(--rim);padding-top:14px;font-size:15px;line-height:20px;color:var(--muted)}
.foot div{display:flex;align-items:center;gap:9px;margin-bottom:14px}.foot b{font-size:17px;font-weight:800;letter-spacing:.8px;color:#fff}
.foot i{width:1px;height:14px;background:var(--rim)}.foot code{font-size:15px!important;font-weight:600!important;color:var(--dim)!important}
</style>"""
