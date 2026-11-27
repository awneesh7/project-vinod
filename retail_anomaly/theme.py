"""Dark/Light theme, animated KPI cards, fullscreen button, activity-feed HTML."""
from html import escape

PALETTE = {
    True: dict(bg="#0e1120", card="#171b30", text="#e9ebf8", muted="#9aa1c0", border="#2a2f4d", accent="#8b7cf6", side="#12162a", input="#1d2240"),
    False: dict(bg="#f4f5fb", card="#ffffff", text="#1a1e3b", muted="#5c6385", border="#e1e4f0", accent="#5b4be0", side="#ffffff", input="#ffffff"),
}


def css(dark):
    p = PALETTE[dark]
    # config.toml uses base="dark", so tables are natively dark; in light mode we invert them (canvas grids ignore CSS colours).
    invert = "" if dark else "[data-testid='stDataFrame'] { filter: invert(.93) hue-rotate(180deg); border-radius: 10px; }"
    return f"""<style>
.stApp {{ background: {p['bg']}; color: {p['text']}; }}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stSidebar"] {{ background: {p['side']}; border-right: 1px solid {p['border']}; }}
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp p, .stApp label, .stApp li, .stApp span, .stApp div[data-testid="stMarkdownContainer"] {{ color: {p['text']}; }}
.stApp small, .stApp [data-testid="stCaptionContainer"] {{ color: {p['muted']} !important; }}
[data-testid="stMetric"] {{ background: {p['card']}; border: 1px solid {p['border']}; border-radius: 14px; padding: 12px 16px; }}
[data-testid="stMetricValue"], [data-testid="stMetricLabel"] {{ color: {p['text']} !important; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 6px; }}
.stTabs [data-baseweb="tab"] {{ background: {p['card']}; border-radius: 10px 10px 0 0; padding: 8px 16px; }}
.stTabs [aria-selected="true"] {{ border-bottom: 3px solid {p['accent']}; }}
[data-baseweb="input"] > div, [data-baseweb="select"] > div, textarea, input {{ background: {p['input']} !important; color: {p['text']} !important; border-color: {p['border']} !important; }}
[data-baseweb="popover"] ul, [data-baseweb="menu"] {{ background: {p['card']} !important; color: {p['text']} !important; }}
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {{ border-radius: 10px; border: 1px solid {p['border']}; background: {p['card']}; color: {p['text']}; transition: all .2s; }}
.stButton > button:hover, .stDownloadButton > button:hover {{ border-color: {p['accent']}; color: {p['accent']}; transform: translateY(-1px); }}
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"], .stFormSubmitButton > button {{ background: {p['accent']}; color: #fff; border: none; }}
[data-testid="stSidebar"] [role="radiogroup"] label {{ padding: 9px 12px; border-radius: 10px; margin: 2px 0; transition: background .15s; cursor: pointer; }}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {{ background: {p['input']}; }}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{ background: {p['accent']}; }}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) * {{ color: #fff !important; }}
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {{ display: none; }}
{invert}
.rc-card {{ background: {p['card']}; border: 1px solid {p['border']}; border-radius: 14px; padding: 14px 18px; margin-bottom: 12px; animation: rcfade .5s ease; }}
.rc-title {{ font-weight: 700; font-size: 1.05rem; margin-bottom: 6px; }}
.feed {{ max-height: 340px; overflow-y: auto; background: {p['card']}; border: 1px solid {p['border']}; border-radius: 14px; padding: 6px 12px; }}
.feed-item {{ display: flex; gap: 10px; align-items: flex-start; padding: 8px 0; border-bottom: 1px dashed {p['border']}; animation: rcslide .45s ease; font-size: .88rem; }}
.feed-item:last-child {{ border-bottom: none; }}
.feed-time {{ color: {p['muted']}; font-size: .75rem; min-width: 62px; }}
.pill {{ display:inline-block; padding: 1px 9px; border-radius: 999px; font-size: .72rem; font-weight: 700; color: #fff; }}
.live-dot {{ display:inline-block; width:10px; height:10px; border-radius:50%; background:#30a46c; margin-right:6px; animation: rcpulse 1.4s infinite; }}
.hero {{ background: linear-gradient(120deg, {p['accent']}, #22c1c3); color:#fff; border-radius: 16px; padding: 18px 24px; margin-bottom: 14px; }}
.hero h2, .hero p, .hero span {{ color:#fff !important; margin:0; }}
@keyframes rcfade {{ from {{ opacity: 0; transform: translateY(8px); }} to {{ opacity: 1; transform: none; }} }}
@keyframes rcslide {{ from {{ opacity: 0; transform: translateX(-12px); }} to {{ opacity: 1; transform: none; }} }}
@keyframes rcpulse {{ 0% {{ box-shadow: 0 0 0 0 rgba(48,164,108,.7); }} 70% {{ box-shadow: 0 0 0 9px rgba(48,164,108,0); }} 100% {{ box-shadow: 0 0 0 0 rgba(48,164,108,0); }} }}
</style>"""


def pill(text, color):
    return f"<span class='pill' style='background:{color}'>{escape(str(text))}</span>"


def feed_html(items, empty="No activity yet."):
    """items: list of (time, icon, html_text, color)."""
    if not items:
        return f"<div class='feed'><div class='feed-item'>{escape(empty)}</div></div>"
    rows = "".join(f"<div class='feed-item'><span class='feed-time'>{escape(str(t))}</span><span>{i}</span>"
                   f"<span style='border-left:3px solid {c}; padding-left:8px'>{txt}</span></div>" for t, i, txt, c in items)
    return f"<div class='feed'>{rows}</div>"


def kpi_html(items, dark):
    """Animated KPI cards for components.html: count-up numbers + drawing sparklines."""
    p = PALETTE[dark]
    cards = ""
    for it in items:
        sp = ""
        vals = it.get("spark") or []
        if len(vals) > 1:
            lo, hi = min(vals), max(vals); rng = (hi - lo) or 1
            pts = " ".join(f"{i * 100 / (len(vals) - 1):.1f},{28 - (v - lo) / rng * 26:.1f}" for i, v in enumerate(vals))
            sp = (f"<svg viewBox='0 0 100 30' preserveAspectRatio='none' class='sp'><polyline points='{pts}' fill='none' stroke='{it['color']}' "
                  f"stroke-width='2' pathLength='300' vector-effect='non-scaling-stroke'/></svg>")
        cards += (f"<div class='card' style='border-top:4px solid {it['color']}'><div class='ic'>{it.get('icon', '')}</div>"
                  f"<div class='lb'>{escape(it['label'])}</div>"
                  f"<div class='nm'><span class='num' data-v='{float(it['value']):.4f}' data-d='{it.get('decimals', 0)}' "
                  f"data-p=\"{escape(it.get('prefix', ''))}\" data-s=\"{escape(it.get('suffix', ''))}\">0</span></div>"
                  f"<div class='sb'>{escape(it.get('sub', ''))}</div>{sp}</div>")
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
body{{margin:0;font-family:Segoe UI,Roboto,Arial,sans-serif;background:transparent}}
.row{{display:grid;grid-template-columns:repeat({max(len(items), 1)},1fr);gap:12px}}
.card{{position:relative;background:{p['card']};border:1px solid {p['border']};border-radius:14px;padding:12px 14px 8px;overflow:hidden;
 animation:up .6s ease both;transition:transform .2s, box-shadow .2s}}
.card:hover{{transform:translateY(-4px);box-shadow:0 10px 24px rgba(0,0,0,.25)}}
.ic{{position:absolute;right:12px;top:8px;font-size:22px;opacity:.85}}
.lb{{color:{p['muted']};font-size:12px;font-weight:600;text-transform:uppercase;letter-spacing:.04em}}
.nm{{color:{p['text']};font-size:27px;font-weight:800;margin:4px 0 0}}
.sb{{color:{p['muted']};font-size:11px;min-height:14px}}
.sp{{width:100%;height:30px;margin-top:2px}} .sp polyline{{stroke-dasharray:300;stroke-dashoffset:300;animation:draw 1.6s .3s forwards}}
@keyframes up{{from{{opacity:0;transform:translateY(16px)}}to{{opacity:1;transform:none}}}}
@keyframes draw{{to{{stroke-dashoffset:0}}}}
@media(max-width:800px){{.row{{grid-template-columns:repeat(2,1fr)}}}}
</style></head><body><div class="row">{cards}</div><script>
document.querySelectorAll('.num').forEach(function(el){{var v=parseFloat(el.dataset.v),d=parseInt(el.dataset.d),p=el.dataset.p||'',s=el.dataset.s||'',t0=null;
function f(t){{if(!t0)t0=t;var k=Math.min((t-t0)/1100,1);k=1-Math.pow(1-k,3);
el.textContent=p+(v*k).toLocaleString('en-IN',{{minimumFractionDigits:d,maximumFractionDigits:d}})+s;if(k<1)requestAnimationFrame(f);}}requestAnimationFrame(f);}});
</script></body></html>"""


def fullscreen_html(dark):
    p = PALETTE[dark]
    return f"""<!DOCTYPE html><html><body style="margin:0">
<button id="b" style="width:100%;padding:9px;border-radius:10px;border:1px solid {p['border']};background:{p['card']};color:{p['text']};cursor:pointer;font-size:14px">
&#9974; Fullscreen dashboard</button><script>
document.getElementById('b').onclick=function(){{try{{var d=window.parent.document;
if(!d.fullscreenElement){{d.documentElement.requestFullscreen();}}else{{d.exitFullscreen();}}}}catch(e){{alert('Fullscreen blocked by the browser. Press F11 instead.');}}}};
</script></body></html>"""
