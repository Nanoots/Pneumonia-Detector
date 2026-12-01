"""Streamlit front end: drop in a chest X-ray, get a verdict + heat map."""
import base64
import html
import io
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from matplotlib import colormaps
from PIL import Image

from dataset import IMG_SIZE, prepare_pil
from gradcam import grad_cam
from model import load_checkpoint

CKPT = "outputs/model.pt"
BORDERLINE = 0.10

st.set_page_config(page_title="Pneumonia X-ray Screening", page_icon="🫁",
                   layout="wide", initial_sidebar_state="collapsed")

# --------------------------------------------------------------------------- #
# Styling — one fixed viewport, no page scroll                                  #
# --------------------------------------------------------------------------- #
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
:root{
  --bg:#F3F6F9; --card:#FFFFFF; --line:#E3E9EF; --ink:#0F2A3F; --muted:#5B6B7A; --faint:#8A99A8;
  --accent:#0E7C86; --accent-soft:#E6F4F5;
  --pos:#C4320A; --pos-bg:#FEF3F2; --pos-line:#FECDCA;
  --neg:#067647; --neg-bg:#ECFDF3; --neg-line:#ABEFC6;
  --warn:#B54708; --warn-bg:#FFFAEB; --warn-line:#FEDF89;
  --panel-h:calc(100vh - 120px);
}
html, body, [class*="css"], .stApp{font-family:'Inter',system-ui,-apple-system,'Segoe UI',sans-serif;}
.stApp{background:var(--bg);}
header[data-testid="stHeader"], footer, #MainMenu, [data-testid="stToolbar"],
[data-testid="stDecoration"], [data-testid="stSidebar"], [data-testid="collapsedControl"]{display:none !important;}
.block-container{padding:14px 24px 0 24px !important; max-width:100% !important;}
@media (min-height:600px){
  html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"]{overflow:hidden !important;}
}
[data-testid="stVerticalBlock"]{gap:14px;}
.stMarkdown, [data-testid="stMarkdownContainer"]{margin-bottom:0 !important;}
[data-testid="stMarkdownContainer"] > div{margin:0;}

/* top bar */
.topbar{display:flex;align-items:center;justify-content:space-between;height:56px;padding:0 18px;box-sizing:border-box;
  background:var(--card);border:1px solid var(--line);border-radius:14px;}
.brand{display:flex;align-items:center;gap:12px;}
.logo{width:32px;height:32px;border-radius:9px;background:var(--accent);display:flex;align-items:center;justify-content:center;}
.brand h1{font-size:15px;font-weight:600;color:var(--ink);margin:0;padding:0;letter-spacing:-.01em;line-height:1.3;}
.brand small{display:block;font-size:11.5px;color:var(--faint);font-weight:400;}
.chips{display:flex;gap:8px;align-items:center;}
.chip{font-size:11.5px;color:var(--muted);background:var(--bg);border:1px solid var(--line);border-radius:999px;padding:4px 10px;white-space:nowrap;}
.chip b{color:var(--ink);font-weight:600;}
.chip.ruo{background:var(--warn-bg);border-color:var(--warn-line);color:var(--warn);font-weight:500;}
.chip.live{display:flex;align-items:center;gap:6px;}
.chip.live i{width:6px;height:6px;border-radius:50%;background:#12B76A;}

/* left panel (native widgets) */
div.st-key-study{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:20px 18px 16px;
  height:var(--panel-h) !important;min-height:var(--panel-h);flex:none !important;overflow-y:auto;box-sizing:border-box;}
div.st-key-study [data-testid="stVerticalBlock"]{gap:12px;}
.sec{font-size:11px;font-weight:600;letter-spacing:.08em;text-transform:uppercase;color:var(--faint);
  display:flex;align-items:center;gap:8px;padding-bottom:2px;}
.sec span{color:var(--accent);}
.sec:after{content:"";flex:1;height:1px;background:var(--line);}
[data-testid="stFileUploaderDropzone"]{background:var(--accent-soft);border:1.5px dashed #9CCFD3;border-radius:12px;padding:16px;}
[data-testid="stFileUploaderDropzone"]:hover{border-color:var(--accent);}
[data-testid="stFileUploaderDropzone"] button{background:var(--accent);color:#fff;border:none;border-radius:8px;}
[data-testid="stFileUploaderDropzone"] button:hover{background:#0B6870;color:#fff;}
[data-testid="stFileUploaderDropzoneInstructions"] span,
[data-testid="stFileUploaderDropzoneInstructions"] small{font-size:12px;}
[data-testid="stWidgetLabel"] p{font-size:13px;font-weight:500;color:var(--ink);}
[data-testid="stSliderTickBarMin"], [data-testid="stSliderTickBarMax"], [data-testid="stSliderThumbValue"]{font-family:inherit !important;font-size:11.5px;}
.note{font-size:11.5px;line-height:1.55;color:var(--faint);background:var(--bg);border-radius:10px;padding:10px 12px;}

/* shared card */
.card{height:var(--panel-h);background:var(--card);border:1px solid var(--line);border-radius:14px;padding:20px;
  display:flex;flex-direction:column;gap:18px;box-sizing:border-box;overflow-y:auto;}
.muted-h{font-size:11px;font-weight:600;letter-spacing:.08em;text-transform:uppercase;color:var(--faint);
  display:flex;align-items:center;justify-content:space-between;}
.spacer{flex:1;}

/* landing */
.welcome{align-items:center;justify-content:center;text-align:center;gap:0;}
.ring{width:72px;height:72px;border-radius:50%;background:var(--accent-soft);display:flex;align-items:center;justify-content:center;}
.welcome h2{margin:18px 0 6px;font-size:22px;font-weight:700;letter-spacing:-.02em;color:var(--ink);padding:0;}
.welcome > p{margin:0;font-size:13.5px;color:var(--muted);max-width:420px;line-height:1.55;}
.steps{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-top:30px;width:100%;max-width:640px;text-align:left;}
.step{border:1px solid var(--line);border-radius:12px;padding:14px;background:#FAFCFD;}
.step b{display:flex;align-items:center;justify-content:center;width:22px;height:22px;border-radius:6px;
  background:var(--accent);color:#fff;font-size:11.5px;font-weight:600;}
.step h4{margin:10px 0 4px;font-size:13px;font-weight:600;color:var(--ink);padding:0;}
.step p{margin:0;font-size:12px;color:var(--muted);line-height:1.5;}
.tips{display:flex;gap:8px;flex-wrap:wrap;justify-content:center;margin-top:20px;}
.tip{font-size:11.5px;color:var(--muted);border:1px solid var(--line);border-radius:999px;padding:4px 10px;}
.tip:before{content:"✓";color:var(--accent);font-weight:700;margin-right:6px;}
.status{font-size:11px;font-weight:600;letter-spacing:0;text-transform:none;color:var(--muted);
  background:var(--bg);border:1px solid var(--line);border-radius:999px;padding:3px 9px;}

/* stats + legend */
.stats{display:grid;grid-template-columns:repeat(2,1fr);gap:10px;}
.stats.three{grid-template-columns:repeat(3,1fr);}
.stat{border:1px solid var(--line);border-radius:10px;padding:10px 12px;background:#FAFCFD;}
.stat span{display:block;font-size:11px;color:var(--faint);}
.stat b{display:block;font-size:16px;font-weight:600;color:var(--ink);margin-top:2px;letter-spacing:-.01em;}
.keys{display:flex;flex-direction:column;gap:8px;}
.key{display:flex;align-items:center;gap:10px;font-size:12.5px;color:var(--muted);}
.key i{width:8px;height:8px;border-radius:50%;flex:none;}
.key b{color:var(--ink);font-weight:600;min-width:78px;}

/* viewer */
.viewer{height:var(--panel-h);background:#0A141D;border-radius:14px;display:flex;flex-direction:column;overflow:hidden;}
.vbar{display:flex;align-items:center;justify-content:space-between;gap:12px;padding:12px 16px;
  border-bottom:1px solid rgba(255,255,255,.07);font-size:12px;color:#8FA3B3;}
.vbar b{color:#E3EEF4;font-weight:500;}
.vbar .fn{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;}
.legend{display:flex;align-items:center;gap:8px;white-space:nowrap;font-size:11px;}
.legend i{display:block;width:90px;height:6px;border-radius:3px;
  background:linear-gradient(90deg,#00008F,#0000FF,#00FFFF,#FFFF00,#FF0000,#800000);}
.panes{flex:1;display:grid;gap:10px;padding:10px;min-height:0;}
.pane{position:relative;border-radius:10px;overflow:hidden;background:#050B10;min-height:0;}
.pane img{position:absolute;inset:0;width:100%;height:100%;object-fit:contain;}
.tag{position:absolute;top:10px;left:10px;z-index:1;font-size:10.5px;font-weight:600;letter-spacing:.08em;text-transform:uppercase;
  color:#CFE3EA;background:rgba(10,20,29,.7);border:1px solid rgba(255,255,255,.12);border-radius:6px;padding:4px 8px;}
.vfoot{padding:0 16px 12px;font-size:11px;color:#5F7686;}

/* assessment */
.verdict{border-radius:12px;padding:14px 16px;border:1px solid;}
.verdict.pos{background:var(--pos-bg);border-color:var(--pos-line);color:var(--pos);}
.verdict.neg{background:var(--neg-bg);border-color:var(--neg-line);color:var(--neg);}
.verdict .k{font-size:11px;font-weight:600;letter-spacing:.06em;text-transform:uppercase;opacity:.85;}
.verdict .v{font-size:22px;font-weight:700;letter-spacing:-.02em;margin-top:2px;display:flex;align-items:center;gap:9px;}
.dot{width:9px;height:9px;border-radius:50%;background:currentColor;}
.prob .num{font-size:40px;font-weight:700;letter-spacing:-.03em;color:var(--ink);line-height:1;}
.prob .lbl{font-size:12.5px;color:var(--muted);margin-top:6px;}
.gauge{position:relative;margin-top:26px;}
.track{height:8px;border-radius:4px;background:#E9EEF3;overflow:hidden;}
.fill{height:100%;border-radius:4px;}
.thr{position:absolute;top:-5px;width:2px;height:18px;background:var(--ink);border-radius:1px;transform:translateX(-1px);}
.thr span{position:absolute;bottom:22px;left:50%;transform:translateX(-50%);font-size:10.5px;font-weight:600;color:var(--ink);white-space:nowrap;}
.thr.r span{left:auto;right:0;transform:none;}
.thr.l span{left:0;transform:none;}
.ticks{display:flex;justify-content:space-between;font-size:10.5px;color:var(--faint);margin-top:6px;}
.alert{font-size:12.5px;line-height:1.5;border-radius:10px;padding:10px 12px;border:1px solid;}
.alert.warn{background:var(--warn-bg);border-color:var(--warn-line);color:var(--warn);}
.alert.info{background:var(--bg);border-color:var(--line);color:var(--muted);}
</style>
"""

LOGO = ('<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2.4" '
        'stroke-linecap="round"><path d="M12 4v16M4 12h16"/></svg>')
UPLOAD_ICON = ('<svg width="30" height="30" viewBox="0 0 24 24" fill="none" stroke="#0E7C86" stroke-width="1.8" '
               'stroke-linecap="round" stroke-linejoin="round"><path d="M12 15V4M7.5 8.5 12 4l4.5 4.5"/>'
               '<path d="M4 14v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4"/></svg>')

KEYS = """<div class="keys">
<div class="key"><i style="background:var(--neg)"></i><b>Normal</b>Score below threshold</div>
<div class="key"><i style="background:#F79009"></i><b>Borderline</b>Within 10% of threshold</div>
<div class="key"><i style="background:var(--pos)"></i><b>Pneumonia</b>Score at or above threshold</div>
</div>"""


def h(s: str) -> str:
    """Flatten an HTML snippet to one line so markdown never treats it as code."""
    return " ".join(line.strip() for line in s.splitlines() if line.strip())


def show(s: str) -> None:
    st.markdown(h(s), unsafe_allow_html=True)


def to_data_uri(img: Image.Image, fmt: str = "JPEG") -> str:
    buf = io.BytesIO()
    img.save(buf, format=fmt, quality=90)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode()


def cam_on_full(film: Image.Image, cam: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Project the 224px Grad-CAM back onto the full film.

    The model only sees a centre square crop (eval_transform), so the heat map
    is placed over that square and everything outside it is dimmed — the
    reader can see exactly which part of the film the score is based on.
    """
    w, h_ = film.size
    side = min(w, h_) * IMG_SIZE / int(IMG_SIZE * 1.14)
    x0, y0 = round((w - side) / 2), round((h_ - side) / 2)
    x1, y1 = round((w + side) / 2), round((h_ + side) / 2)
    base = np.asarray(film.convert("RGB"), dtype=np.float32) / 255
    out = base * 0.3
    small = Image.fromarray((cam * 255).astype(np.uint8)).resize((x1 - x0, y1 - y0), Image.BILINEAR)
    heat = colormaps["jet"](np.asarray(small, dtype=np.float32) / 255)[..., :3]
    out[y0:y1, x0:x1] = (1 - alpha) * base[y0:y1, x0:x1] + alpha * heat
    return Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8))


def fmt_prob(p: float) -> str:
    if p > 0.999:
        return "&gt;99.9%"
    if p < 0.001:
        return "&lt;0.1%"
    return f"{p:.1%}"


# --------------------------------------------------------------------------- #
# Model + inference                                                             #
# --------------------------------------------------------------------------- #
@st.cache_resource
def get_model(path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net, ckpt = load_checkpoint(path, device)
    return net, ckpt, device


@st.cache_data(show_spinner=False, max_entries=32)
def analyse(data: bytes, arch: str, _net, _device):
    """Probability + display images. Cached so moving the threshold is instant."""
    img = Image.open(io.BytesIO(data))
    cam, prob = grad_cam(_net, arch, prepare_pil(img), _device)
    film = img.convert("L")
    film.thumbnail((1100, 1100))
    return to_data_uri(film), to_data_uri(cam_on_full(film, cam)), prob, img.size


st.markdown(CSS, unsafe_allow_html=True)

if not Path(CKPT).exists():
    show(f"""<div class="topbar"><div class="brand"><div class="logo">{LOGO}</div>
    <h1>Pneumonia X-ray Screening</h1></div></div>""")
    st.error(f"No trained model at `{CKPT}`. Run `python train.py` first.")
    st.stop()

net, ckpt, device = get_model(CKPT)
default_thr = float(ckpt.get("threshold", 0.5))
vm = ckpt.get("val_metrics", {})
arch = html.escape(str(ckpt["arch"]))

show(f"""<div class="topbar">
<div class="brand"><div class="logo">{LOGO}</div>
<div><h1>Pneumonia X-ray Screening</h1><small>Chest radiograph triage assistant</small></div></div>
<div class="chips"><span class="chip live"><i></i>Model ready</span>
<span class="chip">{arch} · <b>{device.type.upper()}</b></span>
<span class="chip ruo">Research use only</span></div></div>""")

left, centre, right = st.columns([1, 2.35, 1.15], gap="medium")

# --------------------------------------------------------------------------- #
# Study panel                                                                   #
# --------------------------------------------------------------------------- #
with left:
    with st.container(key="study"):
        show('<div class="sec"><span>01</span>Study</div>')
        files = st.file_uploader("Chest X-ray", type=["jpg", "jpeg", "png", "bmp"],
                                 accept_multiple_files=True, label_visibility="collapsed")
        current = None
        if files:
            if len(files) > 1:
                names = [f.name for f in files]
                pick = st.selectbox("Viewing case", range(len(files)),
                                    format_func=lambda i: f"{i + 1}/{len(files)} · {names[i]}")
                current = files[pick]
            else:
                current = files[0]

        show('<div class="sec"><span>02</span>Settings</div>')
        thr = st.slider("Decision threshold", 0.01, 0.99, min(max(default_thr, 0.01), 0.99), 0.005,
                        format="%.3f",
                        help="Lower = catches more pneumonia, more false alarms. "
                             "Higher = fewer false alarms, more missed cases.")
        show_cam = st.toggle("Grad-CAM heat map", value=True)
        show("""<div class="note">Not a medical device and not a substitute for a radiologist.
        Always confirm the heat map focuses on the lung fields, not labels, tubes or markers.</div>""")

# --------------------------------------------------------------------------- #
# Landing                                                                       #
# --------------------------------------------------------------------------- #
if current is None:
    with centre:
        show(f"""<div class="card welcome">
        <div class="ring">{UPLOAD_ICON}</div>
        <h2>Start a new screening</h2>
        <p>Upload a chest radiograph in the Study panel. The model scores it for pneumonia
        and shows which regions drove that score.</p>
        <div class="steps">
        <div class="step"><b>1</b><h4>Upload</h4><p>Frontal PA or AP film as JPG, PNG or BMP.</p></div>
        <div class="step"><b>2</b><h4>Analyse</h4><p>A {arch} network scores the probability of pneumonia.</p></div>
        <div class="step"><b>3</b><h4>Review</h4><p>Check the verdict and that the heat map sits on the lungs.</p></div>
        </div>
        <div class="tips"><span class="tip">Whole chest in frame</span><span class="tip">Minimal rotation</span>
        <span class="tip">De-identified images only</span></div>
        </div>""")
    with right:
        stats = ""
        if vm:
            stats = f"""<div class="stats">
            <div class="stat"><span>AUC</span><b>{vm.get("auc", float("nan")):.3f}</b></div>
            <div class="stat"><span>Threshold</span><b>{default_thr:.3f}</b></div>
            <div class="stat"><span>Sensitivity</span><b>{vm.get("sensitivity", 0):.1%}</b></div>
            <div class="stat"><span>Specificity</span><b>{vm.get("specificity", 0):.1%}</b></div>
            </div>"""
        show(f"""<div class="card">
        <div class="muted-h">Assessment<span class="status">Awaiting study</span></div>
        <div class="alert info">The verdict, probability and confidence will appear here once a film is uploaded.</div>
        <div class="muted-h">Model performance · validation</div>{stats}
        <div class="spacer"></div>
        <div class="muted-h">Reading the result</div>{KEYS}
        </div>""")
    st.stop()

# --------------------------------------------------------------------------- #
# Result                                                                        #
# --------------------------------------------------------------------------- #
with st.spinner("Analysing…"):
    orig_uri, cam_uri, prob, (w, hgt) = analyse(current.getvalue(), ckpt["arch"], net, device)

pneumonia = prob >= thr
margin = abs(prob - thr)
borderline = margin < BORDERLINE
fname = html.escape(current.name)

with centre:
    panes = [f'<div class="pane"><span class="tag">Original</span><img src="{orig_uri}" alt="Chest X-ray"></div>']
    if show_cam:
        panes.append(f'<div class="pane"><span class="tag">Grad-CAM</span>'
                     f'<img src="{cam_uri}" alt="Grad-CAM heat map"></div>')
    legend = '<div class="legend">low<i></i>high</div>' if show_cam else ""
    foot = ('<div class="vfoot">Dimmed edges fall outside the square region the model analyses.</div>'
            if show_cam else "")
    show(f"""<div class="viewer">
    <div class="vbar"><div class="fn"><b>{fname}</b> · {w}×{hgt}px</div>{legend}</div>
    <div class="panes" style="grid-template-columns:{'1fr 1fr' if show_cam else '1fr'}">{''.join(panes)}</div>
    {foot}</div>""")

with right:
    cls, label = ("pos", "Pneumonia") if pneumonia else ("neg", "Normal")
    sub = "Above threshold" if pneumonia else "Below threshold"
    fill = "var(--pos)" if pneumonia else "var(--neg)"
    pct = min(max(prob, 0.0), 1.0) * 100
    side = " r" if thr > 0.8 else (" l" if thr < 0.2 else "")
    alert = (f'<div class="alert warn"><b>Borderline.</b> The score is within {BORDERLINE:.0%} of the '
             f'threshold. Treat as indeterminate and review clinically.</div>' if borderline else
             '<div class="alert info">Correlate with clinical findings. The heat map shows the regions '
             'that drove the score.</div>')
    show(f"""<div class="card">
    <div class="verdict {cls}"><div class="k">Assessment · {sub}</div>
    <div class="v"><span class="dot"></span>{label}</div></div>
    <div class="prob"><div class="num">{fmt_prob(prob)}</div><div class="lbl">Probability of pneumonia</div>
    <div class="gauge"><div class="track"><div class="fill" style="width:{pct:.1f}%;background:{fill}"></div></div>
    <div class="thr{side}" style="left:{thr * 100:.1f}%"><span>Threshold {thr:.3f}</span></div>
    <div class="ticks"><span>0%</span><span>50%</span><span>100%</span></div></div></div>
    <div class="stats three">
    <div class="stat"><span>Margin</span><b>{margin:.1%}</b></div>
    <div class="stat"><span>Confidence</span><b>{"Borderline" if borderline else "Clear"}</b></div>
    <div class="stat"><span>Threshold</span><b>{thr:.3f}</b></div>
    </div>
    {alert}
    <div class="spacer"></div>
    <div class="muted-h">Reading the result</div>{KEYS}
    </div>""")
