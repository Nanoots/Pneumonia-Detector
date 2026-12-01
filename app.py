"""Streamlit front end: drop in a chest X-ray, get a verdict + heat map."""
import base64
import html
import io
from pathlib import Path

import streamlit as st
import torch
from PIL import Image

from dataset import prepare_pil
from gradcam import grad_cam, overlay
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
  --panel-h:calc(100vh - 112px);
}
html, body, [class*="css"], .stApp {font-family:'Inter',system-ui,-apple-system,'Segoe UI',sans-serif;}
.stApp{background:var(--bg);}
header[data-testid="stHeader"], footer, #MainMenu, [data-testid="stToolbar"],
[data-testid="stDecoration"], [data-testid="stSidebar"], [data-testid="collapsedControl"]{display:none !important;}
.block-container{padding:14px 24px 0 24px !important; max-width:100% !important;}
@media (min-height:600px){
  html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"]{overflow:hidden !important;}
}
[data-testid="stVerticalBlock"]{gap:14px;}

/* top bar */
.topbar{display:flex;align-items:center;justify-content:space-between;height:52px;padding:0 18px;
  background:var(--card);border:1px solid var(--line);border-radius:14px;}
.brand{display:flex;align-items:center;gap:12px;}
.logo{width:32px;height:32px;border-radius:9px;background:var(--accent);display:flex;align-items:center;justify-content:center;}
.brand h1{font-size:15px;font-weight:600;color:var(--ink);margin:0;padding:0;letter-spacing:-.01em;}
.brand small{display:block;font-size:11.5px;color:var(--faint);font-weight:400;margin-top:1px;}
.chips{display:flex;gap:8px;align-items:center;}
.chip{font-size:11.5px;color:var(--muted);background:var(--bg);border:1px solid var(--line);border-radius:999px;padding:4px 10px;white-space:nowrap;}
.chip b{color:var(--ink);font-weight:600;}
.chip.ruo{background:var(--warn-bg);border-color:var(--warn-line);color:var(--warn);font-weight:500;}

/* left panel (native widgets) */
.st-key-study{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:18px 18px 14px;
  height:var(--panel-h);overflow-y:auto;box-sizing:border-box;}
.st-key-study [data-testid="stVerticalBlock"]{gap:10px;}
.sec{font-size:11px;font-weight:600;letter-spacing:.08em;text-transform:uppercase;color:var(--faint);margin:2px 0 -2px;}
.sec span{color:var(--accent);margin-right:6px;}
[data-testid="stFileUploaderDropzone"]{background:var(--accent-soft);border:1.5px dashed #9CCFD3;border-radius:12px;padding:14px;}
[data-testid="stFileUploaderDropzone"]:hover{border-color:var(--accent);}
[data-testid="stFileUploaderDropzone"] button{background:var(--accent);color:#fff;border:none;border-radius:8px;}
[data-testid="stFileUploaderDropzone"] button:hover{background:#0B6870;color:#fff;}
[data-testid="stFileUploaderDropzoneInstructions"] span{font-size:12.5px;}
[data-testid="stWidgetLabel"] p{font-size:13px;font-weight:500;color:var(--ink);}
.note{font-size:11.5px;line-height:1.5;color:var(--faint);border-top:1px solid var(--line);padding-top:12px;margin-top:4px;}

/* viewer */
.viewer{display:grid;gap:12px;height:var(--panel-h);}
.pane{position:relative;background:#0A141D;border-radius:14px;overflow:hidden;display:flex;align-items:center;justify-content:center;}
.pane img{max-width:100%;max-height:100%;object-fit:contain;}
.tag{position:absolute;top:12px;left:12px;font-size:10.5px;font-weight:600;letter-spacing:.08em;text-transform:uppercase;
  color:#CFE3EA;background:rgba(255,255,255,.08);border:1px solid rgba(255,255,255,.12);border-radius:6px;padding:4px 8px;backdrop-filter:blur(6px);}
.fname{position:absolute;bottom:12px;left:12px;font-size:11px;color:#7F95A6;max-width:80%;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;}
.legend{position:absolute;bottom:12px;right:12px;display:flex;align-items:center;gap:8px;font-size:10.5px;color:#7F95A6;}
.legend i{display:block;width:90px;height:6px;border-radius:3px;
  background:linear-gradient(90deg,#00008F,#0000FF,#00FFFF,#FFFF00,#FF0000,#800000);}
.empty{height:var(--panel-h);border:1.5px dashed #C9D5DF;border-radius:14px;background:var(--card);
  display:flex;flex-direction:column;align-items:center;justify-content:center;gap:10px;text-align:center;}
.empty h3{margin:6px 0 0;font-size:16px;font-weight:600;color:var(--ink);padding:0;}
.empty p{margin:0;font-size:13px;color:var(--muted);max-width:320px;line-height:1.5;}

/* assessment card */
.result{height:var(--panel-h);background:var(--card);border:1px solid var(--line);border-radius:14px;padding:20px;
  display:flex;flex-direction:column;gap:18px;box-sizing:border-box;overflow-y:auto;}
.verdict{border-radius:12px;padding:14px 16px;border:1px solid;}
.verdict.pos{background:var(--pos-bg);border-color:var(--pos-line);color:var(--pos);}
.verdict.neg{background:var(--neg-bg);border-color:var(--neg-line);color:var(--neg);}
.verdict .k{font-size:11px;font-weight:600;letter-spacing:.08em;text-transform:uppercase;opacity:.8;}
.verdict .v{font-size:22px;font-weight:700;letter-spacing:-.02em;margin-top:2px;display:flex;align-items:center;gap:8px;}
.dot{width:9px;height:9px;border-radius:50%;background:currentColor;box-shadow:0 0 0 4px rgba(0,0,0,.05);}
.prob .num{font-size:44px;font-weight:700;letter-spacing:-.03em;color:var(--ink);line-height:1;}
.prob .lbl{font-size:12.5px;color:var(--muted);margin-top:6px;}
.gauge{position:relative;margin-top:22px;}
.track{height:8px;border-radius:4px;background:#E9EEF3;overflow:hidden;}
.fill{height:100%;border-radius:4px;}
.thr{position:absolute;top:-6px;width:2px;height:20px;background:var(--ink);border-radius:1px;transform:translateX(-1px);}
.thr span{position:absolute;bottom:22px;left:50%;transform:translateX(-50%);font-size:10.5px;font-weight:600;color:var(--ink);white-space:nowrap;}
.ticks{display:flex;justify-content:space-between;font-size:10.5px;color:var(--faint);margin-top:6px;}
.rows{border-top:1px solid var(--line);}
.row{display:flex;justify-content:space-between;font-size:13px;padding:9px 0;border-bottom:1px solid var(--line);}
.row span{color:var(--muted);} .row b{color:var(--ink);font-weight:600;}
.alert{font-size:12.5px;line-height:1.45;border-radius:10px;padding:10px 12px;border:1px solid;}
.alert.warn{background:var(--warn-bg);border-color:var(--warn-line);color:var(--warn);}
.alert.info{background:var(--bg);border-color:var(--line);color:var(--muted);}
.spacer{flex:1;}
.muted-h{font-size:11px;font-weight:600;letter-spacing:.08em;text-transform:uppercase;color:var(--faint);}
.skel{height:10px;border-radius:5px;background:#EEF2F6;}
</style>
"""

LOGO = ('<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2.4" '
        'stroke-linecap="round"><path d="M12 4v16M4 12h16"/></svg>')
UPLOAD_ICON = ('<svg width="40" height="40" viewBox="0 0 24 24" fill="none" stroke="#0E7C86" stroke-width="1.6" '
               'stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="18" height="18" rx="4"/>'
               '<path d="M12 16V8M8.5 11.5 12 8l3.5 3.5"/></svg>')


def h(s: str) -> str:
    """Flatten an HTML snippet to one line so markdown never treats it as code."""
    return "".join(line.strip() for line in s.splitlines())


def show(s: str) -> None:
    st.markdown(h(s), unsafe_allow_html=True)


def to_data_uri(img: Image.Image, max_side: int = 1100) -> str:
    img = img.convert("L") if img.mode not in ("L", "RGB") else img
    img = img.copy()
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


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
    x = prepare_pil(img)
    cam, prob = grad_cam(_net, arch, x, _device)
    return to_data_uri(img), to_data_uri(overlay(x, cam)), prob


st.markdown(CSS, unsafe_allow_html=True)

if not Path(CKPT).exists():
    show(f"""<div class="topbar"><div class="brand"><div class="logo">{LOGO}</div>
    <h1>Pneumonia X-ray Screening</h1></div></div>""")
    st.error(f"No trained model at `{CKPT}`. Run `python train.py` first.")
    st.stop()

net, ckpt, device = get_model(CKPT)
default_thr = float(ckpt.get("threshold", 0.5))
vm = ckpt.get("val_metrics", {})

chips = [f'<span class="chip">Model <b>{html.escape(str(ckpt["arch"]))}</b></span>',
         f'<span class="chip">Device <b>{device.type.upper()}</b></span>']
if vm:
    chips += [f'<span class="chip">AUC <b>{vm.get("auc", float("nan")):.3f}</b></span>',
              f'<span class="chip">Sens <b>{vm.get("sensitivity", 0):.2f}</b> · '
              f'Spec <b>{vm.get("specificity", 0):.2f}</b></span>']
chips.append('<span class="chip ruo">Research use only</span>')

show(f"""<div class="topbar">
<div class="brand"><div class="logo">{LOGO}</div>
<div><h1>Pneumonia X-ray Screening</h1><small>Chest radiograph triage assistant</small></div></div>
<div class="chips">{''.join(chips)}</div></div>""")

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

        show('<div class="sec" style="margin-top:8px"><span>02</span>Settings</div>')
        thr = st.slider("Decision threshold", 0.01, 0.99, min(max(default_thr, 0.01), 0.99), 0.005,
                        format="%.3f",
                        help="Lower = catches more pneumonia, more false alarms. "
                             "Higher = fewer false alarms, more missed cases.")
        show_cam = st.toggle("Grad-CAM heat map", value=True)
        show("""<div class="note">Not a medical device and not a substitute for a radiologist.
        Always confirm the heat map focuses on the lung fields — not labels, tubes or markers.</div>""")

# --------------------------------------------------------------------------- #
# Viewer + assessment                                                           #
# --------------------------------------------------------------------------- #
if current is None:
    with centre:
        show(f"""<div class="empty">{UPLOAD_ICON}<h3>No study loaded</h3>
        <p>Upload a frontal (PA/AP) chest radiograph in JPG, PNG or BMP to begin screening.</p></div>""")
    with right:
        show("""<div class="result"><div class="muted-h">Assessment</div>
        <div class="skel" style="width:60%;height:44px;border-radius:12px"></div>
        <div class="skel" style="width:40%;height:36px"></div>
        <div class="skel" style="width:100%"></div>
        <div class="skel" style="width:85%"></div><div class="skel" style="width:70%"></div>
        <div class="spacer"></div>
        <div class="alert info">Results appear here once an image is uploaded.</div></div>""")
    st.stop()

with st.spinner("Analysing…"):
    orig_uri, cam_uri, prob = analyse(current.getvalue(), ckpt["arch"], net, device)

pneumonia = prob >= thr
margin = abs(prob - thr)
borderline = margin < BORDERLINE
fname = html.escape(current.name)
short = html.escape(current.name if len(current.name) < 26 else current.name[:23] + "…")

with centre:
    panes = [f"""<div class="pane"><span class="tag">Original</span><img src="{orig_uri}" alt="X-ray">
    <span class="fname">{fname}</span></div>"""]
    if show_cam:
        panes.append(f"""<div class="pane"><span class="tag">Grad-CAM</span><img src="{cam_uri}" alt="Grad-CAM">
        <div class="legend">low<i></i>high</div></div>""")
    cols = "1fr 1fr" if show_cam else "1fr"
    show(f'<div class="viewer" style="grid-template-columns:{cols}">{"".join(panes)}</div>')

with right:
    cls, label = ("pos", "Pneumonia") if pneumonia else ("neg", "Normal")
    sub = "Above decision threshold" if pneumonia else "Below decision threshold"
    fill = "var(--pos)" if pneumonia else "var(--neg)"
    pct = min(max(prob, 0.0), 1.0) * 100
    alert = (f'<div class="alert warn"><b>Borderline.</b> Score is within {BORDERLINE:.0%} of the threshold — '
             f'treat as indeterminate and review clinically.</div>' if borderline else
             '<div class="alert info">Correlate with clinical findings. The heat map shows regions '
             'that drove the score.</div>')
    show(f"""<div class="result">
    <div class="verdict {cls}"><div class="k">Assessment · {sub}</div>
    <div class="v"><span class="dot"></span>{label}</div></div>
    <div class="prob"><div class="num">{prob:.1%}</div><div class="lbl">Probability of pneumonia</div>
    <div class="gauge"><div class="track"><div class="fill" style="width:{pct:.1f}%;background:{fill}"></div></div>
    <div class="thr" style="left:{thr * 100:.1f}%"><span>Threshold {thr:.3f}</span></div>
    <div class="ticks"><span>0%</span><span>50%</span><span>100%</span></div></div></div>
    <div class="rows">
    <div class="row"><span>Margin from threshold</span><b>{margin:.1%}</b></div>
    <div class="row"><span>Confidence</span><b>{"Borderline" if borderline else "Clear"}</b></div>
    <div class="row"><span>Case</span><b>{short}</b></div>
    </div>
    <div class="spacer"></div>{alert}</div>""")
