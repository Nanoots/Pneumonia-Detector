"""Streamlit front end: drop in a chest X-ray, get a verdict + heat map."""
import base64
import html
import io
import math
from pathlib import Path

import numpy as np
import streamlit as st
import streamlit.components.v1 as components
import torch
from matplotlib import colormaps
from PIL import Image

from dataset import IMG_SIZE, prepare_pil
from gradcam import grad_cam
from model import load_checkpoint

CKPT = "outputs/model.pt"
BORDERLINE = 0.10
BROCHURE = Path(__file__).parent / "assets" / "brochure.html"

st.set_page_config(page_title="Pneumonia X-ray Screening", page_icon="🫁",
                   layout="wide", initial_sidebar_state="collapsed")

# --------------------------------------------------------------------------- #
# Styling — one fixed viewport, no page scroll                                  #
# --------------------------------------------------------------------------- #
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root{
  --bg:#F2F6F8; --card:#FFFFFF; --line:#E2E9EE; --ink:#0D2536; --muted:#5B6B7A; --faint:#8A99A8;
  --accent:#0E8A94; --accent-2:#13B5B1; --accent-soft:#E4F4F4;
  --pos:#D9480F; --pos-bg:#FFF4EE; --pos-line:#FFD4BF;
  --neg:#0A8754; --neg-bg:#EAFBF2; --neg-line:#B5EED0;
  --warn:#C2610C; --warn-bg:#FFF8EB; --warn-line:#FBDDA6;
  --shadow:0 1px 2px rgba(13,37,54,.04),0 10px 30px -14px rgba(13,37,54,.14);
  --panel-h:calc(100vh - 120px);
}
html, body, [class*="css"], .stApp{font-family:'Inter',system-ui,-apple-system,'Segoe UI',sans-serif;}
.stApp{background:
  radial-gradient(900px 520px at 0% -10%, #DDF1F1 0, transparent 60%),
  radial-gradient(800px 500px at 100% 110%, #E3EAF6 0, transparent 60%), var(--bg);}
header[data-testid="stHeader"], footer, #MainMenu, [data-testid="stToolbar"],
[data-testid="stDecoration"], [data-testid="stSidebar"], [data-testid="collapsedControl"]{display:none !important;}
.block-container{padding:14px 24px 0 24px !important; max-width:100% !important;}
@media (min-height:600px){
  html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"]{overflow:hidden !important;}
}
[data-testid="stVerticalBlock"]{gap:14px;}
.stMarkdown, [data-testid="stMarkdownContainer"]{margin-bottom:0 !important;}
[data-testid="stMarkdownContainer"] > div{margin:0;}

/* ---------- top bar ---------- */
.topbar{position:relative;display:flex;align-items:center;justify-content:space-between;height:56px;padding:0 18px;
  box-sizing:border-box;background:var(--card);border:1px solid var(--line);border-radius:16px;box-shadow:var(--shadow);overflow:hidden;}
.ecg{position:absolute;left:30%;right:30%;top:50%;transform:translateY(-50%);height:34px;opacity:.5;pointer-events:none;}
.ecg path{stroke-dasharray:900;stroke-dashoffset:900;animation:draw 4s linear infinite;}
@keyframes draw{to{stroke-dashoffset:0}}
.brand{display:flex;align-items:center;gap:12px;position:relative;}
.logo{width:34px;height:34px;border-radius:10px;background:linear-gradient(135deg,var(--accent-2),var(--accent));
  display:flex;align-items:center;justify-content:center;box-shadow:0 6px 14px -6px rgba(14,138,148,.7);}
.brand h1{font-size:15px;font-weight:700;color:var(--ink);margin:0;padding:0;letter-spacing:-.01em;line-height:1.25;}
.brand small{display:block;font-size:11.5px;color:var(--faint);}
.chips{display:flex;gap:8px;align-items:center;position:relative;}
.chip{font-size:11.5px;color:var(--muted);background:var(--bg);border:1px solid var(--line);border-radius:999px;padding:4px 10px;white-space:nowrap;}
.chip b{color:var(--ink);font-weight:600;}
.chip.ruo{background:var(--warn-bg);border-color:var(--warn-line);color:var(--warn);font-weight:500;}
.chip.live{display:flex;align-items:center;gap:6px;}
.pulse{width:7px;height:7px;border-radius:50%;background:#12B76A;box-shadow:0 0 0 0 rgba(18,183,106,.5);animation:pulse 2s infinite;}
@keyframes pulse{70%{box-shadow:0 0 0 7px rgba(18,183,106,0)}100%{box-shadow:0 0 0 0 rgba(18,183,106,0)}}

/* ---------- left panel ---------- */
div.st-key-study{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:20px 18px 16px;box-shadow:var(--shadow);
  height:var(--panel-h) !important;min-height:var(--panel-h);flex:none !important;overflow-y:auto;box-sizing:border-box;}
div.st-key-study [data-testid="stVerticalBlock"]{gap:12px;}
div.st-key-study > div:last-child{margin-top:auto;}
.sec{font-size:11px;font-weight:600;letter-spacing:.09em;text-transform:uppercase;color:var(--faint);
  display:flex;align-items:center;gap:8px;}
.sec span{color:var(--accent);}
.sec:after{content:"";flex:1;height:1px;background:var(--line);}
div.st-key-study [data-testid="stFileUploaderDropzone"]{background:var(--accent-soft);border:1.5px dashed #9FD3D3;border-radius:12px;padding:12px;}
[data-testid="stFileUploaderDropzone"] button{background:linear-gradient(135deg,var(--accent-2),var(--accent));color:#fff;border:none;border-radius:10px;font-weight:600;}
[data-testid="stFileUploaderDropzone"] button:hover{filter:brightness(1.05);color:#fff;}
[data-testid="stFileUploaderDropzoneInstructions"] span,[data-testid="stFileUploaderDropzoneInstructions"] small{font-size:12px;}
[data-testid="stWidgetLabel"] p{font-size:13px;font-weight:600;color:var(--ink);}
[data-testid="stSliderTickBar"]{display:none;}
[data-testid="stSliderThumbValue"]{font-family:inherit !important;font-size:11.5px;font-weight:600;}
.ends{display:flex;justify-content:space-between;font-size:11px;color:var(--faint);margin-top:-8px;}
.nostudy{display:flex;align-items:center;gap:12px;padding:12px;border-radius:12px;background:var(--bg);border:1px solid var(--line);}
.nostudy .ic{width:34px;height:34px;border-radius:9px;background:#fff;border:1px solid var(--line);display:flex;align-items:center;justify-content:center;}
.nostudy b{display:block;font-size:13px;color:var(--ink);font-weight:600;}
.nostudy span{font-size:11.5px;color:var(--faint);}
.guide{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;}
.g{display:flex;flex-direction:column;align-items:center;gap:6px;padding:10px 4px;border-radius:12px;background:var(--bg);
  font-size:11px;color:var(--muted);font-weight:500;text-align:center;}
.foot{display:flex;align-items:center;gap:8px;font-size:11px;color:var(--faint);}

/* ---------- cards ---------- */
.card{height:var(--panel-h);background:var(--card);border:1px solid var(--line);border-radius:16px;padding:20px;box-shadow:var(--shadow);
  display:flex;flex-direction:column;gap:18px;box-sizing:border-box;overflow-y:auto;}
.muted-h{font-size:11px;font-weight:600;letter-spacing:.09em;text-transform:uppercase;color:var(--faint);
  display:flex;align-items:center;justify-content:space-between;}
.spacer{flex:1;}
.status{display:flex;align-items:center;gap:6px;font-size:11px;font-weight:600;letter-spacing:0;text-transform:none;
  color:var(--muted);background:var(--bg);border:1px solid var(--line);border-radius:999px;padding:3px 10px;}
.status i{width:6px;height:6px;border-radius:50%;background:#F79009;}
.await{display:flex;flex-direction:column;align-items:center;gap:10px;padding:6px 0 2px;}
.await p{margin:0;font-size:12.5px;color:var(--faint);}
.rings{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;}
.rg{display:flex;flex-direction:column;align-items:center;gap:6px;font-size:11px;color:var(--muted);font-weight:500;}
.ring-wrap{position:relative;display:inline-flex;}
.ring-wrap .c{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;}
.ring-wrap .c b{font-size:14px;font-weight:700;color:var(--ink);letter-spacing:-.02em;}
.keys{display:flex;gap:14px;flex-wrap:wrap;}
.key{display:flex;align-items:center;gap:6px;font-size:12px;color:var(--muted);font-weight:500;}
.key i{width:8px;height:8px;border-radius:50%;}

/* ---------- viewer (landing + result) ---------- */
.viewer{height:var(--panel-h);border-radius:16px;display:flex;flex-direction:column;overflow:hidden;position:relative;
  background:radial-gradient(600px 400px at 50% 45%, #10303A 0, #0A161F 55%, #071017 100%);box-shadow:var(--shadow);}
.vbar{display:flex;align-items:center;justify-content:space-between;gap:12px;padding:12px 16px;position:relative;z-index:1;
  border-bottom:1px solid rgba(255,255,255,.07);font-size:12px;color:#8FA3B3;}
.vbar b{color:#E3EEF4;font-weight:500;}
.vbar .fn{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;}
.vdot{display:inline-block;width:6px;height:6px;border-radius:50%;background:var(--accent-2);margin-right:8px;box-shadow:0 0 8px var(--accent-2);}
.legend{display:flex;align-items:center;gap:8px;white-space:nowrap;font-size:11px;}
.legend i{display:block;width:90px;height:6px;border-radius:3px;
  background:linear-gradient(90deg,#00008F,#0000FF,#00FFFF,#FFFF00,#FF0000,#800000);}
.panes{flex:1;display:grid;gap:10px;padding:10px;min-height:0;}
.pane{position:relative;border-radius:10px;overflow:hidden;background:#04090D;min-height:0;}
.pane img{position:absolute;inset:0;width:100%;height:100%;object-fit:contain;}
.tag{position:absolute;top:10px;left:10px;z-index:1;font-size:10.5px;font-weight:600;letter-spacing:.08em;text-transform:uppercase;
  color:#CFE3EA;background:rgba(10,20,29,.7);border:1px solid rgba(255,255,255,.12);border-radius:6px;padding:4px 8px;}

/* landing hero = dark viewer + full-size drop target */
div.st-key-hero{position:relative !important;height:var(--panel-h);gap:0 !important;overflow:hidden;}
div.st-key-hero [data-testid="stElementContainer"], div.st-key-hero .stElementContainer, div.st-key-hero .element-container,
div.st-key-hero [data-testid="stFileUploader"], div.st-key-hero [data-testid="stFileUploader"] *:has([data-testid="stFileUploaderDropzone"]){position:static !important;}
div.st-key-hero [data-testid="stFileUploaderDropzone"]{position:absolute !important;top:45px;left:0;right:0;bottom:0;z-index:3;margin:0;
  background:transparent;border:2px dashed transparent;border-radius:0 0 16px 16px;transition:all .2s;}
div.st-key-hero [data-testid="stFileUploaderDropzone"] button{position:absolute;left:50%;bottom:14%;transform:translateX(-50%);}
div.st-key-hero [data-testid="stFileUploaderDropzone"]:hover{border-color:rgba(19,181,177,.45);background:rgba(19,181,177,.04);}
div.st-key-hero [data-testid="stFileUploaderDropzoneInstructions"]{display:none;}
div.st-key-hero [data-testid="stFileUploaderDropzone"] button{padding:10px 26px;font-size:14px;border-radius:999px;
  box-shadow:0 10px 30px -8px rgba(19,181,177,.6);}
.stage{flex:1;position:relative;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:6px;
  background-image:linear-gradient(rgba(255,255,255,.035) 1px,transparent 1px),linear-gradient(90deg,rgba(255,255,255,.035) 1px,transparent 1px);
  background-size:32px 32px;background-position:center;}
.frame{position:relative;width:min(32vh,280px);aspect-ratio:1;margin-top:-12%;}
.frame svg.lungs{width:100%;height:100%;filter:drop-shadow(0 0 14px rgba(19,181,177,.45));}
.br{position:absolute;width:22px;height:22px;border-color:var(--accent-2);border-style:solid;opacity:.9;}
.br.tl{top:-6px;left:-6px;border-width:2px 0 0 2px;border-radius:6px 0 0 0;}
.br.tr{top:-6px;right:-6px;border-width:2px 2px 0 0;border-radius:0 6px 0 0;}
.br.bl{bottom:-6px;left:-6px;border-width:0 0 2px 2px;border-radius:0 0 0 6px;}
.br.bf{bottom:-6px;right:-6px;border-width:0 2px 2px 0;border-radius:0 0 6px 0;}
.scan{position:absolute;left:-4%;right:-4%;height:2px;top:0;
  background:linear-gradient(90deg,transparent,#5FF0E6,transparent);box-shadow:0 0 18px 4px rgba(95,240,230,.35);
  animation:scan 3.2s ease-in-out infinite;}
@keyframes scan{0%{top:4%;opacity:0}10%{opacity:1}90%{opacity:1}100%{top:96%;opacity:0}}
.stage h2{margin:22px 0 0;font-size:20px;font-weight:700;color:#EAF4F6;letter-spacing:-.02em;padding:0;}
.stage p{margin:0;font-size:12.5px;color:#7F97A6;}
.fmt{position:absolute;bottom:5%;left:0;right:0;text-align:center;font-size:11px;letter-spacing:.12em;color:#56707F;text-transform:uppercase;}

/* ---------- assessment ---------- */
.verdict{display:flex;align-items:center;justify-content:space-between;border-radius:12px;padding:12px 14px;border:1px solid;}
.verdict.pos{background:var(--pos-bg);border-color:var(--pos-line);color:var(--pos);}
.verdict.neg{background:var(--neg-bg);border-color:var(--neg-line);color:var(--neg);}
.verdict .v{font-size:20px;font-weight:800;letter-spacing:-.02em;display:flex;align-items:center;gap:9px;}
.verdict .k{font-size:10.5px;font-weight:600;letter-spacing:.06em;text-transform:uppercase;opacity:.8;}
.dot{width:9px;height:9px;border-radius:50%;background:currentColor;box-shadow:0 0 0 4px rgba(255,255,255,.7);}
.big{display:flex;justify-content:center;}
.big .c b{font-size:30px;font-weight:800;}
.big .c span{font-size:11px;color:var(--faint);margin-top:2px;}
.stats{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;}
.stat{border:1px solid var(--line);border-radius:10px;padding:9px 10px;background:#FAFCFD;}
.stat span{display:block;font-size:10.5px;color:var(--faint);font-weight:500;}
.stat b{display:block;font-size:15px;font-weight:700;color:var(--ink);margin-top:2px;letter-spacing:-.01em;}
.rows{display:flex;flex-direction:column;}
.row{display:flex;justify-content:space-between;font-size:12.5px;padding:8px 0;border-bottom:1px solid var(--line);}
.row:last-child{border-bottom:none;} .row span{color:var(--faint);} .row b{color:var(--ink);font-weight:600;}
.alert{display:flex;align-items:center;gap:8px;font-size:12.5px;font-weight:500;border-radius:10px;padding:9px 12px;border:1px solid;}
.alert.warn{background:var(--warn-bg);border-color:var(--warn-line);color:var(--warn);}

/* ---------- awareness booklet ---------- */
div.st-key-learn button{justify-content:flex-start;gap:6px;padding:11px 14px;border-radius:12px;border:none;color:#fff;
  background:linear-gradient(135deg,#0B3B44,#0E8A94);box-shadow:0 10px 22px -12px rgba(14,138,148,.9);transition:transform .15s,filter .15s;}
div.st-key-learn button:hover, div.st-key-learn button:focus:not(:active){color:#fff;filter:brightness(1.08);transform:translateY(-1px);border:none;}
div.st-key-learn button p{font-size:13px;font-weight:600;}
/* Booklet popup: no panel, just the booklet floating over a blurred app.
   Selectors avoid tag names so they hold across Streamlit versions (1.45 used <div role=dialog>,
   1.5x+ wraps a <section role=dialog> in a separate white panel). */
[data-testid="stDialog"]:has(iframe){background:rgba(6,18,24,.38) !important;
  backdrop-filter:blur(10px) saturate(.9);-webkit-backdrop-filter:blur(10px) saturate(.9);}
[data-testid="stDialog"]:has(iframe) *:has(iframe){background:transparent !important;box-shadow:none !important;
  border:none !important;padding:0 !important;overflow:visible !important;}
[data-testid="stDialog"]:has(iframe) :is([role="dialog"], *:has(> [role="dialog"])){width:min(700px,96vw) !important;
  max-width:96vw !important;margin-left:auto !important;margin-right:auto !important;}
[data-testid="stDialog"]:has(iframe) [role="dialog"]{position:relative !important;}
[data-testid="stDialog"]:has(iframe) [role="dialog"] > h2,
[data-testid="stDialog"]:has(iframe) [role="dialog"] > div:first-child,
[data-testid="stDialog"]:has(iframe) [aria-label="Dismiss"]{display:none !important;}
[data-testid="stDialog"]:has(iframe) iframe{display:block;background:transparent;color-scheme:normal;}
[data-testid="stDialog"]:has(iframe) [role="dialog"] button[aria-label="Close"]{position:absolute !important;top:-6px;right:6px;
  left:auto;z-index:5;width:40px;height:40px;border-radius:50%;background:#fff !important;color:var(--ink);display:flex;
  align-items:center;justify-content:center;padding:0;margin:0;box-shadow:0 8px 20px -8px rgba(0,0,0,.45);transition:transform .2s;}
[data-testid="stDialog"]:has(iframe) [role="dialog"] button[aria-label="Close"]:hover{transform:rotate(90deg);}
/* Freeze the app's looping animations under the blur so it isn't re-blurred every frame. */
body:has([data-testid="stDialog"] iframe) [data-testid="stMain"] *:not([data-testid="stDialog"] *){animation-play-state:paused !important;}
</style>
"""

# --------------------------------------------------------------------------- #
# Graphics                                                                      #
# --------------------------------------------------------------------------- #
LOGO = ('<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="1.8" '
        'stroke-linecap="round" stroke-linejoin="round"><path d="M12 3v8M12 11l-3 3M12 11l3 3"/>'
        '<path d="M9 8C6 6 3 9 3 14c0 3 1 6 3 6 2.5 0 3.5-2 3.5-5V9"/>'
        '<path d="M15 8c3-2 6 1 6 6 0 3-1 6-3 6-2.5 0-3.5-2-3.5-5V9"/></svg>')

ECG = ('<svg class="ecg" viewBox="0 0 600 34" preserveAspectRatio="none"><path fill="none" stroke="#13B5B1" '
       'stroke-width="1.5" stroke-linejoin="round" d="M0 17H110l6-4 6 4h10l5 12 7-27 6 21 4-6h14l8-5 8 5H330'
       'l6-4 6 4h10l5 12 7-27 6 21 4-6h14l8-5 8 5H600"/></svg>')

LUNGS = """<svg class="lungs" viewBox="0 0 200 200" fill="none" stroke-linecap="round" stroke-linejoin="round">
<defs><linearGradient id="lg" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#13B5B1" stop-opacity=".28"/>
<stop offset="1" stop-color="#13B5B1" stop-opacity=".04"/></linearGradient></defs>
<g stroke="#5FE3DB" stroke-width="2">
<path fill="url(#lg)" d="M88 62C70 50 46 64 38 98C30 132 32 162 46 170C62 178 82 168 88 150Z"/>
<path fill="url(#lg)" d="M112 62C130 50 154 64 162 98C170 132 168 162 154 170C138 178 118 168 112 150Z"/>
<path d="M100 22V82M100 82Q90 88 82 98M100 82Q110 88 118 98"/></g>
<g stroke="#5FE3DB" stroke-width="1.2" opacity=".55">
<path d="M82 98Q72 108 66 124M82 98Q78 116 80 136M66 124Q58 132 54 146M66 124Q66 136 64 150"/>
<path d="M118 98Q128 108 134 124M118 98Q122 116 120 136M134 124Q142 132 146 146M134 124Q134 136 136 150"/></g>
<g stroke="#5FE3DB" stroke-width=".8" opacity=".18"><path d="M40 84Q100 62 160 84M36 112Q100 92 164 112M38 140Q100 122 162 140"/></g>
</svg>"""

ICONS = {
    "frontal": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#0E8A94" stroke-width="1.8" stroke-linecap="round"><rect x="4" y="3" width="16" height="18" rx="3"/><path d="M12 7v10M8 10h8"/></svg>',
    "frame": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#0E8A94" stroke-width="1.8" stroke-linecap="round"><path d="M4 8V5a1 1 0 0 1 1-1h3M16 4h3a1 1 0 0 1 1 1v3M20 16v3a1 1 0 0 1-1 1h-3M8 20H5a1 1 0 0 1-1-1v-3"/><circle cx="12" cy="12" r="3"/></svg>',
    "shield": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#0E8A94" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3l7 3v6c0 4-3 7.5-7 9-4-1.5-7-5-7-9V6z"/><path d="M9 12l2 2 4-4"/></svg>',
    "film": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#8A99A8" stroke-width="1.8" stroke-linecap="round"><rect x="3" y="3" width="18" height="18" rx="3"/><path d="M3 16l5-5 4 4 3-3 6 6"/></svg>',
    "info": '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#8A99A8" stroke-width="2" stroke-linecap="round"><circle cx="12" cy="12" r="9"/><path d="M12 11v5M12 8h.01"/></svg>',
    "warn": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M12 3 2 20h20z"/><path d="M12 10v4M12 17h.01"/></svg>',
}

KEYS = """<div class="keys">
<div class="key"><i style="background:var(--neg)"></i>Normal</div>
<div class="key"><i style="background:#F79009"></i>Borderline</div>
<div class="key"><i style="background:var(--pos)"></i>Pneumonia</div></div>"""


def ring(value: float, size: int, stroke: int, color: str, centre: str, tick: float | None = None) -> str:
    """SVG progress ring with an optional threshold tick."""
    r = (size - stroke) / 2
    circ = 2 * math.pi * r
    v = min(max(value, 0.0), 1.0)
    tick_svg = ""
    if tick is not None:
        a = math.radians(tick * 360 - 90)
        c = size / 2
        r1, r2 = r - stroke * 0.9, r + stroke * 0.9
        tick_svg = (f'<line x1="{c + r1 * math.cos(a):.1f}" y1="{c + r1 * math.sin(a):.1f}" '
                    f'x2="{c + r2 * math.cos(a):.1f}" y2="{c + r2 * math.sin(a):.1f}" '
                    f'stroke="#0D2536" stroke-width="2.5" stroke-linecap="round"/>')
    return (f'<div class="ring-wrap"><svg width="{size}" height="{size}">'
            f'<circle cx="{size / 2}" cy="{size / 2}" r="{r}" fill="none" stroke="#EDF1F4" stroke-width="{stroke}"/>'
            + (f'<circle cx="{size / 2}" cy="{size / 2}" r="{r}" fill="none" stroke="{color}" stroke-width="{stroke}" '
               f'stroke-linecap="round" stroke-dasharray="{v * circ:.1f} {circ:.1f}" '
               f'transform="rotate(-90 {size / 2} {size / 2})"/>' if v > 0 else "")
            + f'{tick_svg}</svg>'
            f'<div class="c">{centre}</div></div>')


def h(s: str) -> str:
    """Flatten an HTML snippet to one line so markdown never treats it as code."""
    return " ".join(line.strip() for line in s.splitlines() if line.strip())


def show(s: str) -> None:
    st.markdown(h(s), unsafe_allow_html=True)


def to_data_uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def cam_on_full(film: Image.Image, cam: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Project the 224px Grad-CAM back onto the full film.

    The model only sees a centre square crop (eval_transform), so the heat map
    is placed over that square and everything outside it is dimmed.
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


@st.dialog("Pneumonia awareness", width="large")
def brochure():
    components.html(BROCHURE.read_text(encoding="utf-8"), height=600, scrolling=False)


def uploader():
    # Same key + args in both places, so the upload survives moving the widget
    # from the landing viewer into the Study panel.
    return st.file_uploader("Chest X-ray", type=["jpg", "jpeg", "png", "bmp"], key="films",
                            accept_multiple_files=True, label_visibility="collapsed")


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
has_files = bool(st.session_state.get("films"))

show(f"""<div class="topbar">{ECG}
<div class="brand"><div class="logo">{LOGO}</div>
<div><h1>Pneumonia X-ray Screening</h1><small>Chest radiograph AI triage</small></div></div>
<div class="chips"><span class="chip live"><span class="pulse"></span>Model ready</span>
<span class="chip">{arch} · <b>{device.type.upper()}</b></span>
<span class="chip ruo">Research use only</span></div></div>""")

left, centre, right = st.columns([1, 2.35, 1.15], gap="medium")

# --------------------------------------------------------------------------- #
# Study panel                                                                   #
# --------------------------------------------------------------------------- #
current = None
with left:
    with st.container(key="study"):
        show('<div class="sec"><span>01</span>Study</div>')
        if has_files:
            files = uploader()
            if files and len(files) > 1:
                names = [f.name for f in files]
                pick = st.selectbox("Viewing case", range(len(files)),
                                    format_func=lambda i: f"{i + 1}/{len(files)} · {names[i]}")
                current = files[pick]
            elif files:
                current = files[0]
        else:
            show(f"""<div class="nostudy"><div class="ic">{ICONS['film']}</div>
            <div><b>No study loaded</b><span>Drop a film on the viewer</span></div></div>""")

        show('<div class="sec"><span>02</span>Settings</div>')
        thr = st.slider("Decision threshold", 0.01, 0.99, min(max(default_thr, 0.01), 0.99), 0.005,
                        format="%.3f",
                        help="Lower = catches more pneumonia, more false alarms. "
                             "Higher = fewer false alarms, more missed cases.")
        show('<div class="ends"><span>← More sensitive</span><span>More specific →</span></div>')
        show_cam = st.toggle("Grad-CAM heat map", value=True)

        show(f"""<div><div class="sec" style="margin-bottom:12px"><span>03</span>Image guide</div>
        <div class="guide"><div class="g">{ICONS['frontal']}PA / AP</div>
        <div class="g">{ICONS['frame']}Full chest</div>
        <div class="g">{ICONS['shield']}De-identified</div></div></div>""")

        show('<div class="sec"><span>04</span>Learn</div>')
        if st.button("Pneumonia awareness booklet", key="learn", icon=":material/menu_book:",
                     use_container_width=True):
            brochure()
        show(f'<div class="foot">{ICONS["info"]}Not for diagnostic use</div>')

# --------------------------------------------------------------------------- #
# Landing                                                                       #
# --------------------------------------------------------------------------- #
if current is None:
    with centre:
        with st.container(key="hero"):
            show(f"""<div class="viewer">
            <div class="vbar"><div><span class="vdot"></span><b>Viewer</b></div><div>No study</div></div>
            <div class="stage">
            <div class="frame"><span class="br tl"></span><span class="br tr"></span><span class="br bl"></span>
            <span class="br bf"></span>{LUNGS}<div class="scan"></div></div>
            <h2>Drop a chest X-ray</h2><p>or browse to begin screening</p>
            <div class="fmt">JPG · PNG · BMP</div></div></div>""")
            if not has_files:
                uploader()
    with right:
        rings = ""
        if vm:
            rings = '<div class="rings">' + "".join(
                f'<div class="rg">{ring(val, 64, 6, "var(--accent)", f"<b>{txt}</b>")}{name}</div>'
                for name, val, txt in [
                    ("AUC", vm.get("auc", 0), f'{vm.get("auc", 0):.3f}'),
                    ("Sensitivity", vm.get("sensitivity", 0), f'{vm.get("sensitivity", 0):.0%}'),
                    ("Specificity", vm.get("specificity", 0), f'{vm.get("specificity", 0):.0%}'),
                ]) + "</div>"
        idle = ring(0, 150, 12, "var(--accent)",
                    '<b style="font-size:26px;color:#C3CDD6">—</b><span style="font-size:11px;color:#8A99A8">probability</span>',
                    tick=default_thr)
        show(f"""<div class="card">
        <div class="muted-h">Assessment<span class="status"><i></i>Awaiting</span></div>
        <div class="await">{idle}<p>Threshold {default_thr:.3f}</p></div>
        <div class="spacer"></div>
        <div class="muted-h">Validation performance</div>{rings}
        <div class="muted-h" style="margin-top:4px">Result key</div>{KEYS}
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
    show(f"""<div class="viewer">
    <div class="vbar"><div class="fn"><span class="vdot"></span><b>{fname}</b> · {w}×{hgt}</div>{legend}</div>
    <div class="panes" style="grid-template-columns:{'1fr 1fr' if show_cam else '1fr'}">{''.join(panes)}</div>
    </div>""")

with right:
    cls, label = ("pos", "Pneumonia") if pneumonia else ("neg", "Normal")
    color = "var(--pos)" if pneumonia else "var(--neg)"
    gauge = ring(prob, 168, 13, color,
                 f'<b>{fmt_prob(prob)}</b><span>pneumonia probability</span>', tick=thr)
    alert = (f'<div class="alert warn">{ICONS["warn"]}Borderline — review clinically</div>'
             if borderline else "")
    show(f"""<div class="card">
    <div class="muted-h">Assessment<span class="status"><i style="background:{color}"></i>Complete</span></div>
    <div class="verdict {cls}"><div class="v"><span class="dot"></span>{label}</div>
    <div class="k">{"Above" if pneumonia else "Below"} threshold</div></div>
    <div class="big">{gauge}</div>
    <div class="stats">
    <div class="stat"><span>Margin</span><b>{margin:.1%}</b></div>
    <div class="stat"><span>Confidence</span><b>{"Low" if borderline else "Clear"}</b></div>
    <div class="stat"><span>Threshold</span><b>{thr:.3f}</b></div>
    </div>
    {alert}
    <div class="spacer"></div>
    <div class="muted-h">Case</div>
    <div class="rows"><div class="row"><span>Resolution</span><b>{w} × {hgt}</b></div>
    <div class="row"><span>Model</span><b>{arch} · {device.type.upper()}</b></div>
    <div class="row"><span>Heat map</span><b>{"On" if show_cam else "Off"}</b></div></div>
    <div class="muted-h">Result key</div>{KEYS}
    </div>""")
