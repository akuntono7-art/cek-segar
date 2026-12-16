# ==============================================================================
# [BAGIAN 1] KONFIGURASI HALAMAN, PATH MODEL & STYLING UI (CSS)
# ==============================================================================
import base64
import csv
import html
import io
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps, UnidentifiedImageError
from scipy import ndimage
import streamlit as st
from tensorflow import keras

from label import NAMA, simpulkan

FOLDER = Path(__file__).parent / "model"
UKURAN = 224

try:
  _KELAS_JSON = json.loads((FOLDER / "kelas.json").read_text(encoding="utf-8"))
  JENIS_DATASET = sorted(
      {
          NAMA.get(k.split("__")[0].lower(), k.split("__")[0])
          for k in _KELAS_JSON
      }
  )
except Exception:
  JENIS_DATASET = sorted(set(NAMA.values()))

st.set_page_config(
    page_title="Cek Segar — Smart Produce Inspector & DIP Lab",
    page_icon="🌿",
    layout="wide",
)


def _html_bersih(teks: str) -> str:
  """Menghapus indentasi awal tiap baris agar parser Markdown Streamlit tidak mengubah HTML menjadi blok kode."""
  return "\n".join(
      baris.strip() for baris in teks.splitlines() if baris.strip()
  )


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:ital,opsz,wght@0,9..144,400..700;1,9..144,400&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
    --paper: #F7F5EE; --cream: #EFECE2; --surface: #FCFBF7;
    --forest: #163020; --moss: #2D5A3F; --brand-2: #2E6F40;
    --citrus: #D97706; --clay: #C84B31; --ink: #1A241E;
    --muted: #5C665F; --line: #DCD7C9; --line-strong: rgba(24, 26, 23, 0.2);
    --font-serif: 'Fraunces', Georgia, serif;
    --font-sans: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    --font-mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
}

.stApp { background: var(--paper) !important; color: var(--ink) !important; font-family: var(--font-sans) !important; -webkit-font-smoothing: antialiased; overflow-x: hidden; }
.stApp *, .stApp *::before, .stApp *::after { box-sizing: border-box; }
.stApp p, .stApp label, .stApp li, .stApp input, .stApp button, .stApp select, .stApp textarea { font-family: var(--font-sans); }
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"], #MainMenu, footer { display: none; visibility: hidden; }
.block-container { max-width: 1280px; padding: 0.75rem 1.5rem 3.5rem !important; }

@keyframes botaniqShimmer { 0% { background-position: -200% 0; } 100% { background-position: 200% 0; } }
@keyframes laserScan { 0% { top: 8%; opacity: 0.35; } 50% { top: 88%; opacity: 0.95; } 100% { top: 8%; opacity: 0.35; } }
.skel { background: linear-gradient(90deg, rgba(239,236,226,0.85) 20%, rgba(252,251,247,0.98) 50%, rgba(239,236,226,0.85) 80%); background-size: 200% 100%; animation: botaniqShimmer 1.45s ease-in-out infinite; border-radius: 10px; border: 1px solid rgba(24,26,23,0.06); }
.skel-viewport { position: relative; aspect-ratio: 4/3; border-radius: 18px; overflow: hidden; border: 1.5px solid rgba(45,90,63,0.25); margin-bottom: 0.9rem; }
.skel-laser { position: absolute; left: 14px; right: 14px; height: 2px; background: linear-gradient(90deg, transparent, #2D5A3F, #D97706, #2D5A3F, transparent); box-shadow: 0 0 12px rgba(45,90,63,0.65); animation: laserScan 2s ease-in-out infinite; }

.botaniq-nav { position: sticky; top: 0; z-index: 40; background: rgba(247,245,238,0.94); backdrop-filter: blur(12px); -webkit-backdrop-filter: blur(12px); border-bottom: 1px solid var(--line); padding: 0.8rem 0.25rem; margin-bottom: 1.35rem; display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 0.75rem 1rem; }
.nav-brand { display: flex; align-items: center; gap: 0.7rem; min-width: 0; }
.nav-logo { width: 38px; height: 38px; border-radius: 12px; background: var(--forest); color: var(--paper); display: grid; place-items: center; flex-shrink: 0; box-shadow: 0 2px 8px rgba(22,48,32,0.16); }
.nav-title { font-family: var(--font-serif) !important; font-weight: 600; font-size: 1.32rem; letter-spacing: -0.02em; color: var(--forest); }
.nav-sub { font-family: var(--font-mono) !important; font-size: 0.7rem; color: var(--muted); border-left: 1px solid var(--line-strong); padding-left: 0.7rem; margin-left: 0.3rem; }
.nav-pills { display: flex; align-items: center; flex-wrap: wrap; gap: 0.45rem; }
.engine-pill { display: inline-flex; align-items: center; gap: 0.48rem; padding: 0.4rem 0.9rem; border-radius: 999px; background: var(--cream); border: 1px solid var(--line); font-family: var(--font-mono) !important; font-size: 0.71rem; color: var(--forest); font-weight: 500; white-space: nowrap; }
.pulse-dot { width: 8px; height: 8px; border-radius: 50%; background: #059669; display: inline-block; flex-shrink: 0; box-shadow: 0 0 0 3px rgba(5,150,105,0.18); }

.editorial-hero { display: grid; grid-template-columns: minmax(0, 1.55fr) minmax(0, 1fr); gap: 1.75rem; align-items: end; padding: 1.45rem 1.65rem 1.65rem; margin-bottom: 1.35rem; background: var(--cream); border: 1px solid var(--line); border-radius: 24px; box-shadow: 0 1px 3px rgba(22,48,32,0.04); }
.hero-chip { display: inline-flex; align-items: center; gap: 0.45rem; padding: 0.38rem 0.9rem; border-radius: 999px; background: var(--paper); border: 1px solid var(--line); font-size: 0.73rem; font-weight: 500; color: var(--forest); margin-bottom: 0.95rem; max-width: 100%; flex-wrap: wrap; line-height: 1.35; }
.hero-chip svg { color: var(--citrus); flex-shrink: 0; }
.editorial-hero h1 { font-family: var(--font-serif) !important; font-size: clamp(1.75rem, 3.4vw, 3.05rem); font-weight: 500; letter-spacing: -0.025em; line-height: 1.1; color: var(--forest); margin: 0; }
.editorial-hero h1 .italic-moss { font-style: italic; font-weight: 400; color: var(--moss); }
.editorial-desc { font-size: 0.92rem; line-height: 1.65; color: var(--muted); margin: 0 0 0.2rem; }

.st-key-left_lab_card { background: var(--cream) !important; border: 1px solid var(--line) !important; border-radius: 24px !important; padding: 1.35rem 1.4rem 1.5rem !important; overflow: hidden; box-shadow: 0 1px 4px rgba(22,48,32,0.04); }
.st-key-right_report_card { background: var(--paper) !important; border: 1px solid var(--line) !important; border-radius: 24px !important; padding: 1.55rem 1.65rem !important; overflow: hidden; box-shadow: 0 1px 4px rgba(22,48,32,0.04); }

.vp-header { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 0.5rem 0.65rem; margin-bottom: 0.85rem; }
.vp-label { font-family: var(--font-mono) !important; font-size: 0.71rem; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); display: inline-flex; align-items: center; gap: 0.42rem; }
.vp-badge { font-family: var(--font-mono) !important; font-size: 0.7rem; padding: 0.26rem 0.78rem; border-radius: 999px; background: var(--paper); border: 1px solid var(--line); color: var(--ink); white-space: nowrap; }

.viewport-frame { position: relative; width: 100%; border-radius: 18px; overflow: hidden; background: rgba(24,26,23,0.04); border: 1.5px dashed rgba(24,26,23,0.24); margin-bottom: 0.95rem; transition: border-color 0.25s ease; }
.viewport-frame:hover { border-color: var(--brand-2); }
.viewport-frame img { width: 100%; max-height: 360px; object-fit: cover; display: block; transition: transform 0.35s cubic-bezier(0.22, 1, 0.36, 1); }
.viewport-empty { aspect-ratio: 4/3; min-height: 275px; display: flex; flex-direction: column; align-items: center; justify-content: center; text-align: center; padding: 3.1rem 1.5rem; background: radial-gradient(circle at 50% 42%, rgba(45,90,63,0.08), transparent 72%); }
.viewport-empty-icon { width: 52px; height: 52px; border-radius: 15px; background: var(--forest); color: var(--paper); display: grid; place-items: center; margin-bottom: 0.8rem; box-shadow: 0 4px 12px rgba(22,48,32,0.16); }
.viewport-empty h4 { font-family: var(--font-serif) !important; font-size: 1.15rem; font-weight: 500; color: var(--forest); margin: 0 0 0.35rem; }
.viewport-empty p { font-size: 0.8rem; color: var(--muted); max-width: 30ch; margin: 0; line-height: 1.5; }
.reticle-overlay { position: absolute; inset: 12px; pointer-events: none; border: 1px solid rgba(247,245,238,0.45); border-radius: 12px; display: flex; flex-direction: column; justify-content: space-between; padding: 10px; }
.reticle-row { display: flex; justify-content: space-between; align-items: flex-start; gap: 0.4rem; }
.reticle-row.bottom { align-items: flex-end; }
.corner-tl { width: 14px; height: 14px; border-top: 2px solid rgba(247,245,238,0.9); border-left: 2px solid rgba(247,245,238,0.9); border-top-left-radius: 4px; flex-shrink: 0; }
.corner-tr { width: 14px; height: 14px; border-top: 2px solid rgba(247,245,238,0.9); border-right: 2px solid rgba(247,245,238,0.9); border-top-right-radius: 4px; flex-shrink: 0; }
.corner-bl { width: 14px; height: 14px; border-bottom: 2px solid rgba(247,245,238,0.9); border-left: 2px solid rgba(247,245,238,0.9); border-bottom-left-radius: 4px; flex-shrink: 0; }
.corner-br { width: 14px; height: 14px; border-bottom: 2px solid rgba(247,245,238,0.9); border-right: 2px solid rgba(247,245,238,0.9); border-bottom-right-radius: 4px; flex-shrink: 0; }
.reticle-pill { font-family: var(--font-mono) !important; font-size: 0.62rem; background: rgba(24,26,23,0.8); color: var(--paper); padding: 0.25rem 0.65rem; border-radius: 7px; backdrop-filter: blur(4px); text-align: center; }
.reticle-hint { font-family: var(--font-mono) !important; font-size: 0.62rem; background: rgba(24,26,23,0.58); color: var(--paper); padding: 0.22rem 0.6rem; border-radius: 7px; }

.info-guide-box { background: var(--paper); border: 1px solid var(--line); border-left: 3.5px solid var(--moss); border-radius: 13px; padding: 0.72rem 0.9rem; margin: 0.45rem 0 0.75rem; }
.info-guide-head { display: flex; justify-content: space-between; align-items: center; gap: 0.4rem; margin-bottom: 0.25rem; }
.info-guide-title { font-family: var(--font-mono) !important; font-size: 0.69rem; font-weight: 700; color: var(--forest); text-transform: uppercase; letter-spacing: 0.03em; }
.info-guide-tag { font-family: var(--font-mono) !important; font-size: 0.62rem; padding: 0.12rem 0.5rem; border-radius: 999px; background: var(--cream); border: 1px solid var(--line); color: var(--muted); }
.info-guide-text { font-size: 0.74rem; line-height: 1.5; color: var(--ink); margin: 0; }
.info-guide-use { font-size: 0.71rem; line-height: 1.45; color: var(--muted); margin-top: 0.25rem; display: block; }

.kernel-panel, .bento-box, .tele-card, .hist-box, .rec-box, .arch-card, .contoh-card, [data-testid="stMetric"] { transition: transform 0.26s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.26s ease, background-color 0.26s ease !important; }
.kernel-panel:hover, .bento-box:hover, .tele-card:hover, .hist-box:hover, .arch-card:hover, .contoh-card:hover, [data-testid="stMetric"]:hover { transform: translateY(-3px); border-color: var(--brand-2) !important; background-color: var(--surface) !important; }
.kernel-panel { background: var(--paper); border: 1px solid var(--line); border-radius: 16px; padding: 0.95rem 1.05rem; margin-top: 0.65rem; margin-bottom: 0.65rem; overflow: hidden; }
.kernel-head { display: flex; justify-content: space-between; align-items: center; gap: 0.5rem; margin-bottom: 0.65rem; }
.kernel-head-title { font-family: var(--font-mono) !important; font-size: 0.68rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em; color: var(--forest); }
.kernel-head-dim { font-family: var(--font-mono) !important; font-size: 0.66rem; padding: 0.15rem 0.55rem; border-radius: 999px; background: var(--cream); border: 1px solid var(--line); color: var(--muted); white-space: nowrap; }
.kernel-body { display: flex; align-items: flex-start; gap: 0.85rem; }
.kernel-matrix-box { font-family: var(--font-mono) !important; font-size: 0.64rem; line-height: 1.4; background: var(--cream); border: 1px solid var(--line); color: var(--forest); padding: 0.55rem 0.7rem; border-radius: 10px; white-space: pre; flex-shrink: 0; }
.kernel-desc-title { font-size: 0.76rem; font-weight: 600; color: var(--ink); margin-bottom: 0.22rem; }
.kernel-desc-text { font-size: 0.72rem; line-height: 1.48; color: var(--muted); }

.st-key-left_lab_card [data-testid="stWidgetLabel"] p { font-family: var(--font-mono) !important; font-size: 0.7rem !important; text-transform: uppercase; letter-spacing: 0.04em; color: var(--forest) !important; font-weight: 600 !important; margin-bottom: 0.35rem !important; }
[data-testid="stButtonGroup"] { gap: 0.45rem !important; flex-wrap: wrap !important; }
[data-testid="stButtonGroup"] button { border-radius: 12px !important; border: 1px solid var(--line) !important; background: var(--paper) !important; color: var(--ink) !important; font-size: 0.77rem !important; font-weight: 500 !important; padding: 0.46rem 0.9rem !important; margin: 0 !important; }
[data-testid="stButtonGroup"] button p { margin: 0 !important; padding: 0 0.1rem !important; line-height: 1.3 !important; }
[data-testid="stButtonGroup"] button:hover { background: var(--surface) !important; border-color: var(--brand-2) !important; }
[data-testid="stButtonGroup"] button[aria-checked="true"],
[data-testid="stButtonGroup"] button[aria-pressed="true"],
[data-testid="stButtonGroup"] button[data-selected] { background: var(--forest) !important; color: #FFFFFF !important; border-color: var(--forest) !important; }
[data-testid="stButtonGroup"] button[aria-checked="true"] p,
[data-testid="stButtonGroup"] button[aria-pressed="true"] p,
[data-testid="stButtonGroup"] button[data-selected] p { color: #FFFFFF !important; }

[data-testid="stFileUploaderDropzone"] { background: #F3F1E9 !important; border: 1.5px dashed var(--line) !important; border-radius: 16px !important; padding: 0.95rem !important; }
.stButton button, [data-testid="stBaseButton-primary"], [data-testid="stFileUploaderDropzone"] button, [data-testid="stDownloadButton"] button, [data-testid="stCameraInput"] button { background: var(--forest) !important; color: #FFFFFF !important; border: 1px solid var(--forest) !important; border-radius: 12px !important; font-size: 0.78rem !important; font-weight: 600 !important; padding: 0.52rem 1.15rem !important; }
.stButton button p, [data-testid="stFileUploaderDropzone"] button p, [data-testid="stDownloadButton"] button p, [data-testid="stCameraInput"] button p { color: #FFFFFF !important; margin: 0 !important; }

[data-testid="stExpander"] details { background: var(--paper) !important; border: 1px solid var(--line) !important; border-radius: 13px !important; padding: 0.15rem 0.35rem !important; margin-bottom: 0.5rem !important; }
[data-testid="stExpander"] summary { font-size: 0.76rem !important; font-weight: 600 !important; color: var(--forest) !important; padding: 0.42rem 0.55rem !important; }

.report-top { display: flex; flex-wrap: wrap; align-items: flex-start; justify-content: space-between; gap: 1rem; padding-bottom: 1.25rem; border-bottom: 1px solid var(--line); }
.report-category { font-family: var(--font-mono) !important; font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); margin-bottom: 0.35rem; }
.report-title { font-family: var(--font-serif) !important; font-size: clamp(1.75rem, 2.6vw, 2.35rem); font-weight: 600; color: var(--forest); letter-spacing: -0.02em; line-height: 1.12; margin: 0; }
.status-pill { padding: 0.6rem 1.05rem; border-radius: 16px; display: inline-flex; align-items: center; gap: 0.65rem; flex-shrink: 0; }
.status-fresh { background: #E4EFE6; border: 1px solid #C9DECF; color: #2E6F40; }
.status-warn { background: #F4E4DA; border: 1px solid #E8CDB8; color: #9A4A24; }
.status-rotten { background: #F4E4DA; border: 1px solid #E8CDB8; color: #C85A32; }
.status-dot { width: 9px; height: 9px; border-radius: 50%; flex-shrink: 0; }
.dot-fresh { background: #059669; }
.dot-warn { background: var(--citrus); }
.dot-rotten { background: var(--clay); }
.status-label { display: block; font-size: 0.74rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.03em; }
.status-conf { display: block; font-family: var(--font-mono) !important; font-size: 0.67rem; opacity: 0.85; }

.bento-metrics { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 0.85rem; padding: 1.25rem 0; border-bottom: 1px solid var(--line); }
.bento-box { background: var(--cream); border: 1px solid var(--line); border-radius: 16px; padding: 1rem 1.1rem; overflow: hidden; }
.bento-box-label { font-size: 0.74rem; font-weight: 500; color: var(--muted); margin-bottom: 0.45rem; }
.bento-box-val { font-family: var(--font-serif) !important; font-size: 1.7rem; font-weight: 600; color: var(--forest); line-height: 1.15; word-break: break-word; }
.bento-box-val small { font-family: var(--font-mono) !important; font-size: 0.74rem; font-weight: 400; color: var(--muted); }
.bento-box-sub { font-size: 0.72rem; color: var(--muted); margin-top: 0.42rem; line-height: 1.38; }
.progress-track { width: 100%; height: 6px; background: rgba(24,26,23,0.1); border-radius: 999px; overflow: hidden; margin-top: 0.65rem; }
.progress-fill { height: 100%; background: var(--forest); border-radius: 999px; }

.telemetry-section { padding: 1.2rem 0; border-bottom: 1px solid var(--line); }
.telemetry-head { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 0.4rem; margin-bottom: 0.75rem; }
.telemetry-title { font-family: var(--font-mono) !important; font-size: 0.72rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em; color: var(--ink); }
.telemetry-res { font-family: var(--font-mono) !important; font-size: 0.68rem; color: var(--muted); }
.telemetry-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 0.75rem; }
.tele-card { background: #F3F1E9; border: 1px solid var(--line); border-radius: 14px; padding: 0.78rem 0.85rem; overflow: hidden; }
.tele-code { font-family: var(--font-mono) !important; font-size: 0.61rem; text-transform: uppercase; color: var(--muted); display: block; }
.tele-val { font-family: var(--font-mono) !important; font-size: 0.8rem; font-weight: 600; color: var(--forest); margin-top: 0.28rem; display: block; word-break: break-word; }
.tele-note { font-size: 0.69rem; color: var(--muted); margin-top: 0.18rem; display: block; line-height: 1.35; }
.hist-box { margin-top: 0.8rem; background: var(--cream); border: 1px solid var(--line); border-radius: 14px; padding: 0.8rem 0.9rem; overflow: hidden; }
.hist-head { display: flex; flex-wrap: wrap; justify-content: space-between; gap: 0.4rem; font-family: var(--font-mono) !important; font-size: 0.67rem; color: var(--muted); margin-bottom: 0.45rem; }

.param-section { padding: 1.2rem 0; }
.param-head { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 0.4rem; margin-bottom: 0.85rem; }
.param-head h4 { font-family: var(--font-mono) !important; font-size: 0.74rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em; color: var(--ink); margin: 0; }
.param-row { margin-bottom: 0.8rem; }
.param-top { display: flex; justify-content: space-between; gap: 0.5rem; font-size: 0.76rem; margin-bottom: 0.28rem; }
.param-top span:first-child { font-weight: 500; color: var(--ink); }
.param-top span:last-child { font-family: var(--font-mono) !important; font-weight: 600; color: var(--forest); flex-shrink: 0; }
.param-bar { width: 100%; height: 7px; background: rgba(24,26,23,0.09); border-radius: 999px; overflow: hidden; }
.param-fill { height: 100%; background: var(--moss); border-radius: 999px; }
.param-note { font-size: 0.7rem; color: var(--muted); margin-top: 0.22rem; display: block; line-height: 1.4; }

.rec-box { background: #163020 !important; color: #F7F5EE !important; border: 1px solid #2E6F40 !important; border-radius: 18px !important; padding: 1.25rem 1.4rem; display: flex; gap: 1rem; align-items: flex-start; margin-top: 0.45rem; }
.rec-box .rec-icon { width: 38px; height: 38px; border-radius: 11px; background: #F4E4DA !important; color: #C85A32 !important; border: 1px solid #DCD7C9 !important; display: grid; place-items: center; flex-shrink: 0; }
.rec-box .rec-title { font-family: var(--font-serif) !important; font-size: 1.05rem; font-weight: 700 !important; color: #F7F5EE !important; margin: 0 0 0.32rem; }
.rec-box .rec-text { font-size: 0.82rem; line-height: 1.58; color: #EFECE2 !important; margin: 0; }
.rec-box .rec-top3 { margin-top: 0.65rem; padding-top: 0.58rem; border-top: 1px solid rgba(247,245,238,0.25) !important; font-family: var(--font-mono) !important; font-size: 0.69rem; line-height: 1.45; color: #EFECE2 !important; }
.warn-banner { background: #F4E4DA; border: 1px solid #E8CDB8; color: #78350F; border-radius: 14px; padding: 0.78rem 1rem; font-size: 0.78rem; line-height: 1.45; margin-bottom: 1rem; }

.arch-section { margin-top: 2.6rem; padding-top: 2.2rem; border-top: 1px solid var(--line); }
.arch-kicker { font-family: var(--font-mono) !important; font-size: 0.71rem; text-transform: uppercase; letter-spacing: 0.1em; color: var(--citrus); display: block; margin-bottom: 0.35rem; }
.arch-title { font-family: var(--font-serif) !important; font-size: clamp(1.55rem, 2.5vw, 2.15rem); font-weight: 500; color: var(--forest); margin: 0 0 1.35rem; max-width: 28ch; line-height: 1.15; }
.arch-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 1rem; }
.arch-card { background: #F3F1E9; border: 1px solid var(--line); border-radius: 20px; padding: 1.35rem; overflow: hidden; }
.arch-badge { display: inline-flex; align-items: center; justify-content: center; padding: 0.34rem 0.72rem; border-radius: 10px; font-family: var(--font-mono) !important; font-size: 0.7rem; font-weight: 600; margin-bottom: 0.85rem; }
.arch-card h4 { font-family: var(--font-serif) !important; font-size: 1.05rem; font-weight: 500; color: var(--forest); margin: 0 0 0.45rem; }
.arch-card p { font-size: 0.77rem; line-height: 1.55; color: var(--muted); margin: 0; }

.contoh-section { margin-top: 2.4rem; padding-top: 2rem; border-top: 1px solid var(--line); }
.contoh-header { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end; gap: 1rem; margin-bottom: 1.25rem; }
.contoh-header h3 { font-family: var(--font-serif) !important; font-size: 1.65rem; font-weight: 500; color: var(--forest); margin: 0.25rem 0 0; }
.contoh-split { display: grid; grid-template-columns: 1fr 1fr; gap: 1.1rem; }
.contoh-col { background: var(--cream); border: 1px solid var(--line); border-radius: 22px; padding: 1.25rem; }
.contoh-col h4 { font-family: var(--font-serif) !important; font-size: 1.05rem; font-weight: 600; margin: 0 0 0.9rem; }
.contoh-col-segar h4 { color: var(--forest); }
.contoh-col-busuk h4 { color: var(--clay); }
.contoh-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(145px, 1fr)); gap: 0.85rem; }
.contoh-card { background: #F3F1E9; border: 1px solid var(--line); border-radius: 14px; padding: 0.65rem; overflow: hidden; }
.contoh-card img { width: 100%; aspect-ratio: 1/1; object-fit: cover; border-radius: 10px; display: block; }
.contoh-nama { font-weight: 600; font-size: 0.8rem; color: var(--ink); margin: 0.5rem 0.1rem 0.3rem; }
.contoh-tag { display: inline-block; font-family: var(--font-mono) !important; font-size: 0.63rem; padding: 0.2rem 0.55rem; border-radius: 999px; }
.tag-segar { background: #E4EFE6; color: #2E6F40; }
.tag-busuk { background: #F4E4DA; color: #C85A32; }

[data-testid="stTabs"] [role="tablist"], [data-testid="stTabs"] [data-baseweb="tab-list"] { background: var(--cream) !important; border: 1px solid var(--line) !important; border-radius: 16px !important; padding: 0.45rem !important; gap: 0.5rem !important; flex-wrap: wrap !important; }
[data-testid="stTabs"] [data-testid="stTab"], [data-testid="stTabs"] button[role="tab"] { height: auto !important; min-height: 40px !important; padding: 0.55rem 1.2rem !important; margin: 0 !important; border-radius: 11px !important; border: 1px solid var(--line) !important; background: var(--paper) !important; color: var(--muted) !important; font-size: 0.8rem !important; font-weight: 600 !important; white-space: nowrap !important; }
[data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"], [data-testid="stTabs"] button[role="tab"][aria-selected="true"] { background: var(--forest) !important; color: #FFFFFF !important; border-color: var(--forest) !important; }
[data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"] p, [data-testid="stTabs"] button[role="tab"][aria-selected="true"] p { color: #FFFFFF !important; }
[data-testid="stTabs"] [data-baseweb="tab-highlight"], [data-testid="stTabs"] .react-aria-SelectionIndicator { display: none !important; }
[data-testid="stTabs"] > div > div[role="tablist"] { border-bottom: none !important; }
[data-testid="stTabs"] [data-baseweb="tab-panel"] { padding-top: 1.15rem !important; }

[data-testid="stMetric"] { background: var(--cream) !important; border: 1px solid var(--line) !important; border-radius: 16px !important; padding: 0.95rem 1.1rem !important; }
[data-testid="stMetricValue"] { font-family: var(--font-serif) !important; color: var(--forest) !important; }

.botaniq-footer { margin-top: 2.6rem; padding-top: 1.35rem; border-top: 1px solid var(--line); display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 0.75rem; font-size: 0.75rem; color: var(--muted); }
.botaniq-footer strong { font-family: var(--font-serif) !important; font-size: 0.98rem; color: var(--forest); }

@media (max-width: 960px) {
  .block-container { padding: 0.6rem 1rem 2.5rem !important; }
  .editorial-hero { grid-template-columns: 1fr; gap: 0.95rem; padding: 1.2rem 1.25rem 1.35rem; border-radius: 20px; }
  .telemetry-grid, .arch-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .contoh-split { grid-template-columns: 1fr; }
  .st-key-left_lab_card, .st-key-right_report_card { padding: 1.15rem 1.15rem 1.3rem !important; border-radius: 20px !important; }
}
@media (max-width: 640px) {
  .block-container { padding: 0.45rem 0.72rem 2.25rem !important; }
  .botaniq-nav { padding: 0.65rem 0.1rem; margin-bottom: 1rem; gap: 0.55rem; }
  .nav-title { font-size: 1.16rem; }
  .nav-sub { display: none; }
  .engine-pill { font-size: 0.64rem; padding: 0.34rem 0.72rem; }
  .editorial-hero { padding: 1rem 1rem 1.15rem; margin-bottom: 1rem; border-radius: 18px; }
  .editorial-hero h1 { font-size: 1.55rem; line-height: 1.15; }
  .editorial-desc { font-size: 0.83rem; line-height: 1.55; }
  .hero-chip { font-size: 0.66rem; padding: 0.32rem 0.72rem; margin-bottom: 0.75rem; }
  .st-key-left_lab_card, .st-key-right_report_card { padding: 1rem 0.95rem 1.15rem !important; border-radius: 18px !important; }
  .viewport-empty { min-height: 255px; padding: 3rem 1rem; }
  .viewport-empty h4 { font-size: 1.05rem; }
  .viewport-empty p { font-size: 0.76rem; }
  .reticle-overlay { inset: 8px; padding: 8px; }
  .reticle-pill, .reticle-hint { font-size: 0.58rem; padding: 0.2rem 0.52rem; }
  [data-testid="stButtonGroup"] button { font-size: 0.74rem !important; padding: 0.48rem 0.78rem !important; min-height: 38px !important; }
  .bento-metrics { grid-template-columns: 1fr; gap: 0.65rem; padding: 1rem 0; }
  .bento-box { padding: 0.85rem 0.95rem; }
  .bento-box-val { font-size: 1.48rem; }
  .telemetry-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 0.6rem; }
  .tele-card { padding: 0.7rem 0.72rem; }
  .arch-grid { grid-template-columns: 1fr; gap: 0.75rem; }
  .kernel-body { flex-direction: column; gap: 0.65rem; }
  .kernel-matrix-box { width: 100%; overflow-x: auto; }
  .report-top { gap: 0.75rem; padding-bottom: 1rem; }
  .status-pill { width: 100%; justify-content: flex-start; }
  .rec-box { padding: 1rem 1.05rem; gap: 0.75rem; flex-direction: column; }
  .contoh-col { padding: 1rem; border-radius: 18px; }
  .contoh-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 0.65rem; }
  [data-testid="stTabs"] [data-testid="stTab"], [data-testid="stTabs"] button[role="tab"] { font-size: 0.74rem !important; padding: 0.48rem 0.85rem !important; }
  .botaniq-footer { margin-top: 2rem; font-size: 0.71rem; }
}
</style>
"""


def _akurasi_laporan() -> str:
  """Membaca nilai akurasi uji model dari file model/laporan.txt (default 98.84% jika file tidak ada)."""
  try:
    teks = (FOLDER / "laporan.txt").read_text(encoding="utf-8")
    for baris in teks.splitlines():
      if baris.strip().startswith("accuracy"):
        for tok in baris.split():
          try:
            val = float(tok)
            if 0.0 < val <= 1.0:
              return f"{val * 100:.2f}%"
          except ValueError:
            pass
  except Exception:
    pass
  return "98.84%"


_AKURASI_MODEL = _akurasi_laporan()

st.markdown(
    CSS
    + _html_bersih(f"""
    <div class="botaniq-nav">
      <div class="nav-brand">
        <div class="nav-logo" aria-hidden="true">
          <svg viewBox="0 0 24 24" width="19" height="19" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M7 20h10"/><path d="M10 20c0-4 2-7 5-8"/><path d="M5 20c0-6 4-10 10-11"/><path d="M14 9c2 0 3-1 4-3-3 0-5 1-5 4"/></svg>
        </div>
        <div>
          <span class="nav-title">Cek Segar.</span>
          <span class="nav-sub">Laboratorium Inspeksi Kesegaran Pangan</span>
        </div>
      </div>
      <div class="nav-pills">
        <span class="engine-pill">
          <span class="pulse-dot"></span>
          DIP Kernel Engine · MobileNetV3 ({_AKURASI_MODEL})
        </span>
      </div>
    </div>

    <section class="editorial-hero">
      <div>
        <div class="hero-chip">
          <svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2"><rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3"/></svg>
          <span>Filter Spasial • Konvolusi Kernel • Analisis Warna HSV • Segmentasi Objek &amp; Tepi</span>
        </div>
        <h1>Inspeksi kesegaran panen berbasis <span class="italic-moss">pengolahan citra digital</span>.</h1>
      </div>
      <div>
        <p class="editorial-desc">
          Terapkan filter spasial (Median, Gaussian, Sharpen, CLAHE, Sobel, Otsu) dan klasifikasi CNN MobileNetV3 secara langsung pada citra objek tunggal untuk mendeteksi nekrosis, kapang, dan distribusi warna HSV.
        </p>
      </div>
    </section>
    """),
    unsafe_allow_html=True,
)


# ==============================================================================
# [BAGIAN 2] HELPER VISUALISASI UI, KOMPONEN KAMERA BELAKANG & KERNEL INFO
# ==============================================================================
def _skeleton_viewport_html() -> str:
  """Menghasilkan tampilan skeleton animasi laser saat citra sedang diproses pada viewport."""
  return _html_bersih("""
  <div class="skel-viewport skel">
    <div class="skel-laser"></div>
    <div class="reticle-overlay">
      <div class="reticle-row">
        <span class="corner-tl"></span>
        <span class="reticle-pill">MEMPROSES KONVOLUSI &amp; SEGMENTASI...</span>
        <span class="corner-tr"></span>
      </div>
      <div class="reticle-row bottom">
        <span class="corner-bl"></span>
        <span class="reticle-hint">Mengekstrak matriks 256×256 px</span>
        <span class="corner-br"></span>
      </div>
    </div>
  </div>
  """)


def _skeleton_laporan_html() -> str:
  """Menghasilkan placeholder skeleton pada panel laporan diagnostik saat inferensi berjalan."""
  return _html_bersih("""
  <div class="report-top">
    <div style="flex:1;min-width:200px;">
      <div class="skel" style="height:12px;width:58%;margin-bottom:0.65rem;"></div>
      <div class="skel" style="height:34px;width:72%;"></div>
    </div>
    <div class="skel" style="height:46px;width:168px;border-radius:16px;"></div>
  </div>
  <div class="bento-metrics">
    <div class="bento-box"><div class="skel" style="height:54px;width:100%;"></div></div>
    <div class="bento-box"><div class="skel" style="height:54px;width:100%;"></div></div>
    <div class="bento-box"><div class="skel" style="height:54px;width:100%;"></div></div>
  </div>
  """)


def _gambar_ke_base64(img: Image.Image, max_w: int = 760) -> str:
  """Mengonversi objek PIL Image menjadi string JPEG base64 agar dapat dirender langsung di HTML."""
  salinan = img.copy()
  salinan.thumbnail((max_w, max_w))
  buf = io.BytesIO()
  salinan.save(buf, format="JPEG", quality=88)
  return base64.b64encode(buf.getvalue()).decode("utf-8")


def _svg_histogram_rgb(hist_rgb: list[np.ndarray]) -> str:
  """Membangun grafik SVG mini distribusi histogram kanal warna Merah, Hijau, dan Biru (0–255)."""
  r_h, g_h, b_h = [np.asarray(h, dtype=np.float32) for h in hist_rgb]
  max_v = float(max(r_h.max(), g_h.max(), b_h.max(), 1.0))
  w, h = 480.0, 56.0
  step = w / max(1, len(r_h) - 1)

  def _poly(arr: np.ndarray) -> str:
    """Mengubah array frekuensi bin histogram menjadi string koordinat poligon SVG."""
    pts = [
        f"{idx * step:.1f},{h - 4.0 - (float(val) / max_v) * (h - 10.0):.1f}"
        for idx, val in enumerate(arr)
    ]
    return f"0,{h:.1f} " + " ".join(pts) + f" {w:.1f},{h:.1f}"

  return (
      f'<svg viewBox="0 0 {int(w)} {int(h)}" preserveAspectRatio="none" '
      'style="width:100%;height:54px;display:block;border-radius:10px;background:#F7F5EE;border:1px solid rgba(24,26,23,0.08);">'
      f'<polygon points="{_poly(r_h)}" fill="rgba(200,75,49,0.22)" stroke="#C84B31" stroke-width="1.4"/>'
      f'<polygon points="{_poly(g_h)}" fill="rgba(45,90,63,0.24)" stroke="#2D5A3F" stroke-width="1.5"/>'
      f'<polygon points="{_poly(b_h)}" fill="rgba(217,119,6,0.16)" stroke="#D97706" stroke-width="1.2"/>'
      "</svg>"
  )


# --- Komponen Kamera Belakang / Depan (WebRTC + Fallback Kamera Native HP) ---
_KAMERA_HTML = """
<div class="cam-wrap">
  <div class="cam-stage">
    <video class="cam-video" playsinline autoplay muted></video>
    <div class="cam-fallback" hidden>
      <div class="cam-fallback-icon">📷</div>
      <div class="cam-fallback-title">Kamera Siap Digunakan</div>
      <div class="cam-fallback-msg">Tekan tombol Kamera HP di bawah untuk memotret langsung memakai kamera belakang.</div>
    </div>
    <div class="cam-hud">
      <span class="cam-badge">KAMERA BELAKANG</span>
      <span class="cam-dot"></span>
    </div>
  </div>
  <div class="cam-actions">
    <button type="button" class="cam-btn cam-btn-primary" data-act="capture">📸 Ambil Foto</button>
    <button type="button" class="cam-btn cam-btn-secondary" data-act="switch">🔄 Ganti Kamera</button>
    <label class="cam-btn cam-btn-native">
      📱 Kamera HP
      <input type="file" accept="image/*" capture="environment" class="cam-file-input" hidden />
    </label>
  </div>
  <div class="cam-bar-bottom">
    <span class="cam-status">Mengaktifkan kamera belakang...</span>
    <button type="button" class="cam-clear" data-act="clear" hidden>✕ Hapus Foto</button>
  </div>
  <canvas class="cam-canvas" hidden></canvas>
</div>
"""

_KAMERA_CSS = """
.cam-wrap {
  font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
  background: #F7F5EE;
  border: 1px solid #DCD7C9;
  border-radius: 16px;
  padding: 0.7rem;
  color: #1A241E;
}
.cam-stage {
  position: relative;
  width: 100%;
  aspect-ratio: 4 / 3;
  background: #16241B;
  border-radius: 12px;
  overflow: hidden;
  display: flex;
  align-items: center;
  justify-content: center;
}
.cam-video {
  width: 100%;
  height: 100%;
  object-fit: cover;
  display: block;
}
.cam-video.mirror {
  transform: scaleX(-1);
}
.cam-fallback {
  padding: 1.25rem;
  text-align: center;
  color: #F7F5EE;
  max-width: 30ch;
}
.cam-fallback-icon { font-size: 1.85rem; margin-bottom: 0.35rem; }
.cam-fallback-title { font-size: 0.9rem; font-weight: 700; margin-bottom: 0.25rem; }
.cam-fallback-msg { font-size: 0.74rem; line-height: 1.45; color: #DCD7C9; }
.cam-hud {
  position: absolute;
  top: 10px;
  left: 10px;
  right: 10px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  pointer-events: none;
}
.cam-badge {
  font-family: 'JetBrains Mono', ui-monospace, monospace;
  font-size: 0.64rem;
  font-weight: 600;
  letter-spacing: 0.04em;
  background: rgba(22, 48, 32, 0.82);
  color: #F7F5EE;
  padding: 0.26rem 0.65rem;
  border-radius: 999px;
  border: 1px solid rgba(247, 245, 238, 0.22);
  backdrop-filter: blur(4px);
}
.cam-dot {
  width: 9px;
  height: 9px;
  border-radius: 50%;
  background: #10B981;
  box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.28);
}
.cam-actions {
  display: grid;
  grid-template-columns: 1.35fr 1fr 1fr;
  gap: 0.45rem;
  margin-top: 0.6rem;
}
.cam-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 0.3rem;
  min-height: 40px;
  padding: 0.48rem 0.65rem;
  border-radius: 11px;
  font-size: 0.75rem;
  font-weight: 600;
  cursor: pointer;
  border: 1px solid #DCD7C9;
  transition: transform 0.15s ease, background-color 0.2s ease, border-color 0.2s ease;
  text-align: center;
  user-select: none;
  -webkit-tap-highlight-color: transparent;
}
.cam-btn:active { transform: scale(0.97); }
.cam-btn-primary {
  background: #163020;
  color: #FFFFFF;
  border-color: #163020;
}
.cam-btn-primary:hover { background: #2D5A3F; border-color: #2D5A3F; }
.cam-btn-primary:disabled { opacity: 0.5; cursor: not-allowed; }
.cam-btn-secondary {
  background: #EFECE2;
  color: #163020;
}
.cam-btn-secondary:hover { background: #FCFBF7; border-color: #2E6F40; }
.cam-btn-native {
  background: #FCFBF7;
  color: #163020;
}
.cam-btn-native:hover { background: #E4EFE6; border-color: #2E6F40; }
.cam-bar-bottom {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.5rem;
  margin-top: 0.48rem;
  min-height: 22px;
}
.cam-status {
  font-size: 0.71rem;
  color: #5C665F;
  line-height: 1.35;
}
.cam-clear {
  background: transparent;
  border: 1px solid #E8CDB8;
  color: #C84B31;
  background: #F4E4DA;
  border-radius: 8px;
  padding: 0.22rem 0.55rem;
  font-size: 0.69rem;
  font-weight: 600;
  cursor: pointer;
  flex-shrink: 0;
}
@media (max-width: 480px) {
  .cam-actions { grid-template-columns: 1fr 1fr; }
  .cam-btn-primary { grid-column: 1 / -1; min-height: 44px; font-size: 0.8rem; }
}
"""

_KAMERA_JS = """
export default function(component) {
  const { parentElement, setStateValue } = component;
  const video = parentElement.querySelector('.cam-video');
  const canvas = parentElement.querySelector('.cam-canvas');
  const badge = parentElement.querySelector('.cam-badge');
  const statusEl = parentElement.querySelector('.cam-status');
  const fallbackEl = parentElement.querySelector('.cam-fallback');
  const fallbackMsg = parentElement.querySelector('.cam-fallback-msg');
  const btnCapture = parentElement.querySelector('[data-act="capture"]');
  const btnSwitch = parentElement.querySelector('[data-act="switch"]');
  const btnClear = parentElement.querySelector('[data-act="clear"]');
  const fileInput = parentElement.querySelector('.cam-file-input');

  let activeStream = null;
  let facingMode = 'environment'; // Default: kamera belakang di HP
  let videoDevices = [];
  let activeDeviceIndex = 0;

  // Fungsi untuk menghentikan stream kamera yang sedang aktif agar lensa HP lepas bersih
  function stopStream() {
    if (activeStream) {
      activeStream.getTracks().forEach((track) => track.stop());
      activeStream = null;
    }
    if (video) {
      video.srcObject = null;
    }
  }

  // Fungsi untuk memperbarui label indikator kamera belakang / depan di layar
  function updateBadge(mode) {
    const isFront = mode === 'user';
    badge.textContent = isFront ? 'KAMERA DEPAN' : 'KAMERA BELAKANG';
    video.classList.toggle('mirror', isFront);
  }

  // Fungsi untuk menyalakan kamera menggunakan facingMode (belakang/depan) atau deviceId tertentu
  async function startCamera(targetMode, forcedDeviceId = null) {
    stopStream();
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      video.hidden = true;
      fallbackEl.hidden = false;
      btnCapture.disabled = true;
      fallbackMsg.textContent =
        'Browser membatasi live kamera (biasanya karena akses HTTP non-HTTPS). Gunakan tombol "📱 Kamera HP" untuk memotret langsung dengan kamera belakang.';
      statusEl.textContent = 'Gunakan tombol "📱 Kamera HP" untuk kamera belakang.';
      return;
    }

    statusEl.textContent =
      targetMode === 'environment'
        ? 'Membuka kamera belakang...'
        : 'Membuka kamera depan...';

    const videoConstraint = forcedDeviceId
      ? { deviceId: { exact: forcedDeviceId }, width: { ideal: 1280 }, height: { ideal: 960 } }
      : { facingMode: { ideal: targetMode }, width: { ideal: 1280 }, height: { ideal: 960 } };

    try {
      activeStream = await navigator.mediaDevices.getUserMedia({
        video: videoConstraint,
        audio: false,
      });
    } catch (errFirst) {
      // Fallback jika perangkat hanya memiliki 1 kamera (misalnya laptop/PC desktop)
      try {
        activeStream = await navigator.mediaDevices.getUserMedia({
          video: true,
          audio: false,
        });
      } catch (errSecond) {
        video.hidden = true;
        fallbackEl.hidden = false;
        btnCapture.disabled = true;
        fallbackMsg.textContent =
          'Izin kamera belum diberikan atau tidak tersedia. Tekan tombol "📱 Kamera HP" di bawah untuk memakai kamera belakang perangkat.';
        statusEl.textContent = 'Live kamera tidak aktif — pakai tombol Kamera HP.';
        return;
      }
    }

    video.hidden = false;
    fallbackEl.hidden = true;
    btnCapture.disabled = false;
    video.srcObject = activeStream;

    try {
      await video.play();
    } catch (_) {}

    // Deteksi facingMode aktual dari track video yang terbuka
    const track = activeStream.getVideoTracks()[0];
    const settings = track && track.getSettings ? track.getSettings() : {};
    const actualMode = settings.facingMode || targetMode;
    facingMode = actualMode === 'user' ? 'user' : 'environment';
    updateBadge(facingMode);

    // Simpan daftar semua perangkat kamera agar tombol Ganti Kamera bekerja di semua HP & PC
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      videoDevices = devices.filter((d) => d.kind === 'videoinput');
      if (settings.deviceId) {
        const idx = videoDevices.findIndex((d) => d.deviceId === settings.deviceId);
        if (idx >= 0) activeDeviceIndex = idx;
      }
    } catch (_) {}

    statusEl.textContent =
      facingMode === 'environment'
        ? 'Kamera belakang aktif — arahkan ke 1 objek buah/sayur.'
        : 'Kamera depan aktif — tekan Ganti Kamera untuk pindah ke belakang.';
  }

  // Fungsi untuk mengganti antara kamera belakang dan kamera depan
  async function switchCamera() {
    const nextMode = facingMode === 'environment' ? 'user' : 'environment';
    facingMode = nextMode;

    // Jika perangkat memiliki daftar device kamera berlabel, cari lensa yang cocok
    if (videoDevices.length > 1) {
      const kataKunci =
        nextMode === 'environment'
          ? /back|rear|environment|belakang/i
          : /front|user|selfie|depan/i;
      const cocok = videoDevices.find((d) => kataKunci.test(d.label || ''));
      if (cocok) {
        await startCamera(nextMode, cocok.deviceId);
        return;
      }
      // Jika label kosong (sebelum izin penuh / multi-webcam desktop), putar urutan device
      activeDeviceIndex = (activeDeviceIndex + 1) % videoDevices.length;
      await startCamera(nextMode, videoDevices[activeDeviceIndex].deviceId);
      return;
    }

    await startCamera(nextMode);
  }

  // Fungsi untuk mengambil 1 frame foto dari video, meresize ke maks 1024px, dan mengirim ke Python
  function captureFrame() {
    if (!video || !video.videoWidth || !video.videoHeight) {
      statusEl.textContent = 'Kamera belum siap, tunggu sebentar lalu coba lagi.';
      return;
    }
    const maxDim = 1024;
    const scale = Math.min(1, maxDim / Math.max(video.videoWidth, video.videoHeight));
    const cw = Math.round(video.videoWidth * scale);
    const ch = Math.round(video.videoHeight * scale);
    canvas.width = cw;
    canvas.height = ch;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(video, 0, 0, cw, ch);
    const dataUrl = canvas.toDataURL('image/jpeg', 0.92);
    setStateValue('captured', dataUrl);
    btnClear.hidden = false;
    statusEl.textContent = 'Foto berhasil diambil! Hasil analisis tampil di viewport atas.';
  }

  // Fungsi untuk membaca foto dari kamera native HP (<input capture="environment">) dan mengirim ke Python
  function handleNativeFile(event) {
    const file = event.target.files && event.target.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      const img = new Image();
      img.onload = () => {
        const maxDim = 1024;
        const scale = Math.min(1, maxDim / Math.max(img.width, img.height));
        const cw = Math.round(img.width * scale);
        const ch = Math.round(img.height * scale);
        canvas.width = cw;
        canvas.height = ch;
        const ctx = canvas.getContext('2d');
        ctx.drawImage(img, 0, 0, cw, ch);
        const dataUrl = canvas.toDataURL('image/jpeg', 0.92);
        setStateValue('captured', dataUrl);
        btnClear.hidden = false;
        statusEl.textContent = 'Foto dari kamera HP diterima! Menganalisis citra...';
      };
      img.src = reader.result;
    };
    reader.readAsDataURL(file);
    event.target.value = '';
  }

  // Fungsi untuk menghapus hasil jepretan aktif agar bisa memotret sampel baru
  function clearCapture() {
    setStateValue('captured', '');
    btnClear.hidden = true;
    statusEl.textContent = 'Foto dihapus. Silakan ambil foto sampel baru.';
  }

  btnCapture.addEventListener('click', captureFrame);
  btnSwitch.addEventListener('click', switchCamera);
  btnClear.addEventListener('click', clearCapture);
  fileInput.addEventListener('change', handleNativeFile);

  // Mulai langsung dengan kamera belakang
  startCamera('environment');

  // Cleanup otomatis saat komponen ditutup atau berpindah ke mode Upload Galeri
  return () => {
    stopStream();
  };
}
"""

_KOMPONEN_KAMERA_V2 = (
    st.components.v2.component(
        "cek_segar_kamera_belakang",
        html=_KAMERA_HTML,
        css=_KAMERA_CSS,
        js=_KAMERA_JS,
    )
    if hasattr(st.components, "v2")
    else None
)


def _decode_data_url_ke_bytes(data_url: str) -> io.BytesIO | None:
  """Mengubah string Data URL base64 (data:image/jpeg;base64,...) dari komponen kamera menjadi buffer BytesIO untuk dibuka PIL."""
  if not data_url or "," not in data_url:
    return None
  try:
    _, payload = data_url.split(",", 1)
    return io.BytesIO(base64.b64decode(payload))
  except Exception:
    return None


def _render_kamera_belakang() -> io.BytesIO | None:
  """Menampilkan widget kamera dengan dukungan default kamera belakang di HP, tombol ganti kamera depan/belakang, dan fallback kamera native HP."""
  if _KOMPONEN_KAMERA_V2 is not None:
    hasil_cam = _KOMPONEN_KAMERA_V2(
        key="kamera_belakang_v2",
        on_captured_change=lambda: None,
    )
    data_url = getattr(hasil_cam, "captured", None)
    if isinstance(data_url, str) and data_url.startswith("data:image"):
      return _decode_data_url_ke_bytes(data_url)
    return None

  # Fallback untuk Streamlit versi lama (< 1.51) yang belum mendukung components.v2
  return st.camera_input(
      "Ambil foto buah / sayur", label_visibility="collapsed"
  )


def _info_layer_viewport(mode_view: str) -> dict:
  """Keterangan fungsi & kegunaan masing-masing layer pada Layer Visualisasi Viewport."""
  daftar = {
      "Lokalisasi CNN": {
          "kode": "Output Deteksi & Klasifikasi",
          "fungsi": "Menampilkan kotak pembatas (bounding box) objek utama beserta label jenis komoditas, status Segar/Busuk, dan persentase keyakinan akhir.",
          "guna": "Berguna untuk memverifikasi apakah sistem sudah mengunci posisi objek buah/sayur dengan tepat.",
      },
      "Citra Asli": {
          "kode": "Citra Input Warna RGB",
          "fungsi": "Menampilkan foto mentah hasil akuisisi kamera atau galeri sebelum diberi overlay garis maupun masker warna.",
          "guna": "Berguna sebagai pembanding visual langsung antara kondisi foto awal dan hasil pemrosesan.",
      },
      "Tepi Sobel": {
          "kode": "Filter Deteksi Tepi Sobel",
          "fungsi": "Mengekstrak garis kontur dan tekstur permukaan kulit menggunakan filter gradien tepi Sobel pada arah horizontal dan vertikal.",
          "guna": "Berguna untuk melihat apakah kulit masih halus atau sudah berkerut akibat dehidrasi, retakan, maupun batas bercak busuk.",
      },
      "Segmentasi Lesi": {
          "kode": "Pemetaan Area Kerusakan",
          "fungsi": "Menandai area bercak gelap/nekrosis dengan warna MERAH dan bercak kapang/jamur pucat dengan warna BIRU di atas permukaan kulit.",
          "guna": "Berguna untuk melihat secara transparan bagian kulit mana saja yang dihitung sebagai persentase kerusakan.",
      },
      "Biner Otsu": {
          "kode": "Segmentasi Ambang Otsu",
          "fungsi": "Memisahkan objek buah (putih) dari latar belakang (hitam) secara otomatis menggunakan metode ambang Otsu dan operasi morfologi Closing-Opening.",
          "guna": "Berguna untuk memastikan latar belakang meja atau tangan terbuang bersih sebelum masuk ke tahap klasifikasi.",
      },
      "Ruang HSV": {
          "kode": "Analisis Warna HSV",
          "fungsi": "Mengubah kanal warna RGB menjadi Hue (jenis warna pigmen), Saturation (kepekatan warna), dan Value (tingkat kecerahan permukaan).",
          "guna": "Berguna untuk membedakan perubahan warna alami (hijau ke kuning/merah) dari area gelap akibat pembusukan.",
      },
  }
  return daftar.get(mode_view, daftar["Lokalisasi CNN"])


def _info_kernel(filter_mode: str, pakai_clahe: bool) -> dict:
  """Spesifikasi matriks, fungsi, dan kegunaan filter spasial yang sedang aktif."""
  if filter_mode == "Sharpen":
    return {
        "dim": "Unsharp 3×3 (65%)",
        "title": "Adaptive Unsharp Masking (Penajaman Tepi)",
        "desc": "Fungsi: Mempertegas batas tepi dan detail tekstur yang kabur dengan ambang batas halus agar artefak kompresi foto tidak ikut menajam.",
        "use": "Kegunaan: Dipakai saat foto hasil kamera terlihat agak buram atau kurang fokus agar detail bercak lebih terbaca.",
        "matrix": "[  0  -0.35  0 ]\n[ -0.35 2.4 -0.35 ]\n[  0  -0.35  0 ]",
    }
  if filter_mode == "Gaussian":
    return {
        "dim": "Kernel 3×3 (σ=1.1)",
        "title": "Gaussian Smoothing (Penghalus Derau)",
        "desc": "Fungsi: Menghaluskan citra menggunakan pembobotan kurva Gaussian untuk meredam bintik noise cahaya rendah secara merata.",
        "use": "Kegunaan: Dipakai saat foto memiliki bintik noise di ruangan redup agar deteksi tepi Sobel dan segmentasi tidak salah membaca tekstur kasar.",
        "matrix": "[ 1  2  1 ]\n[ 2  4  2 ] /16\n[ 1  2  1 ]",
    }
  if filter_mode == "Median":
    return {
        "dim": "Median 3×3",
        "title": "Median Filtering (Pembersih Bintik Noise)",
        "desc": "Fungsi: Filter non-linear yang mengganti setiap piksel dengan nilai tengah (median) dari 9 piksel tetangga 3×3 tanpa mengaburkan tepi objek.",
        "use": "Kegunaan: Dipakai untuk membersihkan bintik noise tajam (salt-and-pepper) atau debu sensor kamera pada permukaan kulit.",
        "matrix": "Sort(S_xy)\nMedian[4]\n(Non-Linear)",
    }
  if pakai_clahe:
    return {
        "dim": "CLAHE Tile 8×8",
        "title": "Pemerataan Kontras Lokal (CLAHE)",
        "desc": "Fungsi: Meratakan distribusi kontras secara lokal per blok 8×8 pada kanal pencahayaan (L) ruang warna LAB tanpa merusak warna asli.",
        "use": "Kegunaan: Dipakai saat pencahayaan foto terlalu gelap atau redup agar bercak memar dan jamur di area bayangan terlihat lebih jelas.",
        "matrix": "LAB → L-Chan\nClip : 1.8\nGrid : 8×8",
    }
  return {
      "dim": "Identity 3×3",
      "title": "Tanpa Filter (Citra Asli RGB 24-bit)",
      "desc": "Fungsi: Meneruskan nilai piksel asli tanpa modifikasi filter ketetanggaan sebelum masuk tahap segmentasi dan analisis warna.",
      "use": "Kegunaan: Pilihan paling akurat untuk foto yang sudah tajam, terang, dan bersih karena paling mendekati kondisi data latih model.",
      "matrix": "[ 0  0  0 ]\n[ 0  1  0 ]\n[ 0  0  0 ]",
  }


# ==============================================================================
# [BAGIAN 3] FUNGSI INTI PENGOLAHAN CITRA DIGITAL (DIP PIPELINE: P02 - P09)
# ==============================================================================


# --- [STAGE 3A] Transformasi Ruang Warna (RGB -> HSV & YCbCr) [Materi P04] ---
def _rgb_ke_hsv(arr_rgb: np.ndarray) -> np.ndarray:
  """Mengonversi array citra RGB (0–255) ke ruang warna HSV (Hue 0–360°, Saturation 0–1, Value 0–1)."""
  rgb = arr_rgb.astype(np.float32) / 255.0
  r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
  cmax, cmin = np.max(rgb, axis=-1), np.min(rgb, axis=-1)
  delta = cmax - cmin
  h = np.zeros_like(cmax, dtype=np.float32)
  mask = delta > 1e-6
  r_eq = mask & (cmax == r)
  g_eq = mask & (cmax == g)
  b_eq = mask & (cmax == b)
  h[r_eq] = (60.0 * ((g[r_eq] - b[r_eq]) / delta[r_eq])) % 360.0
  h[g_eq] = 60.0 * (((b[g_eq] - r[g_eq]) / delta[g_eq]) + 2.0)
  h[b_eq] = 60.0 * (((r[b_eq] - g[b_eq]) / delta[b_eq]) + 4.0)
  s = np.where(cmax > 1e-6, delta / (cmax + 1e-8), 0.0).astype(np.float32)
  return np.stack([h, s, cmax.astype(np.float32)], axis=-1)


def _rgb_ke_ycrcb(arr_rgb: np.ndarray) -> np.ndarray:
  """Mengonversi array citra RGB ke ruang warna YCbCr untuk mengambil kanal Luminance (Y) dan krominansi merah (Cr)."""
  rgb = arr_rgb.astype(np.float32)
  r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
  y = 0.299 * r + 0.587 * g + 0.114 * b
  cr = (r - y) * 0.713 + 128.0
  cb = (b - y) * 0.564 + 128.0
  return np.stack([y, cr, cb], axis=-1)


# --- [STAGE 3B] Operasi Morfologi Biner (Dilasi & Erosi) [Materi P09] ---
def _morph_dilate(mask: np.ndarray, radius: int) -> np.ndarray:
  """Memperluas area objek putih pada masker biner sebesar radius piksel (operasi morfologi dilasi)."""
  m = np.asarray(mask, dtype=bool)
  h, w = m.shape
  tmp = np.zeros_like(m, dtype=bool)
  for dx in range(-radius, radius + 1):
    sx1, sx2 = max(0, -dx), min(w, w - dx)
    dx1, dx2 = max(0, dx), min(w, w + dx)
    tmp[:, dx1:dx2] = np.logical_or(tmp[:, dx1:dx2], m[:, sx1:sx2])
  out = np.zeros_like(m, dtype=bool)
  for dy in range(-radius, radius + 1):
    sy1, sy2 = max(0, -dy), min(h, h - dy)
    dy1, dy2 = max(0, dy), min(h, h + dy)
    out[dy1:dy2, :] = np.logical_or(out[dy1:dy2, :], tmp[sy1:sy2, :])
  return out


def _morph_erode(mask: np.ndarray, radius: int) -> np.ndarray:
  """Menyusutkan tepi area objek putih pada masker biner sebesar radius piksel (operasi morfologi erosi)."""
  m = np.asarray(mask, dtype=bool)
  return np.logical_not(_morph_dilate(np.logical_not(m), radius))


# --- [STAGE 3C] Deteksi Tepi Gradien Sobel & Turunan Kedua Laplacian [Materi P07] ---
def _deteksi_tepi_sobel_laplacian(
    gray: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
  """Menghitung magnitudo gradien tepi Sobel (Gx, Gy) dan peta turunan kedua Laplacian untuk mengukur ketajaman/kerutan kulit."""
  gp = np.pad(gray.astype(np.float32), 1, mode="edge")
  gx = (
      -gp[:-2, :-2]
      + gp[:-2, 2:]
      - 2.0 * gp[1:-1, :-2]
      + 2.0 * gp[1:-1, 2:]
      - gp[2:, :-2]
      + gp[2:, 2:]
  )
  gy = (
      -gp[:-2, :-2]
      - 2.0 * gp[:-2, 1:-1]
      - gp[:-2, 2:]
      + gp[2:, :-2]
      + 2.0 * gp[2:, 1:-1]
      + gp[2:, 2:]
  )
  gp255 = gp * 255.0
  lap = (
      gp255[:-2, 1:-1]
      + gp255[2:, 1:-1]
      + gp255[1:-1, :-2]
      + gp255[1:-1, 2:]
      - 4.0 * gp255[1:-1, 1:-1]
  )
  return np.hypot(gx, gy).astype(np.float32), lap.astype(np.float32)


# --- [STAGE 3D] Foam-Net Inpainting (Menghapus Jaring Pelindung Buah) ---
def _bersihkan_jaring_untuk_cnn(crop: Image.Image) -> tuple[Image.Image, bool]:
  """Mendeteksi dan menghapus pola jaring busa putih pelindung buah (foam net) dengan warna median kulit agar CNN tidak terkecoh."""
  arr = np.array(crop, dtype=np.float32)
  rgb = arr / 255.0
  cmax = np.max(rgb, axis=-1)
  cmin = np.min(rgb, axis=-1)
  s = np.where(cmax > 1e-6, (cmax - cmin) / (cmax + 1e-8), 0.0)

  jaring_raw = (cmax > 0.78) & (s < 0.18)
  _, lbl_w = cv2.connectedComponents(jaring_raw.astype(np.uint8))
  tepi_lbl = set(
      np.unique(
          np.concatenate([lbl_w[0, :], lbl_w[-1, :], lbl_w[:, 0], lbl_w[:, -1]])
      )
  ) - {0}
  latar_putih = (
      np.isin(lbl_w, list(tepi_lbl))
      if tepi_lbl
      else np.zeros_like(jaring_raw, dtype=bool)
  )
  jaring = jaring_raw & (~latar_putih)

  rasio = float(np.mean(jaring))
  if rasio < 0.06 or rasio > 0.60:
    return crop, False

  inti_putih = _morph_erode(jaring, radius=2)
  if float(np.mean(inti_putih)) > 0.25 * rasio:
    return crop, False

  hh, ww = jaring.shape
  baris_tengah = jaring[hh // 3 : (2 * hh) // 3 : max(1, hh // 12), :]
  kol_tengah = jaring[:, ww // 3 : (2 * ww) // 3 : max(1, ww // 12)]
  trans_h = (
      np.mean(np.sum(np.diff(baris_tengah.astype(np.int8), axis=1) == 1, axis=1))
      if baris_tengah.size
      else 0.0
  )
  trans_v = (
      np.mean(np.sum(np.diff(kol_tengah.astype(np.int8), axis=0) == 1, axis=0))
      if kol_tengah.size
      else 0.0
  )
  if max(trans_h, trans_v) < 3.5:
    return crop, False

  dil = _morph_dilate(jaring, radius=3)
  kulit = (~dil) & (~latar_putih) & (cmax > 0.16)
  if int(np.sum(kulit)) < 120:
    return crop, False

  warna_kulit = np.median(arr[kulit], axis=0)
  arr_clean = arr.copy()
  arr_clean[dil] = warna_kulit
  img_clean = Image.fromarray(
      np.uint8(np.clip(arr_clean, 0, 255))
  ).filter(ImageFilter.GaussianBlur(radius=1.1))
  return img_clean, True


# --- [STAGE 3E] Segmentasi Objek Utama (Thresholding Otsu + Morfologi) [Materi P09] ---
def _segmentasi_objek_utama(
    img_sumber: Image.Image,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
  """Memisahkan 1 objek buah/sayur utama dari latar belakang menggunakan Thresholding Otsu & Morfologi."""
  sz = 256
  img_sz = img_sumber.resize((sz, sz), Image.BILINEAR)
  arr = np.array(img_sz, dtype=np.uint8)

  dark_pad = np.max(arr, axis=-1) < 22
  _, lbl_pad = cv2.connectedComponents(dark_pad.astype(np.uint8))
  border_labels = set(
      np.unique(
          np.concatenate([lbl_pad[0, :], lbl_pad[-1, :], lbl_pad[:, 0], lbl_pad[:, -1]])
      )
  ) - {0}
  black_border = (
      np.isin(lbl_pad, list(border_labels))
      if border_labels
      else np.zeros((sz, sz), dtype=bool)
  )
  if np.any(black_border):
    black_border = (
        cv2.dilate(black_border.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    )
  valid_px = ~black_border

  arr_sm = cv2.GaussianBlur(arr, (7, 7), 1.5)
  hsv_sm = cv2.cvtColor(arr_sm, cv2.COLOR_RGB2HSV).astype(np.float32)
  s_sm = hsv_sm[..., 1] / 255.0

  b_mask = np.zeros((sz, sz), dtype=bool)
  b_mask[:10, :] = True
  b_mask[-10:, :] = True
  b_mask[:, :10] = True
  b_mask[:, -10:] = True
  b_valid = b_mask & valid_px

  border_pts = arr_sm[b_valid].astype(np.float32)
  if len(border_pts) > 40:
    warna_bg = np.median(border_pts, axis=0)
    jarak_bg = (
        np.linalg.norm(arr_sm.astype(np.float32) - warna_bg, axis=-1) / 441.67
    )
  else:
    jarak_bg = np.ones((sz, sz), dtype=np.float32)

  s_u8 = np.clip(s_sm * 255.0, 0, 255).astype(np.uint8)
  bg_u8 = np.clip(jarak_bg * 255.0, 0, 255).astype(np.uint8)
  if np.any(valid_px):
    t_otsu_s, _ = cv2.threshold(
        s_u8[valid_px], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    t_bg_otsu, _ = cv2.threshold(
        bg_u8[valid_px], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
  else:
    t_otsu_s, t_bg_otsu = 50, 50

  t_s = max(0.18, (float(t_otsu_s) / 255.0) * 0.78)
  t_bg = max(0.16, min(0.30, (float(t_bg_otsu) / 255.0) * 0.88))

  mask_raw = ((s_sm > t_s) | (jarak_bg > t_bg)) & valid_px
  k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
  k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
  mask_fg = cv2.morphologyEx(mask_raw.astype(np.uint8), cv2.MORPH_CLOSE, k_close)
  mask_fg = cv2.morphologyEx(mask_fg, cv2.MORPH_OPEN, k_open) > 0
  mask_fg = ndimage.binary_fill_holes(mask_fg) & valid_px

  n_cc, cc_map, stats, centroids = cv2.connectedComponentsWithStats(
      mask_fg.astype(np.uint8)
  )
  best_mask = mask_fg
  if n_cc > 1:
    best_score = -1.0
    for cid in range(1, n_cc):
      area = float(stats[cid, cv2.CC_STAT_AREA])
      if area < 500:
        continue
      cx, cy = centroids[cid]
      dist_center = math.hypot(cx - 128.0, cy - 128.0) / 181.0
      score = area * (1.25 - 0.5 * dist_center)
      if score > best_score:
        best_score = score
        best_mask = cc_map == cid

  if int(np.sum(best_mask)) < 500:
    best_mask = valid_px.copy()

  ys, xs = np.where(best_mask)
  if len(ys) == 0:
    return best_mask, (8, 8, 248, 248)

  return best_mask, (
      int(xs.min()),
      int(ys.min()),
      int(xs.max()) + 1,
      int(ys.max()) + 1,
  )


# --- [STAGE 3F] Padding Persegi, Spatial Filtering (Median/Gaussian/Unsharp) & CLAHE ---
def _pad_persegi(
    img: Image.Image,
    warna_latar: tuple[int, int, int] = (255, 255, 255),
    margin: float = 1.0,
) -> Image.Image:
  """Menambahkan padding latar pada sisi terpendek citra agar berbentuk persegi 1:1 tanpa mendistorsi proporsi buah."""
  w, h = img.size
  sisi = max(1, int(round(max(w, h) * margin)))
  kanvas = Image.new("RGB", (sisi, sisi), warna_latar)
  kanvas.paste(img, ((sisi - w) // 2, (sisi - h) // 2))
  return kanvas


def _terapkan_denoise(img: Image.Image, mode: str) -> Image.Image:
  """Pipeline Spatial Filtering (P02/P05): Median, Gaussian, dan UnsharpMask."""
  if mode == "Median":
    return img.filter(ImageFilter.MedianFilter(size=3))
  if mode == "Gaussian":
    return img.filter(ImageFilter.GaussianBlur(radius=1.1))
  if mode == "Sharpen":
    return img.filter(
        ImageFilter.UnsharpMask(radius=1.2, percent=65, threshold=6)
    )
  return img


def enhance_ringan(pil_img: Image.Image) -> Image.Image:
  """Menerapkan CLAHE (Contrast Limited Adaptive Histogram Equalization) pada kanal L ruang warna LAB untuk menyeimbangkan pencahayaan."""
  rgb = np.array(pil_img.convert("RGB"), dtype=np.uint8)
  lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
  l_chan, a_chan, b_chan = cv2.split(lab)
  clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
  merged = cv2.merge((clahe.apply(l_chan), a_chan, b_chan))
  return Image.fromarray(cv2.cvtColor(merged, cv2.COLOR_LAB2RGB))


# --- [STAGE 3G] Evaluasi Metrik Kualitas Citra (MSE, PSNR, SSIM) [Materi P05] ---
def _metrik_kualitas(a: Image.Image, b: Image.Image) -> dict:
  """Menghitung metrik kualitas citra MSE, PSNR (dB), dan SSIM antara citra referensi dan citra hasil pemrosesan."""
  x = np.array(a.convert("L"), dtype=np.float64)
  y = np.array(b.convert("L"), dtype=np.float64)
  mse = float(np.mean((x - y) ** 2))
  psnr = 99.0 if mse < 1e-9 else float(10.0 * math.log10(255.0**2 / mse))

  c1 = (0.01 * 255.0) ** 2
  c2 = (0.03 * 255.0) ** 2
  mu_x = cv2.GaussianBlur(x, (11, 11), 1.5)
  mu_y = cv2.GaussianBlur(y, (11, 11), 1.5)
  var_x = cv2.GaussianBlur(x * x, (11, 11), 1.5) - mu_x * mu_x
  var_y = cv2.GaussianBlur(y * y, (11, 11), 1.5) - mu_y * mu_y
  cov = cv2.GaussianBlur(x * y, (11, 11), 1.5) - mu_x * mu_y
  peta = ((2 * mu_x * mu_y + c1) * (2 * cov + c2)) / (
      (mu_x**2 + mu_y**2 + c1) * (var_x + var_y + c2) + 1e-12
  )
  return {"mse": mse, "psnr": psnr, "ssim": float(np.mean(peta))}


# ==============================================================================
# [BAGIAN 4] LOGIKA KEPUTUSAN KEMATANGAN, DIAGNOSIS DINAMIS & ANOTASI BOX
# ==============================================================================
def _estimasi_kematangan(
    jenis: str, h_med: float, s_med: float, v_med: float, persen_rusak: float
) -> str:
  """Memperkirakan tingkat kematangan (Mentah / Matang / Terlalu matang) berdasarkan median warna HSV kulit untuk komoditas tertentu."""
  if jenis == "Pisang":
    if v_med < 0.34 or persen_rusak > 18.0:
      return "Terlalu matang"
    if 38.0 <= h_med <= 62.0:
      return "Matang"
    if h_med > 62.0:
      return "Mentah"
    return "Terlalu matang"
  if jenis == "Jeruk":
    if h_med > 75.0:
      return "Mentah"
    if h_med >= 22.0:
      return "Matang"
    return "Terlalu matang"
  if jenis == "Tomat":
    if v_med < 0.32:
      return "Terlalu matang"
    if 45.0 <= h_med <= 175.0:
      return "Mentah"
    return "Matang"
  return "—"


KELOMPOK_MIRIP = [
    (
        {"Tomat", "Paprika"},
        "Tomat dan Paprika memiliki kemiripan warna serta permukaan mengkilap. "
        "Bedanya, tomat umumnya berbentuk bulat halus dengan kelopak tipis, "
        "sedangkan paprika cenderung berlekuk (berlobus) dengan gagang tebal. "
        "Karena data latih paprika segar didominasi warna hijau, foto paprika "
        "merah atau tomat hijau sebaiknya memperlihatkan lekukan bentuk dan tangkainya.",
    ),
    (
        {"Okra", "Pare", "Timun"},
        "Okra, Pare, dan Timun sama-sama berbentuk sayur hijau memanjang. "
        "Bedanya, pare memiliki permukaan kulit berbintil kasar, okra berbentuk "
        "lebih ramping dengan ujung meruncing serta rusuk memanjang, sedangkan "
        "timun berbentuk silinder dengan permukaan relatif licin dan kedua ujung tumpul.",
    ),
]


def _catatan_kemiripan_visual(top_produk: list[tuple[str, float]]) -> str:
  """Memberi catatan informatif bila dua kandidat teratas berasal dari kelompok sayur yang mirip."""
  if len(top_produk) < 2:
    return ""
  (j1, p1), (j2, p2) = top_produk[0], top_produk[1]
  selisih = p1 - p2
  if p2 < 0.10 and selisih >= 0.45:
    return ""
  for grup, penjelasan in KELOMPOK_MIRIP:
    if j1 in grup and j2 in grup:
      return (
          f"Catatan Kemiripan Visual ({j1} {p1:.0%} vs {j2} {p2:.0%}): "
          f"{penjelasan}"
      )
  return ""


def _narasi_proses_filtering(
    filter_mode: str,
    pakai_clahe: bool,
    ada_jaring: bool,
    persen_objek: float,
    mean_h: float,
    mean_s: float,
    mean_v: float,
    sobel_val: float,
    laplacian_var: float,
    persen_nekrosis: float,
    persen_jamur: float,
) -> str:
  """Menyusun penjelasan alur proses filtering & pengolahan citra secara mengalir dan mudah dipahami."""
  # 1. Tahap praproses & filter spasial
  if filter_mode == "Median":
    tahap_filter = (
        "Setelah citra melalui proses filtering menggunakan Median Filter 3×3"
        " untuk membersihkan bintik noise sensor tanpa mengaburkan garis tepi"
    )
  elif filter_mode == "Gaussian":
    tahap_filter = (
        "Setelah citra melalui proses filtering menggunakan Gaussian Filter"
        " (smoothing) untuk menghaluskan gangguan noise pencahayaan rendah"
    )
  elif filter_mode == "Sharpen":
    tahap_filter = (
        "Setelah citra melalui proses penajaman menggunakan filter Unsharp Mask"
        " untuk mempertegas batas tepi dan detail tekstur permukaan"
    )
  else:
    tahap_filter = (
        "Setelah citra diproses langsung dari sinyal warna RGB asli (tanpa"
        " filter penghalus tambahan agar detail tekstur tetap alami)"
    )

  if pakai_clahe:
    tahap_filter += (
        " lalu dilanjutkan dengan pemerataan kontras lokal CLAHE pada kanal"
        " pencahayaan agar area bayangan terlihat lebih seimbang"
    )
  if ada_jaring:
    tahap_filter += (
        ", serta pembersihan pola jaring pelindung buah agar tidak mengganggu"
        " pembacaan kulit"
    )

  # 2. Tahap segmentasi objek
  tahap_seg = (
      f", objek dipisahkan dari latar belakang melalui segmentasi ambang Otsu"
      f" dan penyempurnaan morfologi hingga diperoleh area permukaan kulit"
      f" seluas {persen_objek:.1f}% dari citra."
  )

  # 3. Tahap analisis warna & tekstur
  if 65.0 <= mean_h <= 165.0:
    warna_teks = "hijau (klorofil)"
  elif mean_h < 30.0 or mean_h > 330.0:
    warna_teks = "merah hingga jingga"
  elif 30.0 <= mean_h < 65.0:
    warna_teks = "kuning hingga oranye"
  else:
    warna_teks = "pigmen kulit alami"

  tekstur_teks = (
      "berkerut atau bertekstur cukup kasar"
      if sobel_val > 0.25
      else "relatif halus dan merata"
  )
  fokus_teks = (
      "agak buram / kurang fokus"
      if laplacian_var < 65.0
      else ("cukup tajam" if laplacian_var < 220.0 else "sangat tajam")
  )

  tahap_ekstraksi = (
      f" Citra kemudian dikonversi ke ruang warna HSV yang menunjukkan dominasi"
      f" warna {warna_teks} dengan kepekatan {mean_s:.0f}% dan kecerahan"
      f" {mean_v:.0f}%. Dari pemindaian tepi menggunakan filter Sobel, tekstur"
      f" kulit terbaca {tekstur_teks} (indeks tepi {sobel_val:.3f}), sedangkan"
      f" pengecekan ketajaman menggunakan filter Laplacian menunjukkan foto"
      f" {fokus_teks} (skor {laplacian_var:.1f}). Terakhir, penyaringan"
      f" morfologi Black-Hat pada area kulit mendeteksi indikasi bercak"
      f" gelap/nekrosis sebesar {persen_nekrosis:.1f}% dan bercak pucat/kapang"
      f" sebesar {persen_jamur:.1f}%."
  )
  return tahap_filter + tahap_seg + tahap_ekstraksi


def _diagnosis_objek(
    jenis: str,
    status_label: str,
    prob_busuk: float,
    cnn_busuk: float,
    yakin_jenis: float,
    persen_rusak: float,
    persen_nekrosis: float,
    persen_jamur: float,
    sobel_val: float,
    filter_mode: str,
    pakai_clahe: bool,
) -> str:
  """Menyusun kesimpulan hasil analisis segar/busuk yang nyambung dengan proses pengolahan citra."""
  nama_pipeline = filter_mode + (" + CLAHE" if pakai_clahe else "")
  ringkas = (
      f"Ringkasan akhir ({nama_pipeline}): keyakinan jenis {jenis}"
      f" {yakin_jenis:.0%}, peluang busuk gabungan {prob_busuk:.0%}"
      f" (prediksi model {cnn_busuk:.0%}), bercak gelap {persen_nekrosis:.1f}%,"
      f" dan indikasi kapang {persen_jamur:.1f}%."
  )
  if status_label == "Perlu Cek Ulang":
    return (
        f"Berdasarkan hasil penyaringan citra dan pembacaan model, sampel"
        f" {jenis} berada di zona batas (peluang busuk {prob_busuk:.0%})."
        " Sebaiknya periksa ulang sisi lain permukaan buah atau ambil foto"
        " ulang dengan pencahayaan lebih merata untuk memastikan tidak ada"
        f" memar tersembunyi. {ringkas}"
    )
  if prob_busuk < 0.38 and persen_rusak < 8.0:
    return (
        f"Dari gabungan hasil pemrosesan citra dan klasifikasi model, sampel"
        f" {jenis} dinyatakan SEGAR (layak konsumsi) karena warna kulit tampak"
        " merata, tekstur permukaan masih utuh, serta hampir tidak ditemukan"
        " bercak gelap pembusukan maupun pertumbuhan jamur. Cocok langsung"
        f" dikonsumsi atau disimpan di suhu sejuk. {ringkas}"
    )
  if prob_busuk < 0.38:
    return (
        f"Dari hasil pemrosesan citra dan klasifikasi model, sampel {jenis}"
        " secara umum masih tergolong SEGAR, namun mulai terlihat sedikit"
        f" oksidasi atau memar ringan pada {persen_rusak:.1f}% area kulit."
        f" Disarankan untuk segera dikonsumsi atau diolah lebih dulu. {ringkas}"
    )
  if persen_jamur >= 4.0:
    return (
        f"Dari hasil pemrosesan citra dan klasifikasi model, sampel {jenis}"
        " dinyatakan BUSUK karena terdeteksi bercak pucat bersaturasi rendah"
        f" seluas {persen_jamur:.1f}% yang menandakan pertumbuhan jamur/kapang"
        " pada permukaan kulit. Sebaiknya segera dipisahkan agar tidak menular"
        f" ke bahan pangan lain. {ringkas}"
    )
  if sobel_val > 0.28 and persen_rusak < 14.0:
    return (
        f"Dari hasil pemrosesan citra dan klasifikasi model, sampel {jenis}"
        " dinyatakan BUSUK / MENUA karena filter tepi Sobel membaca permukaan"
        f" kulit yang berkerut cukup kuat (indeks {sobel_val:.3f}) akibat"
        " penyusutan air serta diperkuat oleh pola kerusakan sel dari model."
        f" {ringkas}"
    )
  return (
      f"Dari hasil pemrosesan citra dan klasifikasi model, sampel {jenis}"
      " dinyatakan BUSUK karena penyaringan area kulit menemukan dominasi"
      f" bercak gelap/nekrosis ({persen_nekrosis:.1f}%) dan pola kerusakan"
      " jaringan pada permukaan. Segera pisahkan dari stok buah/sayur yang"
      f" masih segar. {ringkas}"
  )


def _gambar_kotak_deteksi(gambar: Image.Image, hasil: dict) -> Image.Image:
  """Menggambar bounding box berwarna (hijau/kuning/merah) beserta label jenis komoditas dan skor kesegaran di atas citra."""
  kanvas = gambar.copy()
  draw = ImageDraw.Draw(kanvas)
  w, h = kanvas.size
  tebal = max(3, int(min(w, h) * 0.006))

  x1, y1, x2, y2 = hasil["box"]
  status_lbl = hasil["status_kondisi"]
  if status_lbl == "Busuk":
    warna_box = (200, 75, 49)
    skor_txt = f"{hasil['busuk']:.0%}"
  elif status_lbl == "Perlu Cek Ulang":
    warna_box = (217, 119, 6)
    skor_txt = f"{hasil['busuk']:.0%}"
  else:
    warna_box = (22, 48, 32)
    skor_txt = f"{1.0 - hasil['busuk']:.0%}"

  label = f"{hasil['jenis']} | {status_lbl} {skor_txt}"
  draw.rectangle([x1, y1, x2, y2], outline=warna_box, width=tebal)

  bbox_txt = draw.textbbox((0, 0), label)
  tw, th = bbox_txt[2] - bbox_txt[0], bbox_txt[3] - bbox_txt[1]
  pad_x, pad_y = 6, 4
  ly1 = max(0, y1 - th - pad_y * 2)
  ly2 = ly1 + th + pad_y * 2
  lx2 = min(w, x1 + tw + pad_x * 2)
  draw.rectangle([x1, ly1, lx2, ly2], fill=warna_box)
  draw.text((x1 + pad_x, ly1 + pad_y), label, fill=(247, 245, 238))
  return kanvas


@st.cache_resource
def muat_model():
  """Memuat model CNN MobileNetV3 (cek_segar.keras) dan daftar label kelas (kelas.json) sekali saja menggunakan cache Streamlit."""
  folder_model = Path(__file__).resolve().parent / "model"
  model = keras.models.load_model(folder_model / "cek_segar.keras")
  with open(folder_model / "kelas.json", "r", encoding="utf-8") as f:
    kelas = json.load(f)
  return model, kelas


def _crop_tengah(img: Image.Image, rasio: float = 0.85) -> Image.Image:
  """Memotong bagian tengah citra sebesar rasio tertentu (default 85%) agar fokus ke objek utama di tengah viewfinder kamera."""
  w, h = img.size
  cw, ch = max(16, int(w * rasio)), max(16, int(h * rasio))
  x1 = (w - cw) // 2
  y1 = (h - ch) // 2
  return img.crop((x1, y1, x1 + cw, y1 + ch))


def _prediksi_tta_multiview(
    model,
    img_full: Image.Image,
    crop_raw: Image.Image,
    mask_crop: np.ndarray,
    use_enhancement: bool = False,
) -> np.ndarray:
  """Menjalankan Multi-View TTA penjaga proporsi (tanpa distorsi) + multi-latar (alami, putih, gelap, abu) dengan bobot keyakinan agar sayur lonjong & warna mirip tidak mudah tertukar."""
  crop_sumber = enhance_ringan(crop_raw) if use_enhancement else crop_raw
  arr_raw = np.array(crop_sumber, dtype=np.uint8)
  b_pts = np.concatenate(
      [arr_raw[0, :], arr_raw[-1, :], arr_raw[:, 0], arr_raw[:, -1]]
  )
  warna_tepi = tuple(int(v) for v in np.median(b_pts, axis=0))

  has_fg = (
      mask_crop.shape[:2] == arr_raw.shape[:2]
      and 0.12 < float(np.mean(mask_crop)) < 0.96
  )

  # 1 & 2) Crop alami dengan padding penjaga proporsi (tidak memipihkan okra/timun/pare) + cermin horizontal
  v_nat = _pad_persegi(crop_sumber, warna_tepi, margin=1.08).resize(
      (UKURAN, UKURAN), Image.BILINEAR
  )
  v_nat_flip = ImageOps.mirror(v_nat)

  # 3 & 4) Objek terisolasi di kanvas PUTIH (selaras dengan domain latih okra/timun/kentang) — rapat & agak longgar
  arr_w = arr_raw.copy()
  if has_fg:
    arr_w[~mask_crop] = 255
  img_w = Image.fromarray(arr_w)
  v_white = _pad_persegi(img_w, (255, 255, 255), margin=1.06).resize(
      (UKURAN, UKURAN), Image.BILINEAR
  )
  v_white_zoom = _pad_persegi(img_w, (255, 255, 255), margin=1.28).resize(
      (UKURAN, UKURAN), Image.BILINEAR
  )

  # 5) Objek terisolasi di kanvas GELAP (menyeimbangkan bias latar hitam dataset pada pare/paprika/tomat)
  arr_d = arr_raw.copy()
  if has_fg:
    arr_d[~mask_crop] = 16
  img_d = Image.fromarray(arr_d)
  v_dark = _pad_persegi(img_d, (16, 16, 16), margin=1.12).resize(
      (UKURAN, UKURAN), Image.BILINEAR
  )

  # 6) Citra penuh sebagai jangkar konteks global (aman jika segmentasi Otsu terganggu tangan/meja)
  img_f = enhance_ringan(img_full) if use_enhancement else img_full
  v_full = _pad_persegi(img_f, warna_tepi, margin=1.0).resize(
      (UKURAN, UKURAN), Image.BILINEAR
  )

  batch = np.stack(
      [
          np.array(v_nat, dtype=np.float32),
          np.array(v_nat_flip, dtype=np.float32),
          np.array(v_white, dtype=np.float32),
          np.array(v_white_zoom, dtype=np.float32),
          np.array(v_dark, dtype=np.float32),
          np.array(v_full, dtype=np.float32),
      ],
      axis=0,
  )
  preds = model.predict(batch, verbose=0)
  bobot_dasar = np.array([0.22, 0.14, 0.16, 0.12, 0.14, 0.22], dtype=np.float32)
  # Pembobotan berbasis keyakinan agar sudut pandang yang bias latar tidak mengalahkan sudut pandang yang jelas
  max_p = np.max(preds, axis=1)
  bobot_eff = bobot_dasar * (0.45 + 0.55 * max_p)
  bobot_eff = bobot_eff / (float(np.sum(bobot_eff)) + 1e-8)
  return np.tensordot(bobot_eff, preds, axes=(0, 0))


# ==============================================================================
# [BAGIAN 5] PIPELINE UTAMA ANALISIS CITRA TUNGGAL (FUSI DIP + CNN MOBILENETV3)
# ==============================================================================
def analisis_citra_tunggal(
    model,
    kelas: list[str],
    gambar: Image.Image,
    ambang_dataset: float = 0.52,
    use_enhancement: bool = False,
    filter_mode: str = "Tanpa Filter",
) -> dict:
  """Menjalankan pipeline lengkap analisis 1 objek: spatial filtering, ekstraksi HSV/Sobel/Laplacian, segmentasi Otsu, Multi-View TTA CNN, dan penilaian grade kesegaran."""
  w_asli, h_asli = gambar.size

  # --- [STEP 1] Pre-processing Spatial Filter & Evaluasi Kualitas (PSNR/SSIM) ---
  gambar_proses = _terapkan_denoise(gambar, filter_mode)
  img_256 = gambar_proses.resize((256, 256), Image.BILINEAR)
  img_enh_256 = enhance_ringan(img_256) if use_enhancement else img_256
  metrik_kualitas = _metrik_kualitas(img_256, img_enh_256)

  # --- [STEP 2] Ekstraksi Fitur Warna (HSV/YCbCr) & Tekstur (Sobel/Laplacian) ---
  arr_rgb = np.array(img_256, dtype=np.uint8)
  hsv = _rgb_ke_hsv(arr_rgb)
  ycrcb = _rgb_ke_ycrcb(arr_rgb)
  gray = ycrcb[..., 0] / 255.0
  h_ch, s_ch, v_ch = hsv[..., 0], hsv[..., 1], hsv[..., 2]
  cr_ch = ycrcb[..., 1]
  mag_sobel, lap_map = _deteksi_tepi_sobel_laplacian(gray)

  # --- [STEP 3] Segmentasi Objek Utama (Otsu) & Isolasi Latar Belakang ---
  sumber_seg = gambar if filter_mode == "Sharpen" else gambar_proses
  mask_fg, (x1, y1, x2, y2) = _segmentasi_objek_utama(sumber_seg)

  mask_jaring_global = _morph_dilate((v_ch > 0.84) & (s_ch < 0.14), radius=2)
  v_blackhat = (
      cv2.morphologyEx(
          np.clip(v_ch * 255.0, 0, 255).astype(np.uint8),
          cv2.MORPH_BLACKHAT,
          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)),
      ).astype(np.float32)
      / 255.0
  )

  bw, bh = (x2 - x1), (y2 - y1)
  mx, my = int(bw * 0.06), int(bh * 0.06)
  ox1 = max(0, int((x1 - mx) / 256.0 * w_asli))
  oy1 = max(0, int((y1 - my) / 256.0 * h_asli))
  ox2 = min(w_asli, int((x2 + mx) / 256.0 * w_asli))
  oy2 = min(h_asli, int((y2 + my) / 256.0 * h_asli))

  bx1 = max(0, int(x1 / 256.0 * w_asli))
  by1 = max(0, int(y1 / 256.0 * h_asli))
  bx2 = min(w_asli, int(x2 / 256.0 * w_asli))
  by2 = min(h_asli, int(y2 / 256.0 * h_asli))

  crop_box = gambar_proses.crop((ox1, oy1, ox2, oy2))
  crop_raw, ada_jaring = _bersihkan_jaring_untuk_cnn(crop_box)
  img_full = gambar_proses.copy()

  mask_full_res = (
      np.array(
          Image.fromarray(np.uint8(mask_fg) * 255).resize(
              (w_asli, h_asli), Image.NEAREST
          )
      )
      > 127
  )
  mask_crop = mask_full_res[oy1:oy2, ox1:ox2]

  # --- [STEP 4] Multi-View TTA Inferensi CNN MobileNetV3 (Penjaga Proporsi & Multi-Latar) ---
  prob_vec = _prediksi_tta_multiview(
      model, img_full, crop_raw, mask_crop, use_enhancement=use_enhancement
  )
  hasil_cnn = simpulkan(prob_vec, kelas)

  jenis_terpilih = str(hasil_cnn["jenis"])
  p_segar_jenis, p_busuk_jenis = 0.0, 0.0
  for idx, nama_kelas in enumerate(kelas):
    bagian = nama_kelas.split("__")
    nama_ind = NAMA.get(bagian[0].lower(), bagian[0])
    if nama_ind == jenis_terpilih:
      if len(bagian) > 1 and "rotten" in bagian[1].lower():
        p_busuk_jenis += float(prob_vec[idx])
      else:
        p_segar_jenis += float(prob_vec[idx])

  total_jenis = p_segar_jenis + p_busuk_jenis
  cnn_busuk = (
      (p_busuk_jenis / total_jenis)
      if total_jenis > 1e-6
      else float(hasil_cnn["busuk"])
  )

  # --- [STEP 5] Deteksi Bercak Nekrosis (Black-Hat) & Spora Kapang/Jamur ---
  kulit_m = mask_fg & (~mask_jaring_global)
  if int(np.sum(kulit_m)) < 80:
    kulit_m = mask_fg
  kulit_interior = _morph_erode(kulit_m, radius=2)
  if int(np.sum(kulit_interior)) < 40:
    kulit_interior = kulit_m

  n_kulit = int(np.sum(kulit_m))
  v_p15 = float(np.percentile(v_ch[kulit_m], 15))
  s_med = float(np.median(s_ch[kulit_m]))
  h_med = float(np.median(h_ch[kulit_m]))
  v_med = float(np.median(v_ch[kulit_m]))

  batas_gelap = min(0.26, v_p15 * 0.70)
  if jenis_terpilih in {"Anggur", "Delima", "Kentang", "Pare", "Timun"}:
    batas_gelap = min(0.18, v_p15 * 0.60)

  hijau_sehat = (h_ch >= 60.0) & (h_ch <= 170.0) & (s_ch > 0.28)
  nek_lokal = (v_ch < batas_gelap) & (v_blackhat > 0.13)
  nek_ekstrem = (v_ch < min(0.10, batas_gelap * 0.55)) & (v_blackhat > 0.06)
  nek_m = kulit_interior & (nek_lokal | nek_ekstrem) & (~hijau_sehat)

  kilau = _morph_dilate(v_ch > 0.78, radius=3)
  jam_raw = (
      kulit_interior
      & (~nek_m)
      & (~kilau)
      & (s_ch < min(0.16, s_med * 0.38))
      & (v_ch >= max(0.50, v_med * 1.02))
      & (v_ch <= 0.78)
  )
  jam_m = (
      cv2.morphologyEx(
          jam_raw.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
      )
      > 0
  )

  n_nek = int(np.sum(nek_m))
  n_jam = int(np.sum(jam_m))
  n_rusak = int(np.sum(np.logical_or(nek_m, jam_m)))
  p_nekrosis = (n_nek / (float(n_kulit) + 1e-8)) * 100.0
  p_jamur = (n_jam / (float(n_kulit) + 1e-8)) * 100.0
  p_rusak = ((n_nek + n_jam) / (float(n_kulit) + 1e-8)) * 100.0
  sobel_obj = float(np.mean(mag_sobel[kulit_interior]))

  # --- [STEP 6] Fusi Skor Akhir (CNN + Visual Lesi) & Penentuan Grade Sortir ---
  prob_visual_busuk = float(np.clip(p_rusak / 32.0, 0.0, 1.0))
  yakin_jenis = float(hasil_cnn["yakin_jenis"])
  if ada_jaring:
    prob_busuk_akhir = float(0.45 * cnn_busuk + 0.55 * prob_visual_busuk)
  else:
    # Beri bobot lebih tinggi ke CNN MobileNetV3 (akurasi uji ~98.96%) saat keyakinan tinggi
    if yakin_jenis >= 0.85:
      bobot_cnn = 0.90
    elif yakin_jenis >= 0.70:
      bobot_cnn = 0.85
    else:
      bobot_cnn = 0.75
    campuran = bobot_cnn * cnn_busuk + (1.0 - bobot_cnn) * prob_visual_busuk
    prob_busuk_akhir = float(
        max(campuran, cnn_busuk if cnn_busuk >= 0.50 else 0.0)
    )

  if prob_busuk_akhir < 0.38:
    status_kondisi = "Segar"
    nek_m = nek_m & (v_ch < batas_gelap * 0.70)
    jam_m = np.zeros_like(mask_fg, dtype=bool)
  elif prob_busuk_akhir >= 0.50:
    status_kondisi = "Busuk"
  else:
    status_kondisi = "Perlu Cek Ulang"

  skor_segar = int(round((1.0 - prob_busuk_akhir) * 100.0))
  if status_kondisi == "Busuk" or skor_segar < 45 or p_rusak > 25.0:
    grade = "Afkir (Tidak Layak)"
  elif status_kondisi == "Perlu Cek Ulang" or skor_segar < 70 or p_rusak >= 12.0:
    grade = "Grade B (Pasar Lokal)"
  else:
    grade = "Grade A (Layak Kirim)"

  lap_var_obj = float(np.var(lap_map[kulit_m])) if n_kulit > 0 else 0.0
  mean_h_obj = float(np.mean(h_ch[kulit_m])) if n_kulit > 0 else 0.0
  mean_s_obj = float(np.mean(s_ch[kulit_m])) * 100.0 if n_kulit > 0 else 0.0
  mean_v_obj = float(np.mean(v_ch[kulit_m])) * 100.0 if n_kulit > 0 else 0.0
  persen_obj_val = (float(n_kulit) / 65536.0) * 100.0

  narasi_proses = _narasi_proses_filtering(
      filter_mode=filter_mode,
      pakai_clahe=use_enhancement,
      ada_jaring=ada_jaring,
      persen_objek=persen_obj_val,
      mean_h=mean_h_obj,
      mean_s=mean_s_obj,
      mean_v=mean_v_obj,
      sobel_val=sobel_obj,
      laplacian_var=lap_var_obj,
      persen_nekrosis=p_nekrosis,
      persen_jamur=p_jamur,
  )
  catatan_mirip = _catatan_kemiripan_visual(hasil_cnn["top_produk"][:3])

  objek_info = {
      "box": (bx1, by1, bx2, by2),
      "jenis": jenis_terpilih,
      "yakin_jenis": yakin_jenis,
      "di_bawah_ambang": yakin_jenis < ambang_dataset,
      "busuk": prob_busuk_akhir,
      "cnn_busuk": cnn_busuk,
      "status_kondisi": status_kondisi,
      "skor_segar": skor_segar,
      "grade": grade,
      "persen_rusak": float(p_rusak),
      "sobel_mean": float(sobel_obj),
      "kematangan": _estimasi_kematangan(
          jenis_terpilih, h_med, s_med, v_med, p_rusak
      ),
      "penjelasan_proses": narasi_proses,
      "catatan_kemiripan": catatan_mirip,
      "diagnosis_singkat": _diagnosis_objek(
          jenis_terpilih,
          status_kondisi,
          prob_busuk_akhir,
          cnn_busuk,
          yakin_jenis,
          p_rusak,
          p_nekrosis,
          p_jamur,
          sobel_obj,
          filter_mode,
          use_enhancement,
      ),
      "top_produk": hasil_cnn["top_produk"][:3],
  }

  vis_deteksi = _gambar_kotak_deteksi(gambar, objek_info)

  overlay_seg = arr_rgb.astype(np.float32).copy()
  overlay_seg[~kulit_m] *= 0.28
  overlay_seg[nek_m] = (
      overlay_seg[nek_m] * 0.35 + np.array([255.0, 45.0, 45.0]) * 0.65
  )
  overlay_seg[jam_m] = (
      overlay_seg[jam_m] * 0.35 + np.array([0.0, 210.0, 255.0]) * 0.65
  )
  vis_segmentasi = Image.fromarray(
      np.uint8(np.clip(overlay_seg, 0, 255))
  ).resize(gambar.size, Image.BILINEAR)

  vis_biner = Image.fromarray(np.uint8(mask_fg) * 255).resize(
      gambar.size, Image.NEAREST
  )
  sobel_norm = np.uint8(
      np.clip(
          (mag_sobel / (float(np.percentile(mag_sobel, 99)) + 1e-8)) * 255.0,
          0,
          255,
      )
  )
  vis_sobel = Image.fromarray(sobel_norm).resize(gambar.size, Image.BILINEAR)
  vis_hsv = Image.fromarray(
      np.uint8(
          np.stack(
              [h_ch / 360.0 * 255.0, s_ch * 255.0, v_ch * 255.0], axis=-1
          )
      )
  ).resize(gambar.size, Image.BILINEAR)

  return {
      "objek": objek_info,
      "n_objek": n_kulit,
      "persen_objek": (float(n_kulit) / 65536.0) * 100.0,
      "n_nekrosis": n_nek,
      "n_jamur": n_jam,
      "n_rusak": n_rusak,
      "persen_nekrosis": float(p_nekrosis),
      "persen_jamur": float(p_jamur),
      "persen_rusak": float(p_rusak),
      "sobel_mean": float(np.mean(mag_sobel[kulit_m])) if n_kulit > 0 else 0.0,
      "laplacian_var": float(np.var(lap_map[kulit_m])) if n_kulit > 0 else 0.0,
      "mean_h": float(np.mean(h_ch[kulit_m])) if n_kulit > 0 else 0.0,
      "mean_s": float(np.mean(s_ch[kulit_m])) * 100.0 if n_kulit > 0 else 0.0,
      "mean_v": float(np.mean(v_ch[kulit_m])) * 100.0 if n_kulit > 0 else 0.0,
      "mean_cr": float(np.mean(cr_ch[kulit_m])) if n_kulit > 0 else 0.0,
      "vis_deteksi": vis_deteksi,
      "vis_biner": vis_biner,
      "vis_segmentasi": vis_segmentasi,
      "vis_sobel": vis_sobel,
      "vis_hsv": vis_hsv,
      "metrik": metrik_kualitas,
      "filter_mode": filter_mode,
      "hist_rgb": [
          np.histogram(arr_rgb[..., 0][kulit_m], bins=64, range=(0, 256))[0],
          np.histogram(arr_rgb[..., 1][kulit_m], bins=64, range=(0, 256))[0],
          np.histogram(arr_rgb[..., 2][kulit_m], bins=64, range=(0, 256))[0],
      ],
  }


if not (FOLDER / "cek_segar.keras").exists() or not (
    FOLDER / "kelas.json"
).exists():
  st.warning(
      "Model belum ada. Jalankan `python train.py` dulu, lalu muat ulang halaman"
      " ini."
  )
  st.stop()


# ==============================================================================
# [BAGIAN 6] ANTARMUKA PENGGUNA (UI STREAMLIT) — KONTROL PIPELINE & VIEWPORT
# ==============================================================================
col_kiri, col_kanan = st.columns([5, 7], gap="large")

with col_kiri:
  with st.container(key="left_lab_card"):
    st.markdown(
        _html_bersih("""
        <div class="vp-header">
          <span class="vp-label">
            <svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="3"/><path d="M3 7V5a2 2 0 0 1 2-2h2M17 3h2a2 2 0 0 1 2 2v2M21 17v2a2 2 0 0 1-2 2h-2M7 21H5a2 2 0 0 1-2-2v-2"/></svg>
            SPATIAL FILTER VIEWPORT
          </span>
          <span class="vp-badge">Single-Object Lab</span>
        </div>
        """),
        unsafe_allow_html=True,
    )

    viewport_slot = st.empty()
    layer_control_slot = st.container()

    sumber = st.segmented_control(
        "Sumber Akuisisi Citra",
        ["🖼️ Upload Galeri", "📷 Scan Kamera"],
        default="🖼️ Upload Galeri",
        key="sumber_foto",
    )
    if sumber is None:
      sumber = "🖼️ Upload Galeri"

    if sumber == "📷 Scan Kamera":
      berkas = _render_kamera_belakang()
    else:
      berkas = st.file_uploader(
          "Unggah foto buah atau sayur (JPG / PNG)",
          type=["jpg", "jpeg", "png"],
          label_visibility="collapsed",
      )

    # Kontrol pilihan filter spasial (Tanpa Filter, Median, Gaussian, Sharpen)
    filter_mode = st.segmented_control(
        "Pipeline Penapisan Citra (Spatial Filter)",
        ["Tanpa Filter", "Median", "Gaussian", "Sharpen"],
        default="Tanpa Filter",
        help="Pilih metode penapisan piksel sebelum citra diekstrak dan diklasifikasikan.",
    )
    if filter_mode is None:
      filter_mode = "Tanpa Filter"

    pakai_enhancement = st.toggle(
        "Enhancement Kontras CLAHE (Kanal L - LAB)",
        value=False,
        help="Meningkatkan kontras lokal pada kanal Luminance (L) ruang warna LAB.",
    )

    k_info = _info_kernel(filter_mode, pakai_enhancement)
    st.markdown(
        _html_bersih(f"""
        <div class="kernel-panel">
          <div class="kernel-head">
            <span class="kernel-head-title">Fungsi &amp; Kegunaan Spatial Filter Aktif</span>
            <span class="kernel-head-dim">{html.escape(k_info['dim'])}</span>
          </div>
          <div class="kernel-body">
            <div class="kernel-matrix-box">{html.escape(k_info['matrix'])}</div>
            <div>
              <div class="kernel-desc-title">{html.escape(k_info['title'])}</div>
              <div class="kernel-desc-text">{html.escape(k_info['desc'])}</div>
              <div class="kernel-desc-text" style="margin-top:0.25rem;color:#163020;font-weight:500;">{html.escape(k_info['use'])}</div>
            </div>
          </div>
        </div>
        """),
        unsafe_allow_html=True,
    )

    with st.expander("Panduan Lengkap Semua Mode Filter Spasial"):
      st.markdown("""
- **Tanpa Filter:** Memakai sinyal warna RGB asli tanpa filter tambahan. Paling akurat untuk foto yang sudah tajam dan cukup cahaya.
- **Median (3×3):** Menghapus bintik noise tajam (*salt-and-pepper*) atau debu sensor kamera tanpa membuat tepi objek buram.
- **Gaussian (σ=1.1):** Menghaluskan derau bintik akibat pencahayaan rendah agar tekstur kulit terbaca lebih stabil.
- **Sharpen (Unsharp Mask):** Mempertegas batas tepi dan bercak pada foto yang agak kabur atau kurang fokus.
- **CLAHE (Kanal L - LAB):** Menyeimbangkan kontras lokal pada foto yang terlalu gelap agar bercak memar atau jamur di area bayangan terlihat jelas.
      """)

    ambang_dataset = st.slider(
        "Ambang Keyakinan Model",
        min_value=0.35,
        max_value=0.90,
        value=0.52,
        step=0.03,
        help="Menampilkan peringatan jika keyakinan klasifikasi jenis di bawah ambang ini.",
    )

    with st.expander(f"Daftar {len(JENIS_DATASET)} Komoditas dalam Dataset"):
      st.write(", ".join(JENIS_DATASET))


with col_kanan:
  with st.container(key="right_report_card"):
    report_slot = st.empty()
    download_slot = st.empty()


gambar = None
gagal_baca = False
hasil_scan = None
durasi = 0.0

if berkas is not None:
  try:
    gambar = ImageOps.exif_transpose(Image.open(berkas)).convert("RGB")
  except (UnidentifiedImageError, OSError):
    gagal_baca = True

if berkas is None:
  viewport_slot.markdown(
      _html_bersih("""
      <div class="viewport-frame viewport-empty">
        <div class="viewport-empty-icon">
          <svg viewBox="0 0 24 24" width="24" height="24" fill="none" stroke="currentColor" stroke-width="2"><path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/><circle cx="12" cy="13" r="4"/></svg>
        </div>
        <h4>Belum Ada Sampel Citra</h4>
        <p>Unggah foto atau gunakan kamera di bawah untuk memulai konvolusi kernel &amp; klasifikasi kesegaran.</p>
        <div class="reticle-overlay">
          <div class="reticle-row">
            <span class="corner-tl"></span>
            <span class="reticle-pill">MODE: STANDBY (RGB 24-BIT)</span>
            <span class="corner-tr"></span>
          </div>
          <div class="reticle-row bottom">
            <span class="corner-bl"></span>
            <span class="reticle-hint">1 objek utama · latar bersih</span>
            <span class="corner-br"></span>
          </div>
        </div>
      </div>
      """),
      unsafe_allow_html=True,
  )
elif gagal_baca or gambar is None:
  viewport_slot.error("File gambar tidak dapat dibaca. Gunakan format JPG atau PNG yang valid.")
else:
  viewport_slot.markdown(_skeleton_viewport_html(), unsafe_allow_html=True)
  report_slot.markdown(_skeleton_laporan_html(), unsafe_allow_html=True)

  mulai = time.perf_counter()
  model, kelas = muat_model()
  hasil_scan = analisis_citra_tunggal(
      model,
      kelas,
      gambar,
      ambang_dataset=ambang_dataset,
      use_enhancement=pakai_enhancement,
      filter_mode=filter_mode,
  )
  durasi = time.perf_counter() - mulai

  # Kontrol Layer Visualisasi Viewport + Keterangan Fungsi & Kegunaan
  with layer_control_slot:
    mode_view = st.segmented_control(
        "Layer Visualisasi Viewport",
        [
            "Lokalisasi CNN",
            "Citra Asli",
            "Tepi Sobel",
            "Segmentasi Lesi",
            "Biner Otsu",
            "Ruang HSV",
        ],
        default="Lokalisasi CNN",
        key="viewport_layer",
    )
    if mode_view is None:
      mode_view = "Lokalisasi CNN"

    info_vp = _info_layer_viewport(mode_view)
    st.markdown(
        _html_bersih(f"""
        <div class="info-guide-box">
          <div class="info-guide-head">
            <span class="info-guide-title">Layer Aktif: {html.escape(mode_view)}</span>
            <span class="info-guide-tag">{html.escape(info_vp['kode'])}</span>
          </div>
          <p class="info-guide-text"><strong>Fungsi:</strong> {html.escape(info_vp['fungsi'])}</p>
          <span class="info-guide-use"><strong>Kegunaan:</strong> {html.escape(info_vp['guna'])}</span>
        </div>
        """),
        unsafe_allow_html=True,
    )

    with st.expander("Ringkasan Fungsi 6 Layer Visualisasi Viewport"):
      st.markdown("""
- **Lokalisasi CNN:** Menampilkan kotak deteksi objek beserta jenis komoditas, status Segar/Busuk, dan skor keyakinan akhir.
- **Citra Asli:** Menampilkan foto input mentah sebelum diberi anotasi atau masker warna.
- **Tepi Sobel:** Mendeteksi garis kontur dan tekstur kerutan kulit akibat dehidrasi atau kerusakan permukaan.
- **Segmentasi Lesi:** Menyoroti area bercak gelap/nekrosis (**Merah**) dan indikasi kapang/jamur (**Biru**) pada permukaan kulit.
- **Biner Otsu:** Menampilkan masker pemisahan objek utama (putih) dari latar belakang (hitam) secara otomatis.
- **Ruang HSV:** Memetakan komponen warna (Hue), kepekatan (Saturation), dan kecerahan (Value) untuk melihat perubahan pigmen kulit.
      """)

  peta_img = {
      "Lokalisasi CNN": (hasil_scan["vis_deteksi"], "MODE: DETEKSI OBJEK & BOUNDING BOX"),
      "Citra Asli": (gambar, f"MODE: CITRA INPUT ({filter_mode.upper()})"),
      "Tepi Sobel": (hasil_scan["vis_sobel"], "FILTER TEPI SOBEL (TEKSTUR & KERUTAN)"),
      "Segmentasi Lesi": (hasil_scan["vis_segmentasi"], "SEGMENTASI NEKROSIS (MERAH) & KAPANG (BIRU)"),
      "Biner Otsu": (hasil_scan["vis_biner"], "SEGMENTASI OTSU + MORFOLOGI"),
      "Ruang HSV": (hasil_scan["vis_hsv"], "KONVERSI RUANG WARNA HSV"),
  }
  img_tampil, badge_vp = peta_img[mode_view]
  b64_vp = _gambar_ke_base64(img_tampil, max_w=760)
  viewport_slot.markdown(
      _html_bersih(f"""
      <div class="viewport-frame">
        <img src="data:image/jpeg;base64,{b64_vp}" alt="Viewport Citra" />
        <div class="reticle-overlay">
          <div class="reticle-row">
            <span class="corner-tl"></span>
            <span class="reticle-pill">{html.escape(badge_vp)}</span>
            <span class="corner-tr"></span>
          </div>
          <div class="reticle-row bottom">
            <span class="corner-bl"></span>
            <span class="reticle-hint">{gambar.width}×{gambar.height} px · {html.escape(filter_mode)}</span>
            <span class="corner-br"></span>
          </div>
        </div>
      </div>
      """),
      unsafe_allow_html=True,
  )


# ==============================================================================
# [BAGIAN 7] PANEL LAPORAN DIAGNOSTIK, PERINGATAN BLUR/SHARPEN & EKSPOR CSV
# ==============================================================================
if hasil_scan is None:
  report_slot.markdown(
      _html_bersih(f"""
      <div class="report-top">
        <div>
          <div class="report-category">LABORATORIUM DIAGNOSTIK • MENUNGGU SAMPEL</div>
          <h2 class="report-title">Laporan Analisis Kesegaran</h2>
        </div>
        <div class="status-pill status-fresh">
          <span class="status-dot dot-fresh"></span>
          <div>
            <span class="status-label">Sistem Siap</span>
            <span class="status-conf">Akurasi Uji: {_AKURASI_MODEL}</span>
          </div>
        </div>
      </div>
      <div class="bento-metrics">
        <div class="bento-box">
          <div class="bento-box-label">Indeks Kesegaran</div>
          <div class="bento-box-val">— <small>/ 100</small></div>
          <div class="bento-box-sub">Skor gabungan CNN &amp; morfologi kulit</div>
        </div>
        <div class="bento-box">
          <div class="bento-box-label">Keputusan Sortir</div>
          <div class="bento-box-val" style="font-size:1.35rem;">Siap Uji</div>
          <div class="bento-box-sub">Grade A / Grade B / Afkir</div>
        </div>
        <div class="bento-box">
          <div class="bento-box-label">Area Kerusakan</div>
          <div class="bento-box-val">0.0<small>%</small></div>
          <div class="bento-box-sub">Deteksi nekrosis &amp; spora kapang</div>
        </div>
      </div>
      <div class="rec-box">
        <div class="rec-icon">
          <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 2v4M12 18v4M4.93 4.93l2.83 2.83M16.24 16.24l2.83 2.83M2 12h4M18 12h4M4.93 19.07l2.83-2.83M16.24 7.76l2.83-2.83"/></svg>
        </div>
        <div>
          <h4 class="rec-title">Panduan Akuisisi Sampel Optimal</h4>
          <p class="rec-text">
            Arahkan kamera atau unggah foto <strong>1 objek buah/sayur utama</strong> dengan pencahayaan merata dan latar belakang kontras agar segmentasi Otsu serta ekstraksi ciri warna HSV berjalan presisi.
          </p>
        </div>
      </div>
      """),
      unsafe_allow_html=True,
  )
else:
  obj = hasil_scan["objek"]
  status_lbl = obj["status_kondisi"]
  if status_lbl == "Busuk":
    pill_cls, dot_cls = "status-rotten", "dot-rotten"
    kondisi_judul = "Tidak Layak / Busuk"
  elif status_lbl == "Perlu Cek Ulang":
    pill_cls, dot_cls = "status-warn", "dot-warn"
    kondisi_judul = "Perlu Cek Ulang"
  else:
    pill_cls, dot_cls = "status-fresh", "dot-fresh"
    kondisi_judul = "Prima & Segar"

  peringatan_html = ""
  if obj["di_bawah_ambang"]:
    peringatan_html += f"""
    <div class="warn-banner">
      <strong>Peringatan Ambang Keyakinan:</strong> Keyakinan jenis (<strong>{obj['yakin_jenis']:.0%}</strong>) berada di bawah ambang <strong>{ambang_dataset:.0%}</strong>. Pastikan hanya ada satu objek yang jelas dengan pencahayaan merata.
    </div>
    """

  if hasil_scan["laplacian_var"] < 65.0:
    peringatan_html += f"""
    <div class="warn-banner">
      <strong>Citra Terdeteksi Kurang Fokus (Skor Ketajaman Laplacian: {hasil_scan['laplacian_var']:.1f}):</strong> Setelah diperiksa dengan filter deteksi ketajaman Laplacian, detail tekstur kulit dan tepi bercak tampak agak buram. Coba aktifkan filter <strong>Sharpen</strong> atau ambil ulang foto dengan fokus lebih tajam.
    </div>
    """

  if filter_mode == "Sharpen" and hasil_scan["laplacian_var"] > 250.0:
    peringatan_html += f"""
    <div class="warn-banner">
      <strong>Citra Sudah Cukup Tajam (Skor Ketajaman Laplacian: {hasil_scan['laplacian_var']:.1f}):</strong> Filter <strong>Sharpen</strong> sebaiknya hanya dipakai saat foto terlihat buram. Untuk foto yang sudah tajam seperti ini, mode <strong>Tanpa Filter</strong> biasanya memberi hasil paling akurat.
    </div>
    """

  if obj.get("catatan_kemiripan"):
    peringatan_html += f"""
    <div class="warn-banner">
      <strong>Info Kemiripan Komoditas:</strong> {html.escape(obj['catatan_kemiripan'])}
    </div>
    """

  hue_val = hasil_scan["mean_h"]
  if 65.0 <= hue_val <= 165.0:
    hue_note = "Dominan Hijau (Klorofil)"
  elif hue_val < 65.0 or hue_val > 330.0:
    hue_note = "Merah/Kuning (Karoten)"
  else:
    hue_note = "Spektrum Pigmen Alami"

  edge_note = (
      "Tekstur berkerut / kasar"
      if hasil_scan["sobel_mean"] > 0.25
      else "Permukaan relatif halus"
  )
  integritas_sehat = max(0.0, min(100.0, 100.0 - hasil_scan["persen_rusak"]))
  ssim_pct = max(0.0, min(100.0, hasil_scan["metrik"]["ssim"] * 100.0))
  yakin_pct = max(0.0, min(100.0, obj["yakin_jenis"] * 100.0))
  kandidat_top = "  •  ".join(
      f"{html.escape(j)} ({p:.0%})" for j, p in obj["top_produk"]
  )
  svg_hist = _svg_histogram_rgb(hasil_scan["hist_rgb"])

  report_slot.markdown(
      _html_bersih(f"""
      {peringatan_html}
      <div class="report-top">
        <div>
          <div class="report-category">KOMODITAS TERDETEKSI • MOBILENETV3 • {durasi:.2f} DETIK</div>
          <h2 class="report-title">{html.escape(obj['jenis'])}</h2>
        </div>
        <div class="status-pill {pill_cls}">
          <span class="status-dot {dot_cls}"></span>
          <div>
            <span class="status-label">{html.escape(kondisi_judul)}</span>
            <span class="status-conf">Keyakinan Jenis: {obj['yakin_jenis']:.1%}</span>
          </div>
        </div>
      </div>

      <div class="bento-metrics">
        <div class="bento-box">
          <div class="bento-box-label">Indeks Kesegaran</div>
          <div class="bento-box-val">{obj['skor_segar']} <small>/ 100</small></div>
          <div class="progress-track">
            <div class="progress-fill" style="width:{max(4, min(100, obj['skor_segar']))}%;"></div>
          </div>
        </div>
        <div class="bento-box">
          <div class="bento-box-label">Keputusan Sortir</div>
          <div class="bento-box-val" style="font-size:1.25rem;">{html.escape(obj['grade'])}</div>
          <div class="bento-box-sub">Kematangan: {html.escape(obj['kematangan'])}</div>
        </div>
        <div class="bento-box">
          <div class="bento-box-label">Area Kerusakan</div>
          <div class="bento-box-val">{obj['persen_rusak']:.1f}<small>%</small></div>
          <div class="bento-box-sub">Nekrosis {hasil_scan['persen_nekrosis']:.1f}% • Kapang {hasil_scan['persen_jamur']:.1f}%</div>
        </div>
      </div>

      <div class="telemetry-section">
        <div class="telemetry-head">
          <span class="telemetry-title">Telemetri Ekstraksi Matriks Piksel (Real-Time)</span>
          <span class="telemetry-res">Resolusi Sampel: 256×256 px</span>
        </div>
        <div class="telemetry-grid">
          <div class="tele-card">
            <span class="tele-code">Warna Kulit (HSV)</span>
            <span class="tele-val">H:{hasil_scan['mean_h']:.0f}° S:{hasil_scan['mean_s']:.0f}% V:{hasil_scan['mean_v']:.0f}%</span>
            <span class="tele-note">{hue_note}</span>
          </div>
          <div class="tele-card">
            <span class="tele-code">Tekstur Tepi (Sobel)</span>
            <span class="tele-val">{hasil_scan['sobel_mean']:.3f}</span>
            <span class="tele-note">{edge_note}</span>
          </div>
          <div class="tele-card">
            <span class="tele-code">Ketajaman (Laplacian)</span>
            <span class="tele-val">{hasil_scan['laplacian_var']:.1f}</span>
            <span class="tele-note">Indeks fokus detail tepi</span>
          </div>
          <div class="tele-card">
            <span class="tele-code">Area Objek (Otsu)</span>
            <span class="tele-val">{hasil_scan['persen_objek']:.1f}%</span>
            <span class="tele-note">{hasil_scan['n_objek']:,} px valid</span>
          </div>
        </div>
        <div class="hist-box">
          <div class="hist-head">
            <span>Distribusi Histogram Warna RGB Permukaan (0–255)</span>
            <span>PSNR: {hasil_scan['metrik']['psnr']:.1f} dB</span>
          </div>
          {svg_hist}
        </div>
      </div>

      <div class="param-section">
        <div class="param-head">
          <h4>Parameter Morfologi &amp; Visual</h4>
          <span class="telemetry-res">Korelasi Biologis &amp; Spektral</span>
        </div>
        <div class="param-row">
          <div class="param-top">
            <span>Keyakinan Klasifikasi Komoditas (CNN MobileNetV3)</span>
            <span>{yakin_pct:.1f}%</span>
          </div>
          <div class="param-bar"><div class="param-fill" style="width:{yakin_pct:.1f}%;"></div></div>
          <span class="param-note">Kandidat teratas: {kandidat_top}</span>
        </div>
        <div class="param-row">
          <div class="param-top">
            <span>Integritas Jaringan Epidermis Sehat</span>
            <span>{integritas_sehat:.1f}%</span>
          </div>
          <div class="param-bar"><div class="param-fill" style="width:{integritas_sehat:.1f}%;"></div></div>
          <span class="param-note">Rasio piksel kulit bebas nekrosis maupun spora jamur</span>
        </div>
        <div class="param-row">
          <div class="param-top">
            <span>Kemiripan Struktur Citra (SSIM)</span>
            <span>{ssim_pct:.1f}%</span>
          </div>
          <div class="param-bar"><div class="param-fill" style="width:{ssim_pct:.1f}%;"></div></div>
          <span class="param-note">Filter aktif: {html.escape(filter_mode)} • CLAHE: {'Aktif' if pakai_enhancement else 'Nonaktif'}</span>
        </div>
      </div>

      <div class="info-guide-box" style="margin-bottom:0.85rem;">
        <div class="info-guide-head">
          <span class="info-guide-title">Penjelasan Proses Filtering &amp; Pengolahan Citra</span>
          <span class="info-guide-tag">{html.escape(filter_mode)}{' + CLAHE' if pakai_enhancement else ''}</span>
        </div>
        <p class="info-guide-text">{html.escape(obj['penjelasan_proses'])}</p>
      </div>

      <div class="rec-box">
        <div class="rec-icon">
          <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2"><path d="M9 12l2 2 4-4"/><circle cx="12" cy="12" r="10"/></svg>
        </div>
        <div style="flex:1;">
          <h4 class="rec-title">Kesimpulan Kondisi &amp; Rekomendasi Penanganan</h4>
          <p class="rec-text">{html.escape(obj['diagnosis_singkat'])}</p>
          <div class="rec-top3">Top-3 Kandidat Jenis: {kandidat_top}</div>
        </div>
      </div>
      """),
      unsafe_allow_html=True,
  )

  buf_csv = io.StringIO()
  penulis = csv.writer(buf_csv)
  penulis.writerow([
      "Jenis", "Grade", "Kondisi", "Skor segar", "Area rusak (%)",
      "Kematangan", "Keyakinan jenis", "Filter aktif",
      "Proses Filtering & Pengolahan Citra", "Kesimpulan & Rekomendasi",
  ])
  penulis.writerow([
      obj["jenis"], obj["grade"], obj["status_kondisi"], obj["skor_segar"],
      f"{obj['persen_rusak']:.2f}", obj["kematangan"],
      f"{obj['yakin_jenis']:.3f}", filter_mode,
      obj["penjelasan_proses"], obj["diagnosis_singkat"],
  ])
  with download_slot.container():
    st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)
    st.download_button(
        "Unduh Laporan Diagnostik (CSV)",
        data=buf_csv.getvalue().encode("utf-8"),
        file_name=f"ceksegar_hasil_{time.strftime('%Y%m%d_%H%M')}.csv",
        mime="text/csv",
        use_container_width=False,
    )


# ==============================================================================
# [BAGIAN 8] TAB ANALISIS MENDALAM (VISUALISASI PIPELINE, RUMUS, HSV & METRIK)
# ==============================================================================
if hasil_scan is not None:
  obj = hasil_scan["objek"]
  st.markdown("<div style='height:1.5rem;'></div>", unsafe_allow_html=True)
  tab1, tab2, tab3, tab4 = st.tabs([
      "Visualisasi Pipeline Citra",
      "Materi & Rumus Pengolahan Citra",
      "Ruang Warna HSV & Histogram",
      "Filter & Metrik Kualitas",
  ])

  with tab1:
    c1, c2 = st.columns(2)
    c1.image(
        hasil_scan["vis_deteksi"],
        caption=f"1. Lokalisasi Objek ({obj['jenis']} — {obj['status_kondisi']})",
        width="stretch",
    )
    c2.image(
        hasil_scan["vis_biner"],
        caption="2. Segmentasi Biner Otsu + Morfologi Closing",
        width="stretch",
    )
    c3, c4 = st.columns(2)
    c3.image(
        hasil_scan["vis_segmentasi"],
        caption="3. Segmentasi Kerusakan (Merah: Nekrosis, Biru: Kapang)",
        width="stretch",
    )
    c4.image(
        hasil_scan["vis_sobel"],
        caption="4. Deteksi Tepi Sobel (Tekstur & Kerutan)",
        width="stretch",
    )

  with tab2:
    st.subheader("1. Segmentasi Objek Utama & Morfologi")
    st.markdown("""
1. **Gaussian Smoothing & Thresholding Otsu:** Menghaluskan tekstur frekuensi tinggi dan memisahkan area buah dari latar belakang pada kanal Saturasi ($S$) serta jarak warna latar.
2. **Operasi Morfologi (*Closing & Opening*):** Menutup lubang kecil pada masker biner objek sekaligus membersihkan derau latar.
3. **Foam-Net Color Inpainting:** Mengisi pola kisi jaring pelindung (bila ada) dengan warna median kulit buah sebelum diklasifikasikan oleh CNN.
    """)
    st.subheader("2. Perhitungan Persentase Luas Kerusakan Jaringan")
    st.latex(
        r"P_{\text{rusak}} = \frac{N_{\text{nekrosis}} + N_{\text{jamur}}}{N_{\text{kulit}}} \times 100\%"
    )
    st.markdown(f"""
- **Total Piksel Permukaan Buah Valid ($N_{{\\text{{kulit}}}}$):** `{hasil_scan['n_objek']:,}` piksel ({hasil_scan['persen_objek']:.1f}% dari citra $256 \\times 256$)
- **Piksel Bercak Nekrosis ($N_{{\\text{{nekrosis}}}}$):** `{hasil_scan['n_nekrosis']:,}` piksel ({hasil_scan['persen_nekrosis']:.2f}%)
- **Piksel Kapang / Jamur ($N_{{\\text{{jamur}}}}$):** `{hasil_scan['n_jamur']:,}` piksel ({hasil_scan['persen_jamur']:.2f}%)
- **Persentase Area Rusak Total ($P_{{\\text{{rusak}}}}$):** **`{hasil_scan['persen_rusak']:.2f}%`**
    """)
    st.subheader("3. Ekstraksi Tekstur Konvolusi Sobel & Varians Laplacian")
    st.latex(
        r"\bar{G}_{\text{Sobel}} = \frac{1}{N_{\text{kulit}}} \sum_{(x,y) \in \text{Kulit}} \sqrt{G_x(x,y)^2 + G_y(x,y)^2}"
    )
    st.markdown(f"""
- **Rata-rata Gradien Sobel ($\\bar{{G}}_{{\\text{{Sobel}}}}$):** `{hasil_scan['sobel_mean']:.4f}`
- **Varians Laplacian ($\\sigma^2_{{\\text{{Lap}}}}$):** `{hasil_scan['laplacian_var']:.2f}`
    """)

  with tab3:
    col_hsv, col_stat = st.columns([1.1, 1])
    with col_hsv:
      st.image(
          hasil_scan["vis_hsv"],
          caption="Representasi Ruang Warna HSV",
          width="stretch",
      )
    with col_stat:
      st.markdown("**Statistik Rata-rata Piksel Permukaan Buah:**")
      st.table({
          "Komponen": [
              "Hue (H)",
              "Saturation (S)",
              "Value / Kecerahan (V)",
              "Krominansi Merah (Cr)",
          ],
          "Nilai": [
              f"{hasil_scan['mean_h']:.1f}°",
              f"{hasil_scan['mean_s']:.1f}%",
              f"{hasil_scan['mean_v']:.1f}%",
              f"{hasil_scan['mean_cr']:.1f}",
          ],
      })
    st.markdown("**Distribusi Histogram Intensitas RGB (Permukaan Buah Valid):**")
    st.area_chart(
        {
            "Merah (R)": hasil_scan["hist_rgb"][0],
            "Hijau (G)": hasil_scan["hist_rgb"][1],
            "Biru (B)": hasil_scan["hist_rgb"][2],
        },
        color=["#C84B31", "#2D5A3F", "#D97706"],
    )

  with tab4:
    metrik = hasil_scan["metrik"]
    dasar = gambar.resize((256, 256), Image.BILINEAR)
    citra_median = dasar.filter(ImageFilter.MedianFilter(size=3))
    citra_gauss = dasar.filter(ImageFilter.GaussianBlur(radius=1.1))
    citra_clahe = enhance_ringan(dasar)

    m1, m2, m3 = st.columns(3)
    m1.metric("MSE (asli vs CLAHE)", f"{metrik['mse']:.1f}")
    m2.metric("PSNR", f"{metrik['psnr']:.2f} dB")
    m3.metric("SSIM", f"{metrik['ssim']:.3f}")

    k1, k2, k3, k4 = st.columns(4)
    k1.image(dasar, caption="Asli 256×256", width="stretch")
    k2.image(citra_median, caption="Median 3×3", width="stretch")
    k3.image(citra_gauss, caption="Gaussian σ=1.1", width="stretch")
    k4.image(citra_clahe, caption="CLAHE (kanal L)", width="stretch")

    baris_metrik = []
    for nama_filter, citra in [
        ("Median 3×3", citra_median),
        ("Gaussian σ=1.1", citra_gauss),
        ("CLAHE", citra_clahe),
    ]:
      mm = _metrik_kualitas(dasar, citra)
      baris_metrik.append({
          "Filter": nama_filter,
          "MSE": f"{mm['mse']:.2f}",
          "PSNR (dB)": f"{mm['psnr']:.2f}",
          "SSIM": f"{mm['ssim']:.3f}",
      })
    st.table(baris_metrik)


# ==============================================================================
# [BAGIAN 9] KATALOG CONTOH DATASET, ARSITEKTUR SISTEM & FOOTER
# ==============================================================================
CONTOH_DIR = FOLDER.parent / "contoh"


def _contoh_b64(rel: str) -> str:
  """Membaca file gambar contoh dataset dari disk dan mengonversinya menjadi string base64."""
  try:
    return base64.b64encode((CONTOH_DIR.parent / rel).read_bytes()).decode("ascii")
  except Exception:
    return ""


def _kartu_contoh(item: dict, kind: str) -> str:
  """Membuat kartu HTML satu sampel komoditas (segar atau busuk) untuk galeri katalog dataset."""
  rel = item.get(kind)
  src = _contoh_b64(rel) if rel else ""
  nama = html.escape(str(item.get("nama", item.get("kelas", ""))))
  label, tag_cls = (
      ("Layak konsumsi · Segar", "tag-segar")
      if kind == "segar"
      else ("Tidak layak · Busuk", "tag-busuk")
  )
  img = (
      f'<img src="data:image/jpeg;base64,{src}" alt="{nama} — {label}"/>'
      if src
      else '<div style="aspect-ratio:1/1;display:grid;place-items:center;background:#EFECE2;border-radius:10px;">🌿</div>'
  )
  return (
      f'<div class="contoh-card">{img}'
      f'<div class="contoh-nama">{nama}</div>'
      f'<span class="contoh-tag {tag_cls}">{label}</span></div>'
  )


def _contoh_html() -> str:
  """Menyusun blok HTML lengkap bagian katalog perbandingan contoh buah & sayur segar vs busuk."""
  try:
    katalog = json.loads((CONTOH_DIR / "katalog.json").read_text(encoding="utf-8"))
  except Exception:
    return ""
  segar_cards = "".join(_kartu_contoh(it, "segar") for it in katalog if it.get("segar"))
  busuk_cards = "".join(_kartu_contoh(it, "busuk") for it in katalog if it.get("busuk"))
  if not segar_cards and not busuk_cards:
    return ""
  return f"""
  <section class="contoh-section">
    <div class="contoh-header">
      <div>
        <span class="arch-kicker">SAMPEL UJI KALIBRASI DATASET</span>
        <h3>Contoh buah &amp; sayur: segar vs busuk</h3>
      </div>
      <span class="vp-badge">{len(katalog)} Jenis Komoditas · Dataset Lokal</span>
    </div>
    <div class="contoh-split">
      <div class="contoh-col contoh-col-segar">
        <h4>Layak Konsumsi (Segar)</h4>
        <div class="contoh-grid">{segar_cards}</div>
      </div>
      <div class="contoh-col contoh-col-busuk">
        <h4>Tidak Layak Konsumsi (Busuk)</h4>
        <div class="contoh-grid">{busuk_cards}</div>
      </div>
    </div>
  </section>
  """


st.markdown(
    _html_bersih("""
    <section class="arch-section">
      <span class="arch-kicker">ARSITEKTUR PENGOLAHAN CITRA</span>
      <h2 class="arch-title">Implementasi Algoritma Pengolahan Citra pada Kualitas Pangan.</h2>
      <div class="arch-grid">
        <div class="arch-card">
          <div class="arch-badge" style="background:rgba(22,48,32,0.1);color:#163020;">Tahap 01</div>
          <h4>Restorasi &amp; Filter Spasial</h4>
          <p>Menggunakan <strong>Gaussian Filter</strong> dan <strong>Median Filter</strong> untuk mereduksi derau, <strong>Unsharp Mask</strong> untuk penajaman tepi, serta <strong>CLAHE</strong> pada kanal pencahayaan LAB.</p>
        </div>
        <div class="arch-card">
          <div class="arch-badge" style="background:rgba(217,119,6,0.14);color:#D97706;">Tahap 02</div>
          <h4>Analisis Ruang Warna HSV</h4>
          <p>Mengonversi warna RGB ke model <strong>HSV (Hue, Saturation, Value)</strong> untuk membaca perubahan pigmen kulit dari warna segar menuju bercak gelap pembusukan.</p>
        </div>
        <div class="arch-card">
          <div class="arch-badge" style="background:rgba(200,75,49,0.14);color:#C84B31;">Tahap 03</div>
          <h4>Deteksi Tepi &amp; Segmentasi</h4>
          <p>Filter tepi <strong>Sobel</strong> dan <strong>Laplacian</strong> membaca kerutan serta ketajaman fokus, lalu <strong>Segmentasi Otsu</strong> dan <strong>Black-Hat</strong> memisahkan objek serta bercak kerusakan.</p>
        </div>
        <div class="arch-card">
          <div class="arch-badge" style="background:rgba(45,90,63,0.14);color:#2D5A3F;">Tahap 04</div>
          <h4>Klasifikasi MobileNetV3</h4>
          <p>Menggabungkan ciri morfologi permukaan (area rusak &amp; kapang) dengan klasifikasi jaringan saraf <strong>MobileNetV3</strong> multi-latar untuk keputusan sortir akhir.</p>
        </div>
      </div>
    </section>
    """),
    unsafe_allow_html=True,
)

_contoh_markup = _contoh_html()
if _contoh_markup:
  st.markdown(_html_bersih(_contoh_markup), unsafe_allow_html=True)

st.markdown(
    _html_bersih("""
    <div class="botaniq-footer">
      <div><strong>Cek Segar.</strong> — Sistem Inspeksi Kualitas Pangan &amp; Laboratorium Pengolahan Citra Digital.</div>
      <div>CNN MobileNetV3 • Spatial Filtering, HSV, Sobel, Thresholding Otsu &amp; Metrik PSNR/SSIM.</div>
    </div>
    """),
    unsafe_allow_html=True,
)