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
    --paper: #F7F5EE;
    --cream: #EFECE2;
    --cream-soft: rgba(239, 236, 226, 0.68);
    --surface: #FCFBF7;
    --forest: #163020;
    --moss: #2D5A3F;
    --brand-2: #2E6F40;
    --citrus: #D97706;
    --clay: #C84B31;
    --ink: #1A241E;
    --muted: #5C665F;
    --line: #DCD7C9;
    --line-strong: rgba(24, 26, 23, 0.2);
    --font-serif: 'Fraunces', Georgia, serif;
    --font-sans: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    --font-mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
}

/* ---------- Dasar & Tipografi ---------- */
.stApp {
    background: var(--paper) !important;
    color: var(--ink) !important;
    font-family: var(--font-sans) !important;
    -webkit-font-smoothing: antialiased;
}
.stApp p, .stApp label, .stApp li, .stApp input, .stApp button, .stApp select, .stApp textarea {
    font-family: var(--font-sans);
}
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"] { display: none; }
#MainMenu, footer { visibility: hidden; }

.block-container {
    max-width: 1260px;
    padding-top: 0.75rem;
    padding-bottom: 3.5rem;
}

/* ---------- Animasi Skeleton Shimmer & Laser Scan ---------- */
@keyframes botaniqShimmer {
    0% { background-position: -200% 0; }
    100% { background-position: 200% 0; }
}
@keyframes laserScan {
    0% { top: 8%; opacity: 0.35; }
    50% { top: 88%; opacity: 0.95; }
    100% { top: 8%; opacity: 0.35; }
}
.skel {
    background: linear-gradient(
        90deg,
        rgba(239, 236, 226, 0.85) 20%,
        rgba(252, 251, 247, 0.98) 50%,
        rgba(239, 236, 226, 0.85) 80%
    );
    background-size: 200% 100%;
    animation: botaniqShimmer 1.45s ease-in-out infinite;
    border-radius: 10px;
    border: 1px solid rgba(24, 26, 23, 0.06);
}
.skel-dark {
    background: linear-gradient(
        90deg,
        rgba(247, 245, 238, 0.10) 20%,
        rgba(247, 245, 238, 0.24) 50%,
        rgba(247, 245, 238, 0.10) 80%
    );
    background-size: 200% 100%;
    animation: botaniqShimmer 1.45s ease-in-out infinite;
    border-radius: 8px;
}
.skel-viewport {
    position: relative;
    aspect-ratio: 4 / 3;
    border-radius: 18px;
    overflow: hidden;
    border: 1.5px solid rgba(45, 90, 63, 0.25);
    margin-bottom: 0.9rem;
}
.skel-laser {
    position: absolute;
    left: 14px;
    right: 14px;
    height: 2px;
    background: linear-gradient(90deg, transparent, #2D5A3F, #D97706, #2D5A3F, transparent);
    box-shadow: 0 0 12px rgba(45, 90, 63, 0.65);
    animation: laserScan 2s ease-in-out infinite;
}

/* ---------- Top Sticky Navigation Bar ---------- */
.botaniq-nav {
    position: sticky;
    top: 0;
    z-index: 40;
    background: rgba(247, 245, 238, 0.92);
    backdrop-filter: blur(10px);
    border-bottom: 1px solid var(--line);
    padding: 0.85rem 0.25rem;
    margin-bottom: 1.5rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
}
.nav-brand {
    display: flex;
    align-items: center;
    gap: 0.75rem;
}
.nav-logo {
    width: 38px;
    height: 38px;
    border-radius: 12px;
    background: var(--forest);
    color: var(--paper);
    display: grid;
    place-items: center;
    flex-shrink: 0;
    transition: transform 0.25s cubic-bezier(0.22, 1, 0.36, 1);
}
.nav-brand:hover .nav-logo {
    transform: rotate(-6deg) scale(1.05);
}
.nav-title {
    font-family: var(--font-serif) !important;
    font-weight: 600;
    font-size: 1.32rem;
    letter-spacing: -0.02em;
    color: var(--forest);
}
.nav-sub {
    font-family: var(--font-mono) !important;
    font-size: 0.7rem;
    color: var(--muted);
    border-left: 1px solid var(--line-strong);
    padding-left: 0.7rem;
    margin-left: 0.3rem;
}
.nav-pills {
    display: flex;
    align-items: center;
    gap: 0.6rem;
}
.engine-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    padding: 0.42rem 0.95rem;
    border-radius: 999px;
    background: var(--cream);
    border: 1px solid var(--line);
    font-family: var(--font-mono) !important;
    font-size: 0.72rem;
    color: var(--forest);
    font-weight: 500;
}
.pulse-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #059669;
    display: inline-block;
    box-shadow: 0 0 0 3px rgba(5, 150, 105, 0.18);
}

/* ---------- Editorial Hero ---------- */
.editorial-hero {
    display: grid;
    grid-template-columns: minmax(0, 1.6fr) minmax(0, 1fr);
    gap: 2rem;
    align-items: end;
    padding: 1.35rem 1.5rem 1.6rem;
    margin-bottom: 1.25rem;
    background: var(--cream);
    border: 1px solid var(--line);
    border-radius: 24px;
}
.hero-chip {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    padding: 0.4rem 0.95rem;
    border-radius: 999px;
    background: var(--paper);
    border: 1px solid var(--line);
    font-size: 0.74rem;
    font-weight: 500;
    color: var(--forest);
    margin-bottom: 1rem;
}
.hero-chip svg { color: var(--citrus); flex-shrink: 0; }
.editorial-hero h1 {
    font-family: var(--font-serif) !important;
    font-size: clamp(2.05rem, 3.6vw, 3.2rem);
    font-weight: 500;
    letter-spacing: -0.025em;
    line-height: 1.08;
    color: var(--forest);
    margin: 0;
}
.editorial-hero h1 .italic-moss {
    font-style: italic;
    font-weight: 400;
    color: var(--moss);
}
.editorial-desc {
    font-size: 0.93rem;
    line-height: 1.65;
    color: var(--muted);
    margin: 0 0 0.25rem;
}

/* ---------- Bento Cards ---------- */
.st-key-left_lab_card {
    background: var(--cream) !important;
    border: 1px solid var(--line) !important;
    border-radius: 24px !important;
    padding: 1.35rem 1.4rem 1.5rem !important;
    overflow: hidden;
}
.st-key-right_report_card {
    background: var(--paper) !important;
    border: 1px solid var(--line) !important;
    border-radius: 24px !important;
    padding: 1.65rem 1.75rem !important;
    overflow: hidden;
}

.vp-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.65rem;
    margin-bottom: 0.85rem;
}
.vp-label {
    font-family: var(--font-mono) !important;
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--muted);
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
}
.vp-badge {
    font-family: var(--font-mono) !important;
    font-size: 0.71rem;
    padding: 0.28rem 0.8rem;
    border-radius: 999px;
    background: var(--paper);
    border: 1px solid var(--line);
    color: var(--ink);
    white-space: nowrap;
}

.viewport-frame {
    position: relative;
    width: 100%;
    border-radius: 18px;
    overflow: hidden;
    background: rgba(24, 26, 23, 0.04);
    border: 1.5px dashed rgba(24, 26, 23, 0.24);
    margin-bottom: 0.9rem;
    transition: border-color 0.25s ease;
}
.viewport-frame:hover {
    border-color: var(--brand-2);
}
.viewport-frame img {
    width: 100%;
    max-height: 360px;
    object-fit: cover;
    display: block;
    transition: transform 0.35s cubic-bezier(0.22, 1, 0.36, 1);
}
.viewport-frame:hover img { transform: scale(1.015); }
.viewport-empty {
    aspect-ratio: 4 / 3;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    padding: 2rem 1.5rem;
    background: radial-gradient(circle at 50% 35%, rgba(45, 90, 63, 0.08), transparent 70%);
}
.viewport-empty-icon {
    width: 54px;
    height: 54px;
    border-radius: 16px;
    background: var(--forest);
    color: var(--paper);
    display: grid;
    place-items: center;
    margin-bottom: 0.85rem;
}
.viewport-empty h4 {
    font-family: var(--font-serif) !important;
    font-size: 1.15rem;
    font-weight: 500;
    color: var(--forest);
    margin: 0 0 0.35rem;
}
.viewport-empty p {
    font-size: 0.8rem;
    color: var(--muted);
    max-width: 32ch;
    margin: 0;
    line-height: 1.5;
}
.reticle-overlay {
    position: absolute;
    inset: 12px;
    pointer-events: none;
    border: 1px solid rgba(247, 245, 238, 0.45);
    border-radius: 12px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    padding: 10px;
}
.reticle-row { display: flex; justify-content: space-between; align-items: flex-start; gap: 0.4rem; }
.reticle-row.bottom { align-items: flex-end; }
.corner-tl { width: 14px; height: 14px; border-top: 2px solid rgba(247, 245, 238, 0.9); border-left: 2px solid rgba(247, 245, 238, 0.9); border-top-left-radius: 4px; flex-shrink: 0; }
.corner-tr { width: 14px; height: 14px; border-top: 2px solid rgba(247, 245, 238, 0.9); border-right: 2px solid rgba(247, 245, 238, 0.9); border-top-right-radius: 4px; flex-shrink: 0; }
.corner-bl { width: 14px; height: 14px; border-bottom: 2px solid rgba(247, 245, 238, 0.9); border-left: 2px solid rgba(247, 245, 238, 0.9); border-bottom-left-radius: 4px; flex-shrink: 0; }
.corner-br { width: 14px; height: 14px; border-bottom: 2px solid rgba(247, 245, 238, 0.9); border-right: 2px solid rgba(247, 245, 238, 0.9); border-bottom-right-radius: 4px; flex-shrink: 0; }
.reticle-pill {
    font-family: var(--font-mono) !important;
    font-size: 0.62rem;
    background: rgba(24, 26, 23, 0.8);
    color: var(--paper);
    padding: 0.25rem 0.65rem;
    border-radius: 7px;
    backdrop-filter: blur(4px);
    text-align: center;
}
.reticle-hint {
    font-family: var(--font-mono) !important;
    font-size: 0.62rem;
    background: rgba(24, 26, 23, 0.58);
    color: var(--paper);
    padding: 0.22rem 0.6rem;
    border-radius: 7px;
}

/* ---------- Card Hover System ---------- */
.kernel-panel, .bento-box, .tele-card, .hist-box, .rec-box, .arch-card, .contoh-card, [data-testid="stMetric"] {
    transition: transform 0.26s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.26s ease, background-color 0.26s ease !important;
}
.kernel-panel:hover, .bento-box:hover, .tele-card:hover, .hist-box:hover, .arch-card:hover, .contoh-card:hover, [data-testid="stMetric"]:hover {
    transform: translateY(-3px);
    border-color: var(--brand-2) !important;
    background-color: var(--surface) !important;
}

.kernel-panel {
    background: var(--paper);
    border: 1px solid var(--line);
    border-radius: 16px;
    padding: 0.95rem 1.05rem;
    margin-top: 0.7rem;
    overflow: hidden;
}
.kernel-head { display: flex; justify-content: space-between; align-items: center; gap: 0.5rem; margin-bottom: 0.65rem; }
.kernel-head-title {
    font-family: var(--font-mono) !important;
    font-size: 0.68rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--forest);
}
.kernel-head-dim {
    font-family: var(--font-mono) !important;
    font-size: 0.66rem;
    padding: 0.15rem 0.55rem;
    border-radius: 999px;
    background: var(--cream);
    border: 1px solid var(--line);
    color: var(--muted);
    white-space: nowrap;
}
.kernel-body { display: flex; align-items: flex-start; gap: 0.85rem; }
.kernel-matrix-box {
    font-family: var(--font-mono) !important;
    font-size: 0.64rem;
    line-height: 1.4;
    background: var(--cream);
    border: 1px solid var(--line);
    color: var(--forest);
    padding: 0.55rem 0.7rem;
    border-radius: 10px;
    white-space: pre;
    flex-shrink: 0;
}
.kernel-desc-title { font-size: 0.76rem; font-weight: 600; color: var(--ink); margin-bottom: 0.22rem; }
.kernel-desc-text { font-size: 0.72rem; line-height: 1.48; color: var(--muted); }

/* ---------- Streamlit Widgets & Buttons ---------- */
.st-key-left_lab_card [data-testid="stWidgetLabel"] p {
    font-family: var(--font-mono) !important;
    font-size: 0.7rem !important;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--forest) !important;
    font-weight: 600 !important;
    margin-bottom: 0.35rem !important;
}
[data-testid="stButtonGroup"] { gap: 0.45rem !important; flex-wrap: wrap !important; }
[data-testid="stButtonGroup"] button {
    border-radius: 12px !important;
    border: 1px solid var(--line) !important;
    background: var(--paper) !important;
    color: var(--ink) !important;
    font-size: 0.77rem !important;
    font-weight: 500 !important;
    padding: 0.46rem 0.9rem !important;
    margin: 0 !important;
    transition: transform 0.22s ease, background-color 0.22s ease, border-color 0.22s ease !important;
}
[data-testid="stButtonGroup"] button p { margin: 0 !important; padding: 0 0.1rem !important; line-height: 1.3 !important; }
[data-testid="stButtonGroup"] button:hover {
    background: var(--surface) !important;
    border-color: var(--brand-2) !important;
    transform: translateY(-2px);
}
[data-testid="stButtonGroup"] button[aria-checked="true"],
[data-testid="stButtonGroup"] button[aria-pressed="true"],
[data-testid="stButtonGroup"] button[data-selected] {
    background: var(--forest) !important;
    color: #FFFFFF !important;
    border-color: var(--forest) !important;
}
[data-testid="stButtonGroup"] button[aria-checked="true"] p,
[data-testid="stButtonGroup"] button[aria-pressed="true"] p,
[data-testid="stButtonGroup"] button[data-selected] p {
    color: #FFFFFF !important;
}

[data-testid="stFileUploaderDropzone"] {
    background: #F3F1E9 !important;
    border: 1.5px dashed var(--line) !important;
    border-radius: 16px !important;
    padding: 0.95rem !important;
}
[data-testid="stFileUploaderDropzone"]:hover { border-color: var(--brand-2) !important; background: var(--surface) !important; }
.stButton button, [data-testid="stBaseButton-primary"], [data-testid="stFileUploaderDropzone"] button,
[data-testid="stDownloadButton"] button, [data-testid="stCameraInput"] button {
    background: var(--forest) !important;
    color: #FFFFFF !important;
    border: 1px solid var(--forest) !important;
    border-radius: 12px !important;
    font-size: 0.78rem !important;
    font-weight: 600 !important;
    padding: 0.52rem 1.15rem !important;
}
.stButton button p, [data-testid="stFileUploaderDropzone"] button p,
[data-testid="stDownloadButton"] button p, [data-testid="stCameraInput"] button p {
    color: #FFFFFF !important;
    margin: 0 !important;
}
.stButton button:hover, [data-testid="stFileUploaderDropzone"] button:hover,
[data-testid="stDownloadButton"] button:hover, [data-testid="stCameraInput"] button:hover {
    background: var(--brand-2) !important;
    border-color: var(--brand-2) !important;
}

[data-testid="stExpander"] details {
    background: var(--paper) !important;
    border: 1px solid var(--line) !important;
    border-radius: 13px !important;
    padding: 0.15rem 0.35rem !important;
}
[data-testid="stExpander"] summary {
    font-size: 0.77rem !important;
    font-weight: 600 !important;
    color: var(--forest) !important;
    padding: 0.45rem 0.55rem !important;
}

/* ---------- Diagnostic Report Panel ---------- */
.report-top {
    display: flex;
    flex-wrap: wrap;
    align-items: flex-start;
    justify-content: space-between;
    gap: 1rem;
    padding-bottom: 1.25rem;
    border-bottom: 1px solid var(--line);
}
.report-category {
    font-family: var(--font-mono) !important;
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--muted);
    margin-bottom: 0.35rem;
}
.report-title {
    font-family: var(--font-serif) !important;
    font-size: clamp(1.75rem, 2.6vw, 2.35rem);
    font-weight: 600;
    color: var(--forest);
    letter-spacing: -0.02em;
    line-height: 1.12;
    margin: 0;
}
.status-pill {
    padding: 0.6rem 1.05rem;
    border-radius: 16px;
    display: inline-flex;
    align-items: center;
    gap: 0.65rem;
    flex-shrink: 0;
}
.status-fresh { background: #E4EFE6; border: 1px solid #C9DECF; color: #2E6F40; }
.status-warn { background: #F4E4DA; border: 1px solid #E8CDB8; color: #9A4A24; }
.status-rotten { background: #F4E4DA; border: 1px solid #E8CDB8; color: #C85A32; }
.status-dot { width: 9px; height: 9px; border-radius: 50%; flex-shrink: 0; }
.dot-fresh { background: #059669; }
.dot-warn { background: var(--citrus); }
.dot-rotten { background: var(--clay); }
.status-label { display: block; font-size: 0.74rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.03em; }
.status-conf { display: block; font-family: var(--font-mono) !important; font-size: 0.67rem; opacity: 0.85; }

.bento-metrics {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.85rem;
    padding: 1.25rem 0;
    border-bottom: 1px solid var(--line);
}
.bento-box {
    background: var(--cream);
    border: 1px solid var(--line);
    border-radius: 16px;
    padding: 1rem 1.1rem;
    overflow: hidden;
}
.bento-box-label { font-size: 0.74rem; font-weight: 500; color: var(--muted); margin-bottom: 0.45rem; }
.bento-box-val {
    font-family: var(--font-serif) !important;
    font-size: 1.7rem;
    font-weight: 600;
    color: var(--forest);
    line-height: 1.15;
    word-break: break-word;
}
.bento-box-val small { font-family: var(--font-mono) !important; font-size: 0.74rem; font-weight: 400; color: var(--muted); }
.bento-box-sub { font-size: 0.72rem; color: var(--muted); margin-top: 0.42rem; line-height: 1.38; }
.progress-track { width: 100%; height: 6px; background: rgba(24, 26, 23, 0.1); border-radius: 999px; overflow: hidden; margin-top: 0.65rem; }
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
.param-row:last-child { margin-bottom: 0; }
.param-top { display: flex; justify-content: space-between; gap: 0.5rem; font-size: 0.76rem; margin-bottom: 0.28rem; }
.param-top span:first-child { font-weight: 500; color: var(--ink); }
.param-top span:last-child { font-family: var(--font-mono) !important; font-weight: 600; color: var(--forest); flex-shrink: 0; }
.param-bar { width: 100%; height: 7px; background: rgba(24, 26, 23, 0.09); border-radius: 999px; overflow: hidden; }
.param-fill { height: 100%; background: var(--moss); border-radius: 999px; }
.param-note { font-size: 0.7rem; color: var(--muted); margin-top: 0.22rem; display: block; line-height: 1.4; }

.rec-box {
    background: #163020 !important;
    color: #F7F5EE !important;
    border: 1px solid #2E6F40 !important;
    border-radius: 18px !important;
    padding: 1.25rem 1.4rem;
    display: flex;
    gap: 1rem;
    align-items: flex-start;
    margin-top: 0.45rem;
}
.rec-box .rec-icon {
    width: 38px;
    height: 38px;
    border-radius: 11px;
    background: #F4E4DA !important;
    color: #C85A32 !important;
    border: 1px solid #DCD7C9 !important;
    display: grid;
    place-items: center;
    flex-shrink: 0;
}
.rec-box .rec-title { font-family: var(--font-serif) !important; font-size: 1.05rem; font-weight: 700 !important; color: #F7F5EE !important; margin: 0 0 0.32rem; }
.rec-box .rec-text { font-size: 0.82rem; line-height: 1.55; color: #EFECE2 !important; margin: 0; }
.rec-box .rec-text strong, .rec-box strong { color: #FFFFFF !important; font-weight: 800 !important; }
.rec-box .rec-top3 {
    margin-top: 0.65rem;
    padding-top: 0.58rem;
    border-top: 1px solid rgba(247, 245, 238, 0.25) !important;
    font-family: var(--font-mono) !important;
    font-size: 0.69rem;
    line-height: 1.45;
    color: #EFECE2 !important;
}
.rec-box:hover { background: #1A241E !important; border-color: #2E6F40 !important; }

.warn-banner {
    background: #F4E4DA;
    border: 1px solid #E8CDB8;
    color: #78350F;
    border-radius: 14px;
    padding: 0.78rem 1rem;
    font-size: 0.78rem;
    line-height: 1.45;
    margin-bottom: 1rem;
}

/* ---------- Architecture & Dataset Examples ---------- */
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
.contoh-card img { width: 100%; aspect-ratio: 1 / 1; object-fit: cover; border-radius: 10px; display: block; transition: transform 0.3s ease; }
.contoh-card:hover img { transform: scale(1.04); }
.contoh-nama { font-weight: 600; font-size: 0.8rem; color: var(--ink); margin: 0.5rem 0.1rem 0.3rem; }
.contoh-tag { display: inline-block; font-family: var(--font-mono) !important; font-size: 0.63rem; padding: 0.2rem 0.55rem; border-radius: 999px; }
.tag-segar { background: #E4EFE6; color: #2E6F40; }
.tag-busuk { background: #F4E4DA; color: #C85A32; }

/* ---------- Tabs & Metrics ---------- */
[data-testid="stTabs"] [role="tablist"],
[data-testid="stTabs"] [data-baseweb="tab-list"] {
    background: var(--cream) !important;
    border: 1px solid var(--line) !important;
    border-radius: 16px !important;
    padding: 0.45rem !important;
    gap: 0.5rem !important;
    flex-wrap: wrap !important;
}
[data-testid="stTabs"] [data-testid="stTab"],
[data-testid="stTabs"] button[role="tab"] {
    height: auto !important;
    min-height: 40px !important;
    padding: 0.55rem 1.2rem !important;
    margin: 0 !important;
    border-radius: 11px !important;
    border: 1px solid var(--line) !important;
    background: var(--paper) !important;
    color: var(--muted) !important;
    font-size: 0.8rem !important;
    font-weight: 600 !important;
    white-space: nowrap !important;
}
[data-testid="stTabs"] [data-testid="stTab"] p,
[data-testid="stTabs"] button[role="tab"] p { margin: 0 !important; padding: 0 0.12rem !important; line-height: 1.35 !important; }
[data-testid="stTabs"] [data-testid="stTab"]:hover,
[data-testid="stTabs"] button[role="tab"]:hover { background: var(--surface) !important; color: var(--forest) !important; border-color: var(--brand-2) !important; }
[data-testid="stTabs"]
