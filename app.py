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
@import url('https://fonts.googleapis.com/css2?family=Fraunces:ital,opsz,wght@0,9..144,400..700;1,9..144,400&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
    --paper: #F7F5EE;
    --cream: #EFECE2;
    --cream-soft: rgba(239, 236, 226, 0.68);
    --surface: #FCFBF7;
    --forest: #163020;
    --moss: #2D5A3F;
    --citrus: #D97706;
    --clay: #C84B31;
    --ink: #181A17;
    --muted: #5C6158;
    --line: rgba(24, 26, 23, 0.13);
    --line-strong: rgba(24, 26, 23, 0.2);
    --font-serif: 'Fraunces', Georgia, serif;
    --font-sans: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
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
    margin-bottom: 1.75rem;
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
    box-shadow: 0 2px 6px rgba(22, 48, 32, 0.18);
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
    border: 1px solid var(--line-strong);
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

/* ---------- Editorial Header ---------- */
.editorial-hero {
    display: grid;
    grid-template-columns: minmax(0, 1.6fr) minmax(0, 1fr);
    gap: 2rem;
    align-items: end;
    padding-bottom: 1.85rem;
}
.hero-chip {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    padding: 0.4rem 0.95rem;
    border-radius: 999px;
    background: var(--cream);
    border: 1px solid var(--line-strong);
    font-size: 0.74rem;
    font-weight: 500;
    color: var(--forest);
    margin-bottom: 1rem;
}
.hero-chip svg { color: var(--citrus); flex-shrink: 0; }
.editorial-hero h1 {
    font-family: var(--font-serif) !important;
    font-size: clamp(2.1rem, 3.8vw, 3.35rem);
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

/* ---------- Kartu Bento Kiri (Cream) & Kanan (Paper) ---------- */
.st-key-left_lab_card {
    background: rgba(239, 236, 226, 0.76) !important;
    border: 1px solid var(--line-strong) !important;
    border-radius: 24px !important;
    padding: 1.35rem 1.4rem 1.5rem !important;
    box-shadow: 0 2px 8px rgba(24, 26, 23, 0.04) !important;
    overflow: hidden;
}
.st-key-right_report_card {
    background: var(--paper) !important;
    border: 1px solid var(--line-strong) !important;
    border-radius: 24px !important;
    padding: 1.65rem 1.75rem !important;
    box-shadow: 0 2px 8px rgba(24, 26, 23, 0.04) !important;
    overflow: hidden;
}

/* Header Viewport Kiri */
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
    border: 1px solid var(--line-strong);
    color: var(--ink);
    white-space: nowrap;
}

/* Viewfinder Reticle Frame */
.viewport-frame {
    position: relative;
    width: 100%;
    border-radius: 18px;
    overflow: hidden;
    background: rgba(24, 26, 23, 0.04);
    border: 1.5px dashed rgba(24, 26, 23, 0.24);
    margin-bottom: 0.9rem;
    transition: border-color 0.25s ease, box-shadow 0.25s ease;
}
.viewport-frame:hover {
    border-color: var(--moss);
    box-shadow: 0 10px 24px -10px rgba(22, 48, 32, 0.18);
}
.viewport-frame img {
    width: 100%;
    max-height: 360px;
    object-fit: cover;
    display: block;
    transition: transform 0.35s cubic-bezier(0.22, 1, 0.36, 1);
}
.viewport-frame:hover img {
    transform: scale(1.015);
}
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
.reticle-row {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 0.4rem;
}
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

/* ---------- Card Hover System (Efek Interaktif Semua Kartu) ---------- */
.kernel-panel,
.bento-box,
.tele-card,
.hist-box,
.rec-box,
.arch-card,
.contoh-card,
[data-testid="stMetric"] {
    transition: transform 0.26s cubic-bezier(0.22, 1, 0.36, 1),
                box-shadow 0.26s ease,
                border-color 0.26s ease,
                background-color 0.26s ease !important;
}
.kernel-panel:hover,
.bento-box:hover,
.tele-card:hover,
.hist-box:hover,
.arch-card:hover,
.contoh-card:hover,
[data-testid="stMetric"]:hover {
    transform: translateY(-3px);
    border-color: rgba(45, 90, 63, 0.42) !important;
    box-shadow: 0 12px 26px -8px rgba(22, 48, 32, 0.13) !important;
    background-color: var(--surface) !important;
}
.rec-box:hover {
    transform: translateY(-3px);
    box-shadow: 0 14px 28px -8px rgba(22, 48, 32, 0.32) !important;
}

/* Sub-panel Putih di Kolom Kiri (Pipeline & Kernel Matrix) */
.kernel-panel {
    background: var(--paper);
    border: 1px solid var(--line-strong);
    border-radius: 16px;
    padding: 0.95rem 1.05rem;
    margin-top: 0.7rem;
    overflow: hidden;
}
.kernel-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.5rem;
    margin-bottom: 0.65rem;
}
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
.kernel-body {
    display: flex;
    align-items: flex-start;
    gap: 0.85rem;
}
.kernel-matrix-box {
    font-family: var(--font-mono) !important;
    font-size: 0.64rem;
    line-height: 1.4;
    background: var(--cream);
    border: 1px solid var(--line-strong);
    color: var(--forest);
    padding: 0.55rem 0.7rem;
    border-radius: 10px;
    white-space: pre;
    flex-shrink: 0;
}
.kernel-desc-title {
    font-size: 0.76rem;
    font-weight: 600;
    color: var(--ink);
    margin-bottom: 0.22rem;
}
.kernel-desc-text {
    font-size: 0.72rem;
    line-height: 1.48;
    color: var(--muted);
}

/* ---------- Widget Streamlit & Button Animations ---------- */
.st-key-left_lab_card [data-testid="stWidgetLabel"] p {
    font-family: var(--font-mono) !important;
    font-size: 0.7rem !important;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--forest) !important;
    font-weight: 600 !important;
    margin-bottom: 0.35rem !important;
}

/* Segmented Control (Pills) dengan batas & padding anti-offside */
[data-testid="stButtonGroup"] {
    gap: 0.45rem !important;
    flex-wrap: wrap !important;
}
[data-testid="stButtonGroup"] button {
    border-radius: 11px !important;
    border: 1px solid var(--line-strong) !important;
    background: var(--paper) !important;
    color: var(--ink) !important;
    font-size: 0.77rem !important;
    font-weight: 500 !important;
    padding: 0.46rem 0.9rem !important;
    margin: 0 !important;
    box-shadow: 0 1px 2px rgba(24, 26, 23, 0.03) !important;
    transition: transform 0.22s cubic-bezier(0.22, 1, 0.36, 1),
                background-color 0.22s ease,
                border-color 0.22s ease,
                box-shadow 0.22s ease !important;
}
[data-testid="stButtonGroup"] button p {
    margin: 0 !important;
    padding: 0 0.1rem !important;
    line-height: 1.3 !important;
}
[data-testid="stButtonGroup"] button:hover {
    background: var(--surface) !important;
    border-color: var(--moss) !important;
    transform: translateY(-2px);
    box-shadow: 0 6px 14px -4px rgba(22, 48, 32, 0.14) !important;
}
[data-testid="stButtonGroup"] button:active {
    transform: translateY(0) scale(0.97) !important;
}
[data-testid="stButtonGroup"] button[aria-checked="true"],
[data-testid="stButtonGroup"] button[aria-pressed="true"],
[data-testid="stButtonGroup"] button[data-selected] {
    background: var(--forest) !important;
    color: var(--paper) !important;
    border-color: var(--forest) !important;
    box-shadow: 0 6px 14px -4px rgba(22, 48, 32, 0.28) !important;
}
[data-testid="stButtonGroup"] button[aria-checked="true"] p,
[data-testid="stButtonGroup"] button[aria-pressed="true"] p,
[data-testid="stButtonGroup"] button[data-selected] p {
    color: var(--paper) !important;
}

/* File Uploader & Primary Buttons + Animasi Hover/Sheen/Press */
[data-testid="stFileUploaderDropzone"] {
    background: var(--paper) !important;
    border: 1.5px dashed rgba(24, 26, 23, 0.25) !important;
    border-radius: 14px !important;
    padding: 0.95rem !important;
    transition: border-color 0.25s ease, background-color 0.25s ease, transform 0.25s ease !important;
}
[data-testid="stFileUploaderDropzone"]:hover {
    border-color: var(--forest) !important;
    background: var(--surface) !important;
}
[data-testid="stFileUploaderDropzone"] button,
[data-testid="stDownloadButton"] button,
[data-testid="stCameraInput"] button {
    position: relative;
    overflow: hidden;
    background: var(--forest) !important;
    color: var(--paper) !important;
    border: 1px solid var(--forest) !important;
    border-radius: 12px !important;
    font-size: 0.78rem !important;
    font-weight: 600 !important;
    padding: 0.52rem 1.15rem !important;
    box-shadow: 0 4px 12px -3px rgba(22, 48, 32, 0.24) !important;
    transition: transform 0.22s cubic-bezier(0.22, 1, 0.36, 1),
                background-color 0.22s ease,
                box-shadow 0.22s ease !important;
}
[data-testid="stFileUploaderDropzone"] button p,
[data-testid="stDownloadButton"] button p,
[data-testid="stCameraInput"] button p {
    color: var(--paper) !important;
    margin: 0 !important;
}
[data-testid="stFileUploaderDropzone"] button::after,
[data-testid="stDownloadButton"] button::after,
[data-testid="stCameraInput"] button::after {
    content: "";
    position: absolute;
    top: 0;
    left: -120%;
    width: 60%;
    height: 100%;
    background: linear-gradient(90deg, transparent, rgba(255, 255, 255, 0.22), transparent);
    transform: skewX(-20deg);
    transition: left 0.55s ease;
    pointer-events: none;
}
[data-testid="stFileUploaderDropzone"] button:hover::after,
[data-testid="stDownloadButton"] button:hover::after,
[data-testid="stCameraInput"] button:hover::after {
    left: 140%;
}
[data-testid="stFileUploaderDropzone"] button:hover,
[data-testid="stDownloadButton"] button:hover,
[data-testid="stCameraInput"] button:hover {
    background: var(--moss) !important;
    border-color: var(--moss) !important;
    transform: translateY(-2px);
    box-shadow: 0 10px 22px -5px rgba(22, 48, 32, 0.32) !important;
}
[data-testid="stFileUploaderDropzone"] button:active,
[data-testid="stDownloadButton"] button:active,
[data-testid="stCameraInput"] button:active {
    transform: translateY(0) scale(0.97) !important;
}

[data-testid="stExpander"] details {
    background: var(--paper) !important;
    border: 1px solid var(--line-strong) !important;
    border-radius: 13px !important;
    padding: 0.15rem 0.35rem !important;
}
[data-testid="stExpander"] summary {
    font-size: 0.77rem !important;
    font-weight: 600 !important;
    color: var(--forest) !important;
    padding: 0.45rem 0.55rem !important;
}

/* ---------- Panel Laporan Diagnostik (Kolom Kanan) ---------- */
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
.status-fresh {
    background: rgba(22, 48, 32, 0.08);
    border: 1px solid rgba(45, 90, 63, 0.28);
    color: var(--forest);
}
.status-warn {
    background: rgba(217, 119, 6, 0.12);
    border: 1px solid rgba(217, 119, 6, 0.32);
    color: #92400E;
}
.status-rotten {
    background: rgba(200, 75, 49, 0.12);
    border: 1px solid rgba(200, 75, 49, 0.32);
    color: #8A2C17;
}
.status-dot {
    width: 9px;
    height: 9px;
    border-radius: 50%;
    flex-shrink: 0;
}
.dot-fresh { background: #059669; }
.dot-warn { background: var(--citrus); }
.dot-rotten { background: var(--clay); }
.status-label {
    display: block;
    font-size: 0.74rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.03em;
}
.status-conf {
    display: block;
    font-family: var(--font-mono) !important;
    font-size: 0.67rem;
    opacity: 0.85;
}

/* 3 Core Metrics Bento Row */
.bento-metrics {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.9rem;
    padding: 1.25rem 0;
    border-bottom: 1px solid var(--line);
}
.bento-box {
    background: var(--cream-soft);
    border: 1px solid var(--line);
    border-radius: 16px;
    padding: 1rem 1.1rem;
    overflow: hidden;
}
.bento-box-label {
    font-size: 0.74rem;
    font-weight: 500;
    color: var(--muted);
    margin-bottom: 0.45rem;
}
.bento-box-val {
    font-family: var(--font-serif) !important;
    font-size: 1.7rem;
    font-weight: 600;
    color: var(--forest);
    line-height: 1.15;
    word-break: break-word;
}
.bento-box-val small {
    font-family: var(--font-mono) !important;
    font-size: 0.74rem;
    font-weight: 400;
    color: var(--muted);
}
.bento-box-sub {
    font-size: 0.72rem;
    color: var(--muted);
    margin-top: 0.42rem;
    line-height: 1.38;
}
.progress-track {
    width: 100%;
    height: 6px;
    background: rgba(24, 26, 23, 0.1);
    border-radius: 999px;
    overflow: hidden;
    margin-top: 0.65rem;
}
.progress-fill {
    height: 100%;
    background: var(--forest);
    border-radius: 999px;
}

/* Telemetri Matriks Piksel 4-Grid */
.telemetry-section {
    padding: 1.2rem 0;
    border-bottom: 1px solid var(--line);
}
.telemetry-head {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 0.4rem;
    margin-bottom: 0.75rem;
}
.telemetry-title {
    font-family: var(--font-mono) !important;
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--ink);
}
.telemetry-res {
    font-family: var(--font-mono) !important;
    font-size: 0.68rem;
    color: var(--muted);
}
.telemetry-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.7rem;
}
.tele-card {
    background: var(--paper);
    border: 1px solid var(--line-strong);
    border-radius: 14px;
    padding: 0.78rem 0.85rem;
    overflow: hidden;
}
.tele-code {
    font-family: var(--font-mono) !important;
    font-size: 0.61rem;
    text-transform: uppercase;
    color: var(--muted);
    display: block;
}
.tele-val {
    font-family: var(--font-mono) !important;
    font-size: 0.8rem;
    font-weight: 600;
    color: var(--forest);
    margin-top: 0.28rem;
    display: block;
    word-break: break-word;
}
.tele-note {
    font-size: 0.69rem;
    color: var(--muted);
    margin-top: 0.18rem;
    display: block;
    line-height: 1.35;
}
.hist-box {
    margin-top: 0.8rem;
    background: rgba(239, 236, 226, 0.55);
    border: 1px solid var(--line-strong);
    border-radius: 14px;
    padding: 0.8rem 0.9rem;
    overflow: hidden;
}
.hist-head {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    gap: 0.4rem;
    font-family: var(--font-mono) !important;
    font-size: 0.67rem;
    color: var(--muted);
    margin-bottom: 0.45rem;
}

/* Parameter Morfologi Bars */
.param-section {
    padding: 1.2rem 0;
}
.param-head {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 0.4rem;
    margin-bottom: 0.85rem;
}
.param-head h4 {
    font-family: var(--font-mono) !important;
    font-size: 0.74rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--ink);
    margin: 0;
}
.param-row { margin-bottom: 0.8rem; }
.param-row:last-child { margin-bottom: 0; }
.param-top {
    display: flex;
    justify-content: space-between;
    gap: 0.5rem;
    font-size: 0.76rem;
    margin-bottom: 0.28rem;
}
.param-top span:first-child { font-weight: 500; color: var(--ink); }
.param-top span:last-child { font-family: var(--font-mono) !important; font-weight: 600; color: var(--forest); flex-shrink: 0; }
.param-bar {
    width: 100%;
    height: 7px;
    background: rgba(24, 26, 23, 0.09);
    border-radius: 999px;
    overflow: hidden;
}
.param-fill {
    height: 100%;
    background: var(--moss);
    border-radius: 999px;
}
.param-note {
    font-size: 0.7rem;
    color: var(--muted);
    margin-top: 0.22rem;
    display: block;
    line-height: 1.4;
}

/* Kotak Rekomendasi Hijau Forest */
.rec-box {
    background: var(--forest);
    color: var(--paper);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 18px;
    padding: 1.25rem 1.4rem;
    display: flex;
    gap: 1rem;
    align-items: flex-start;
    margin-top: 0.45rem;
}
.rec-icon {
    width: 38px;
    height: 38px;
    border-radius: 11px;
    background: rgba(247, 245, 238, 0.12);
    color: #FCD34D;
    display: grid;
    place-items: center;
    flex-shrink: 0;
}
.rec-title {
    font-family: var(--font-serif) !important;
    font-size: 1.05rem;
    font-weight: 500;
    color: var(--paper);
    margin: 0 0 0.32rem;
}
.rec-text {
    font-size: 0.82rem;
    line-height: 1.55;
    color: rgba(247, 245, 238, 0.88);
    margin: 0;
}
.rec-top3 {
    margin-top: 0.65rem;
    padding-top: 0.58rem;
    border-top: 1px solid rgba(247, 245, 238, 0.15);
    font-family: var(--font-mono) !important;
    font-size: 0.69rem;
    line-height: 1.45;
    color: rgba(247, 245, 238, 0.8);
}

/* Alert Peringatan Ambang */
.warn-banner {
    background: rgba(217, 119, 6, 0.11);
    border: 1px solid rgba(217, 119, 6, 0.32);
    color: #78350F;
    border-radius: 14px;
    padding: 0.78rem 1rem;
    font-size: 0.78rem;
    line-height: 1.45;
    margin-bottom: 1rem;
}

/* ---------- Seksi Metodologi 4 Kolom ---------- */
.arch-section {
    margin-top: 2.6rem;
    padding-top: 2.2rem;
    border-top: 1px solid var(--line);
}
.arch-kicker {
    font-family: var(--font-mono) !important;
    font-size: 0.71rem;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: var(--citrus);
    display: block;
    margin-bottom: 0.35rem;
}
.arch-title {
    font-family: var(--font-serif) !important;
    font-size: clamp(1.55rem, 2.5vw, 2.15rem);
    font-weight: 500;
    color: var(--forest);
    margin: 0 0 1.35rem;
    max-width: 28ch;
    line-height: 1.15;
}
.arch-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 1rem;
}
.arch-card {
    background: var(--cream-soft);
    border: 1px solid var(--line-strong);
    border-radius: 20px;
    padding: 1.35rem;
    overflow: hidden;
}
.arch-badge {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    padding: 0.34rem 0.72rem;
    border-radius: 10px;
    font-family: var(--font-mono) !important;
    font-size: 0.7rem;
    font-weight: 600;
    margin-bottom: 0.85rem;
}
.arch-card h4 {
    font-family: var(--font-serif) !important;
    font-size: 1.05rem;
    font-weight: 500;
    color: var(--forest);
    margin: 0 0 0.45rem;
}
.arch-card p {
    font-size: 0.77rem;
    line-height: 1.55;
    color: var(--muted);
    margin: 0;
}

/* ---------- Contoh Dataset (Segar vs Busuk) ---------- */
.contoh-section {
    margin-top: 2.4rem;
    padding-top: 2rem;
    border-top: 1px solid var(--line);
}
.contoh-header {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-end;
    gap: 1rem;
    margin-bottom: 1.25rem;
}
.contoh-header h3 {
    font-family: var(--font-serif) !important;
    font-size: 1.65rem;
    font-weight: 500;
    color: var(--forest);
    margin: 0.25rem 0 0;
}
.contoh-split {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 1.25rem;
}
.contoh-col {
    background: var(--cream-soft);
    border: 1px solid var(--line-strong);
    border-radius: 22px;
    padding: 1.25rem;
}
.contoh-col h4 {
    font-family: var(--font-serif) !important;
    font-size: 1.05rem;
    font-weight: 600;
    margin: 0 0 0.9rem;
}
.contoh-col-segar h4 { color: var(--forest); }
.contoh-col-busuk h4 { color: var(--clay); }
.contoh-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(138px, 1fr));
    gap: 0.8rem;
}
.contoh-card {
    background: var(--paper);
    border: 1px solid var(--line-strong);
    border-radius: 14px;
    padding: 0.65rem;
    overflow: hidden;
}
.contoh-card img {
    width: 100%;
    aspect-ratio: 1 / 1;
    object-fit: cover;
    border-radius: 10px;
    display: block;
    transition: transform 0.3s cubic-bezier(0.22, 1, 0.36, 1);
}
.contoh-card:hover img {
    transform: scale(1.04);
}
.contoh-nama {
    font-weight: 600;
    font-size: 0.8rem;
    color: var(--ink);
    margin: 0.5rem 0.1rem 0.3rem;
}
.contoh-tag {
    display: inline-block;
    font-family: var(--font-mono) !important;
    font-size: 0.63rem;
    padding: 0.2rem 0.55rem;
    border-radius: 999px;
}
.tag-segar { background: rgba(45, 90, 63, 0.12); color: var(--forest); }
.tag-busuk { background: rgba(200, 75, 49, 0.12); color: var(--clay); }

/* ---------- Tabs dengan Batas Jelas, Padding Lega & Animasi ---------- */
[data-testid="stTabs"] [role="tablist"],
[data-testid="stTabs"] [data-baseweb="tab-list"] {
    background: var(--cream) !important;
    border: 1px solid var(--line-strong) !important;
    border-radius: 16px !important;
    padding: 0.45rem !important;
    gap: 0.5rem !important;
    flex-wrap: wrap !important;
    box-shadow: inset 0 1px 2px rgba(24, 26, 23, 0.04);
}
[data-testid="stTabs"] [data-testid="stTab"],
[data-testid="stTabs"] button[role="tab"] {
    height: auto !important;
    min-height: 40px !important;
    padding: 0.55rem 1.2rem !important;
    margin: 0 !important;
    border-radius: 11px !important;
    border: 1px solid rgba(24, 26, 23, 0.12) !important;
    background: rgba(247, 245, 238, 0.72) !important;
    color: var(--muted) !important;
    font-size: 0.8rem !important;
    font-weight: 600 !important;
    letter-spacing: -0.005em;
    white-space: nowrap !important;
    transition: transform 0.22s cubic-bezier(0.22, 1, 0.36, 1),
                background-color 0.22s ease,
                color 0.22s ease,
                border-color 0.22s ease,
                box-shadow 0.22s ease !important;
}
[data-testid="stTabs"] [data-testid="stTab"] p,
[data-testid="stTabs"] button[role="tab"] p {
    margin: 0 !important;
    padding: 0 0.12rem !important;
    line-height: 1.35 !important;
}
[data-testid="stTabs"] [data-testid="stTab"]:hover,
[data-testid="stTabs"] button[role="tab"]:hover {
    background: var(--surface) !important;
    color: var(--forest) !important;
    border-color: var(--moss) !important;
    transform: translateY(-2px);
    box-shadow: 0 6px 14px -4px rgba(22, 48, 32, 0.13) !important;
}
[data-testid="stTabs"] [data-testid="stTab"]:active,
[data-testid="stTabs"] button[role="tab"]:active {
    transform: translateY(0) scale(0.97) !important;
}
[data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"],
[data-testid="stTabs"] [data-testid="stTab"][data-selected],
[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
    background: var(--forest) !important;
    color: var(--paper) !important;
    border-color: var(--forest) !important;
    box-shadow: 0 6px 15px -4px rgba(22, 48, 32, 0.28) !important;
}
[data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"] p,
[data-testid="stTabs"] [data-testid="stTab"][data-selected] p,
[data-testid="stTabs"] button[role="tab"][aria-selected="true"] p {
    color: var(--paper) !important;
}
[data-testid="stTabs"] [data-baseweb="tab-highlight"],
[data-testid="stTabs"] .react-aria-SelectionIndicator {
    display: none !important;
}
[data-testid="stTabs"] > div > div[role="tablist"] {
    border-bottom: none !important;
}
[data-testid="stTabs"] [data-baseweb="tab-panel"] {
    padding-top: 1.15rem !important;
}

[data-testid="stMetric"] {
    background: var(--cream-soft) !important;
    border: 1px solid var(--line-strong) !important;
    border-radius: 16px !important;
    padding: 0.95rem 1.1rem !important;
}
[data-testid="stMetricValue"] {
    font-family: var(--font-serif) !important;
    color: var(--forest) !important;
}

/* Footer Minimal */
.botaniq-footer {
    margin-top: 2.6rem;
    padding-top: 1.35rem;
    border-top: 1px solid var(--line);
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 0.75rem;
    font-size: 0.75rem;
    color: var(--muted);
}
.botaniq-footer strong {
    font-family: var(--font-serif) !important;
    font-size: 0.98rem;
    color: var(--forest);
}

/* ---------- Responsif ---------- */
@media (max-width: 960px) {
    .editorial-hero { grid-template-columns: 1fr; gap: 1rem; }
    .telemetry-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .arch-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .contoh-split { grid-template-columns: 1fr; }
}
@media (max-width: 600px) {
    .bento-metrics { grid-template-columns: 1fr; }
    .telemetry-grid { grid-template-columns: 1fr; }
    .arch-grid { grid-template-columns: 1fr; }
    .nav-sub { display: none; }
    .kernel-body { flex-direction: column; }
}
/* ---------- NEO-ORGANIC & EDITORIAL LAB (DESIGN_SPEC; frontend-only, backend tidak diubah) ---------- */
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #F7F5EE; --surface-organic: #EFECE2; --card: #EFECE2; --cream: #EFECE2;
    --brand: #163020; --brand-2: #2E6F40; --brand-soft: #E7ECE2; --accent: #C85A32;
    --ink: #1A241E; --muted-organic: #5C665F; --line: #DCD7C9; --line-strong: #DCD7C9;
    --dark: #163020; --amber: #C85A32; --amber-soft: #F4E4DA; --red: #C85A32; --red-soft: #F4E4DA;
    --radius: 20px;
    --font-serif: 'Fraunces', Georgia, serif;
    --font-sans: 'Plus Jakarta Sans', 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    --font-mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
}
/* palet DESIGN_SPEC: warm alabaster + botanical + terracotta/emerald; tanpa purple; tanpa drop-shadow tebal */
.stApp { background: #F7F5EE !important; color: #1A241E !important; font-family: var(--font-sans) !important; }
.stApp h1, .stApp h2, .stApp h3, h1, h2, h3, .hero h1, .section-head h2, .kpi-value, .panel-title,
.summary-head, .brand-name, .editorial-hero h1, .arch-card h3, [data-testid="stMetricValue"] { font-family: var(--font-serif) !important; }
.kpi-top, .panel-sub, .section-note, .scanner-sub, .scanner-count, .hero-badge, .meta-chip, .summary-label,
.sc-value, .sc-sub, .sc-top, .step-no, .badge, .kernel-label, .tele-label, .kernel-dim, [data-testid="stMetricLabel"] p,
[data-testid="stCaptionContainer"] p, .stApp code, .stApp pre, .mono, .matrix, .kernel, .font-mono { font-family: var(--font-mono) !important; }
.stApp { --muted: #5C665F; }
.stApp .stMarkdown p, .stApp .stMarkdown li { color: #1A241E; }

.st-key-control_card, .st-key-preview_card, .kpi, .summary-card, .contoh-card, .step-card, .scanner-shell,
[data-testid="stMetric"], .item-card, .sortir-card, .recent-card, .tele-card, .arch-card, .kernel-box, .rec-box, .hist-box,
[data-testid="stTabs"] [role="tablist"], .editorial-hero, .telemetry-grid, .bento-metrics {
    background: #EFECE2 !important; border: 1px solid #DCD7C9 !important; border-radius: var(--radius) !important; box-shadow: none !important;
}
.kpi, .contoh-card, .step-card, .tele-card, .arch-card { background: #F3F1E9 !important; }
.summary-card, .scanner-shell, [data-testid="stMetric"], .item-card { background: #EFECE2 !important; }
.scanner-shell { background: #14211B !important; border-color: #23352B !important; }
.st-key-control_card, .st-key-preview_card { background: #EFECE2 !important; }

.stButton button, [data-testid="stBaseButton-primary"], [data-testid="stDownloadButton"] button, button[type="submit"] {
    background: #163020 !important; color: #FFFFFF !important; border: 1px solid #163020 !important; border-radius: 12px !important; box-shadow: none !important;
}
.stButton button p, [data-testid="stDownloadButton"] button p { color: #FFFFFF !important; }
.stButton button:hover, [data-testid="stDownloadButton"] button:hover { background: #2E6F40 !important; border-color: #2E6F40 !important; }
[data-testid="stButtonGroup"] button[data-selected] { background: #163020 !important; color: #FFFFFF !important; border-color: #163020 !important; }
[data-testid="stButtonGroup"] button[data-selected] p { color: #FFFFFF !important; }
[data-testid="stButtonGroup"] button { border-radius: 12px !important; border: 1px solid #DCD7C9 !important; }
[data-testid="stFileUploaderDropzone"] { border: 1.5px dashed #DCD7C9 !important; background: #F3F1E9 !important; border-radius: 16px !important; }
[data-testid="stFileUploaderDropzone"]:hover { border-color: #2E6F40 !important; }
.badge-segar { background: #E4EFE6 !important; color: #2E6F40 !important; border-color: #C9DECF !important; }
.badge-ragu { background: #F4E4DA !important; color: #9A4A24 !important; border-color: #E8CDB8 !important; }
.badge-busuk { background: #F4E4DA !important; color: #C85A32 !important; border-color: #E8CDB8 !important; }
.fill-segar { background: #2E6F40 !important; } .fill-ragu, .fill-busuk { background: #C85A32 !important; }

/* hero editorial + kicker; tanpa purple gradasi */
.editorial-hero { border-radius: 24px !important; box-shadow: none !important; }
.section-head h2::after { background: #2E6F40 !important; }
.hero-kicker { display: inline-flex; margin: 0.2rem 0 0.9rem; font-family: var(--font-mono); font-size: 0.66rem; letter-spacing: 0.04em; color: rgba(255,255,255,0.72); border: 1px solid rgba(255,255,255,0.16); background: rgba(255,255,255,0.07); padding: 0.32rem 0.6rem; border-radius: 999px; }

/* ---------- BENTO GRID ASIMETRIS ---------- */
div[data-testid="stHorizontalBlock"]:has(.st-key-control_card),
div[data-testid="stHorizontalBlock"]:has([data-testid="stFileUploader"]) {
    display: grid !important; grid-template-columns: minmax(0, 1.06fr) minmax(0, 0.94fr) !important; gap: 1.25rem !important; align-items: start !important;
}
div[data-testid="stHorizontalBlock"]:has(.st-key-control_card) > div[data-testid="stColumn"],
div[data-testid="stHorizontalBlock"]:has([data-testid="stFileUploader"]) > div[data-testid="stColumn"] { width: 100% !important; flex: 1 1 auto !important; min-width: 0 !important; }
div[data-testid="stHorizontalBlock"]:has([data-testid="stFileUploader"]) > div[data-testid="stColumn"]:first-child,
div[data-testid="stHorizontalBlock"]:has([data-testid="stFileUploader"]) > div[data-testid="stColumn"]:last-child {
    background: #EFECE2 !important; border: 1px solid #DCD7C9 !important; border-radius: var(--radius) !important; padding: 1.25rem !important; box-shadow: none !important;
}
.st-key-preview_card { display: flex; flex-direction: column; gap: 0.85rem; }
.kpi-grid { display: grid; grid-template-columns: repeat(4, minmax(0,1fr)); gap: 0.75rem; }
.telemetry-grid { display: grid; grid-template-columns: repeat(4, minmax(0,1fr)); gap: 0.75rem; }
.bento-metrics { display: grid; grid-template-columns: repeat(3, minmax(0,1fr)); gap: 0.85rem; }
.contoh-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(150px,1fr)); gap: 0.85rem; }
.contoh-split { display: grid; grid-template-columns: 1fr 1fr; gap: 1.1rem; }
@media (max-width: 1100px) { .kpi-grid, .telemetry-grid { grid-template-columns: repeat(2, minmax(0,1fr)); } }
@media (max-width: 960px) {
    div[data-testid="stHorizontalBlock"]:has(.st-key-control_card),
    div[data-testid="stHorizontalBlock"]:has([data-testid="stFileUploader"]) { grid-template-columns: minmax(0,1fr) !important; }
    .kpi-grid, .telemetry-grid, .bento-metrics { grid-template-columns: repeat(2, minmax(0,1fr)); }
    .contoh-split { grid-template-columns: 1fr; }
}
@media (max-width: 520px) { .kpi-grid, .telemetry-grid { grid-template-columns: minmax(0,1fr); } }
:focus-visible { outline: 2px solid #2E6F40; outline-offset: 2px; }
@media (prefers-reduced-motion: reduce) { *, *::before, *::after { animation-duration: 0.001ms !important; transition-duration: 0.001ms !important; } }

/* ---------- Panduan Akuisisi Sampel Optimal: kontras kuat, tidak nyatu ---------- */
.rec-box {
    background: #163020 !important;
    color: #F7F5EE !important;
    border: 1px solid #2E6F40 !important;
    border-radius: 18px !important;
    box-shadow: none !important;
}
.rec-box .rec-icon { background: #F4E4DA !important; color: #C85A32 !important; border: 1px solid #DCD7C9 !important; }
.rec-box .rec-title { color: #F7F5EE !important; font-weight: 700 !important; }
.rec-box .rec-text { color: #EFECE2 !important; }
.rec-box .rec-text strong, .rec-box strong { color: #FFFFFF !important; font-weight: 800 !important; }
.rec-box .rec-top3 { color: #EFECE2 !important; border-top-color: rgba(247,245,238,0.25) !important; }
.rec-box:hover { background: #1A241E !important; border-color: #2E6F40 !important; box-shadow: none !important; }

/* ---------- Layer Visualisasi Viewport: scroll horizontal + smooth ---------- */
.st-key-viewport_layer_scroll { max-width: 100% !important; min-width: 0 !important; }
.st-key-viewport_layer { min-width: 0 !important; max-width: 100% !important; }
.st-key-viewport_layer_scroll [data-testid="stButtonGroup"],
.st-key-viewport_layer [data-testid="stButtonGroup"] {
    display: flex !important;
    flex-wrap: nowrap !important;
    overflow-x: scroll !important;
    overflow-y: hidden !important;
    max-width: 100% !important;
    width: 100% !important;
    padding: 0.25rem 0.25rem 0.65rem !important;
    scroll-snap-type: x proximity;
    scroll-padding-inline: 0.5rem;
    overscroll-behavior-x: contain;
    scroll-behavior: smooth;
    scrollbar-width: thin;
    scrollbar-color: #163020 #E7ECE2;
    scrollbar-gutter: stable;
    -webkit-overflow-scrolling: touch;
}
.st-key-viewport_layer [data-testid="stButtonGroup"] button {
    flex: 0 0 auto !important;
    min-width: max-content !important;
    white-space: nowrap !important;
    scroll-snap-align: start;
}
.st-key-viewport_layer [data-testid="stButtonGroup"]::-webkit-scrollbar { height: 8px; }
.st-key-viewport_layer [data-testid="stButtonGroup"]::-webkit-scrollbar-track { background: #E7ECE2; border-radius: 999px; }
.st-key-viewport_layer [data-testid="stButtonGroup"]::-webkit-scrollbar-thumb { background: #163020; border-radius: 999px; }

/* ---------- Whole web smooth scroll + scroll reveal ---------- */
html, body, * { scroll-behavior: smooth; }
html { scroll-padding-top: 5rem; }
body { overscroll-behavior-y: smooth; }
[style*="overflow"] , pre, table, textarea, [data-testid="stDataFrame"], [data-testid="stTabs"], [role="tablist"] {
    scrollbar-width: thin; scrollbar-color: #163020 #E7ECE2; scroll-behavior: smooth;
}
[data-testid="stSpinner"], .stSpinner, [data-testid="stSkeleton"], .stSkeleton,
.stSpinner > div, [data-testid="stSpinner"] p {
    border-radius: 12px !important;
    background: #EFECE2 !important;
    color: transparent !important;
    border: 1px solid #DCD7C9 !important;
}
[data-testid="stSpinner"]::before, .stSpinner::before, [data-testid="stSkeleton"]::before, .stSkeleton::before {
    content: "";
    position: absolute;
    inset: 0;
    border-radius: 12px;
    background: linear-gradient(90deg, rgba(239,236,226,0) 0%, rgba(247,245,238,0.95) 50%, rgba(239,236,226,0) 100%);
    background-size: 220% 100%;
    animation: botaniqShimmer 1.45s ease-in-out infinite;
    pointer-events: none;
}
[data-testid="stSpinner"], .stSpinner, [data-testid="stSkeleton"], .stSkeleton { position: relative; overflow: hidden; }
.reveal {
    opacity: 0;
    transform: translateY(22px);
    transition: opacity 0.58s cubic-bezier(0.22, 1, 0.36, 1), transform 0.58s cubic-bezier(0.22, 1, 0.36, 1);
    will-change: opacity, transform;
}
.reveal.is-visible { opacity: 1; transform: none; }
.reveal-left { transform: translateX(-24px); }
.reveal-left.is-visible { transform: none; }
.reveal-right { transform: translateX(24px); }
.reveal-right.is-visible { transform: none; }
@media (prefers-reduced-motion: reduce) {
    html { scroll-behavior: auto; }
    .st-key-viewport_layer [data-testid="stButtonGroup"] { scroll-behavior: auto; }
    .reveal, .reveal-left, .reveal-right { opacity: 1 !important; transform: none !important; transition: none !important; }
}

</style>
"""


def _akurasi_laporan() -> str:
  try:
    teks = (FOLDER / "laporan.txt").read_text(encoding="utf-8")
    for baris in teks.splitlines():
      if baris.strip().startswith("accuracy"):
        bagian = baris.split()
        for tok in bagian:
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
          <span>Spatial Filtering • Konvolusi Kernel • Ekstraksi HSV • Segmentasi Tepi · P01–P10</span>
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


def _skeleton_viewport_html() -> str:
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
  return _html_bersih("""
  <div class="report-top">
    <div style="flex:1;min-width:200px;">
      <div class="skel" style="height:12px;width:58%;margin-bottom:0.65rem;"></div>
      <div class="skel" style="height:34px;width:72%;"></div>
    </div>
    <div class="skel" style="height:46px;width:168px;border-radius:16px;"></div>
  </div>

  <div class="bento-metrics">
    <div class="bento-box">
      <div class="skel" style="height:11px;width:62%;margin-bottom:0.7rem;"></div>
      <div class="skel" style="height:28px;width:52%;margin-bottom:0.65rem;"></div>
      <div class="skel" style="height:8px;width:100%;border-radius:999px;"></div>
    </div>
    <div class="bento-box">
      <div class="skel" style="height:11px;width:58%;margin-bottom:0.7rem;"></div>
      <div class="skel" style="height:28px;width:78%;margin-bottom:0.55rem;"></div>
      <div class="skel" style="height:11px;width:68%;"></div>
    </div>
    <div class="bento-box">
      <div class="skel" style="height:11px;width:60%;margin-bottom:0.7rem;"></div>
      <div class="skel" style="height:28px;width:48%;margin-bottom:0.55rem;"></div>
      <div class="skel" style="height:11px;width:82%;"></div>
    </div>
  </div>

  <div class="telemetry-section">
    <div class="telemetry-head">
      <div class="skel" style="height:12px;width:46%;"></div>
      <div class="skel" style="height:12px;width:26%;"></div>
    </div>
    <div class="telemetry-grid">
      <div class="tele-card">
        <div class="skel" style="height:10px;width:70%;margin-bottom:0.45rem;"></div>
        <div class="skel" style="height:16px;width:88%;margin-bottom:0.35rem;"></div>
        <div class="skel" style="height:10px;width:65%;"></div>
      </div>
      <div class="tele-card">
        <div class="skel" style="height:10px;width:72%;margin-bottom:0.45rem;"></div>
        <div class="skel" style="height:16px;width:60%;margin-bottom:0.35rem;"></div>
        <div class="skel" style="height:10px;width:75%;"></div>
      </div>
      <div class="tele-card">
        <div class="skel" style="height:10px;width:74%;margin-bottom:0.45rem;"></div>
        <div class="skel" style="height:16px;width:58%;margin-bottom:0.35rem;"></div>
        <div class="skel" style="height:10px;width:70%;"></div>
      </div>
      <div class="tele-card">
        <div class="skel" style="height:10px;width:68%;margin-bottom:0.45rem;"></div>
        <div class="skel" style="height:16px;width:55%;margin-bottom:0.35rem;"></div>
        <div class="skel" style="height:10px;width:72%;"></div>
      </div>
    </div>
    <div class="hist-box">
      <div class="skel" style="height:10px;width:55%;margin-bottom:0.55rem;"></div>
      <div class="skel" style="height:52px;width:100%;"></div>
    </div>
  </div>

  <div class="param-section">
    <div class="param-head">
      <div class="skel" style="height:12px;width:42%;"></div>
      <div class="skel" style="height:12px;width:28%;"></div>
    </div>
    <div class="param-row">
      <div class="skel" style="height:11px;width:64%;margin-bottom:0.4rem;"></div>
      <div class="skel" style="height:8px;width:100%;border-radius:999px;"></div>
    </div>
    <div class="param-row">
      <div class="skel" style="height:11px;width:56%;margin-bottom:0.4rem;"></div>
      <div class="skel" style="height:8px;width:100%;border-radius:999px;"></div>
    </div>
    <div class="param-row">
      <div class="skel" style="height:11px;width:52%;margin-bottom:0.4rem;"></div>
      <div class="skel" style="height:8px;width:100%;border-radius:999px;"></div>
    </div>
  </div>

  <div class="rec-box">
    <div class="skel-dark" style="width:38px;height:38px;border-radius:11px;flex-shrink:0;"></div>
    <div style="flex:1;">
      <div class="skel-dark" style="height:16px;width:48%;margin-bottom:0.55rem;"></div>
      <div class="skel-dark" style="height:12px;width:92%;margin-bottom:0.35rem;"></div>
      <div class="skel-dark" style="height:12px;width:74%;"></div>
    </div>
  </div>
  """)


def _gambar_ke_base64(img: Image.Image, max_w: int = 760) -> str:
  salinan = img.copy()
  salinan.thumbnail((max_w, max_w))
  buf = io.BytesIO()
  salinan.save(buf, format="JPEG", quality=88)
  return base64.b64encode(buf.getvalue()).decode("utf-8")


def _svg_histogram_rgb(hist_rgb: list[np.ndarray]) -> str:
  r_h, g_h, b_h = [np.asarray(h, dtype=np.float32) for h in hist_rgb]
  max_v = float(max(r_h.max(), g_h.max(), b_h.max(), 1.0))
  w, h = 480.0, 56.0
  n = len(r_h)
  step = w / max(1, n - 1)

  def _poly(arr: np.ndarray) -> str:
    pts = []
    for idx, val in enumerate(arr):
      x = idx * step
      y = h - 4.0 - (float(val) / max_v) * (h - 10.0)
      pts.append(f"{x:.1f},{y:.1f}")
    return f"0,{h:.1f} " + " ".join(pts) + f" {w:.1f},{h:.1f}"

  return (
      f'<svg viewBox="0 0 {int(w)} {int(h)}" preserveAspectRatio="none" '
      'style="width:100%;height:54px;display:block;border-radius:10px;background:#F7F5EE;border:1px solid rgba(24,26,23,0.08);">'
      f'<polygon points="{_poly(r_h)}" fill="rgba(200,75,49,0.22)" stroke="#C84B31" stroke-width="1.4"/>'
      f'<polygon points="{_poly(g_h)}" fill="rgba(45,90,63,0.24)" stroke="#2D5A3F" stroke-width="1.5"/>'
      f'<polygon points="{_poly(b_h)}" fill="rgba(217,119,6,0.16)" stroke="#D97706" stroke-width="1.2"/>'
      "</svg>"
  )


def _info_kernel(filter_mode: str, pakai_clahe: bool) -> dict:
  if filter_mode == "Sharpen":
    return {
        "dim": "High-Pass 3×3",
        "title": "Laplacian Image Sharpening",
        "desc": "Mempertegas transisi intensitas tepi dan tekstur permukaan pada citra yang agak kabur (blur).",
        "matrix": "[  0 -1  0 ]\n[ -1  5 -1 ]\n[  0 -1  0 ]",
    }
  if filter_mode == "Gaussian":
    return {
        "dim": "Kernel 3×3 (σ=1.1)",
        "title": "Gaussian Smoothing / Lowpass Filter",
        "desc": "Melemahkan frekuensi tinggi (noise kamera) dengan pembobotan Gaussian agar permukaan kulit halus sebelum segmentasi.",
        "matrix": "[ 1  2  1 ]\n[ 2  4  2 ] /16\n[ 1  2  1 ]",
    }
  if filter_mode == "Median":
    return {
        "dim": "Ordered Stat 3×3",
        "title": "Median Filtering (Reduksi Salt & Pepper)",
        "desc": "Filter non-linear tanpa koefisien kernel; mengganti piksel tengah dengan nilai median 9 tetangga untuk menghapus bintik derau.",
        "matrix": "Sort(S_xy)\nMedian[4]\n(Non-Linear)",
    }
  if pakai_clahe:
    return {
        "dim": "CLAHE Tile 8×8",
        "title": "Contrast Limited Adaptive Histogram Equalization",
        "desc": "Menyeimbangkan kontras lokal pada kanal Luminance (L) ruang warna LAB dengan clipLimit=1.8 agar detail lesi terlihat jelas.",
        "matrix": "LAB → L-Chan\nClip : 1.8\nGrid : 8×8",
    }
  return {
      "dim": "Identity 3×3",
      "title": "Citra Asli Full-Color (24-bit RGB)",
      "desc": "Menampilkan sinyal citra asli f(x,y) tanpa modifikasi kernel ketetanggaan. Aktifkan Median, Gaussian, Sharpen, atau CLAHE untuk restorasi.",
      "matrix": "[ 0  0  0 ]\n[ 0  1  0 ]\n[ 0  0  0 ]",
  }


def _rgb_ke_hsv(arr_rgb: np.ndarray) -> np.ndarray:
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
  rgb = arr_rgb.astype(np.float32)
  r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
  y = 0.299 * r + 0.587 * g + 0.114 * b
  cr = (r - y) * 0.713 + 128.0
  cb = (b - y) * 0.564 + 128.0
  return np.stack([y, cr, cb], axis=-1)


def _morph_dilate(mask: np.ndarray, radius: int) -> np.ndarray:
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
  m = np.asarray(mask, dtype=bool)
  return np.logical_not(_morph_dilate(np.logical_not(m), radius))


def _deteksi_tepi_sobel_laplacian(
    gray: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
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


def _bersihkan_jaring_untuk_cnn(crop: Image.Image) -> tuple[Image.Image, bool]:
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


def _segmentasi_objek_utama(
    img_sumber: Image.Image,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
  """Segmentasi 1 objek utama di citra menggunakan Thresholding Otsu + Morfologi."""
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


def _pad_persegi(
    img: Image.Image, warna_latar: tuple[int, int, int] = (255, 255, 255)
) -> Image.Image:
  """Menambahkan padding persegi (letterbox) agar rasio aspek buah lonjong tidak gepeng saat resize."""
  w, h = img.size
  sisi = max(w, h)
  kanvas = Image.new("RGB", (sisi, sisi), warna_latar)
  kanvas.paste(img, ((sisi - w) // 2, (sisi - h) // 2))
  return kanvas


def _terapkan_denoise(img: Image.Image, mode: str) -> Image.Image:
  """Filter spasial peredam derau & penajam tepi (P02/P05)."""
  if mode == "Median":
    return img.filter(ImageFilter.MedianFilter(size=3))
  if mode == "Gaussian":
    return img.filter(ImageFilter.GaussianBlur(radius=1.1))
  if mode == "Sharpen":
    kernel_tajam = ImageFilter.Kernel(
        size=(3, 3),
        kernel=(0, -1, 0, -1, 5, -1, 0, -1, 0),
        scale=1,
    )
    return img.filter(kernel_tajam)
  return img


def _metrik_kualitas(a: Image.Image, b: Image.Image) -> dict:
  """MSE, PSNR, dan SSIM antara citra asli dan citra hasil pemrosesan (P05)."""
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


def _estimasi_kematangan(
    jenis: str, h_med: float, s_med: float, v_med: float, persen_rusak: float
) -> str:
  """Estimasi kematangan dari warna HSV (P04)."""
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


def _diagnosis_objek(
    status_label: str,
    prob_busuk: float,
    persen_rusak: float,
    persen_jamur: float,
    sobel_val: float,
) -> str:
  if status_label == "Perlu Cek Ulang":
    return "Skor klasifikasi/kerusakan berada di area batas — cek pencahayaan & bercak pada permukaan sampel."
  if prob_busuk < 0.38 and persen_rusak < 8.0:
    return "Jaringan epidermis sehat & pigmen kulit cerah. Ideal untuk konsumsi segar maupun distribusi rantai dingin."
  if prob_busuk < 0.38:
    return "Memar ringan / oksidasi permukaan terdeteksi. Disarankan segera dikonsumsi atau diolah."
  if persen_jamur >= 4.0:
    return "Terdeteksi indikasi infeksi kapang / jamur pascapanen pada permukaan kulit. Tidak disarankan dikonsumsi."
  if sobel_val > 0.28 and persen_rusak < 14.0:
    return "Dehidrasi & kerutan fisiologis terdeteksi dari gradien tepi Sobel. Segera simpan di chiller untuk menahan susut bobot."
  return "Nekrosis jaringan / antraknosa / kerusakan sel dominan. Pisahkan sampel dari stok segar lainnya."


def _gambar_kotak_deteksi(gambar: Image.Image, hasil: dict) -> Image.Image:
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


def enhance_ringan(pil_img: Image.Image) -> Image.Image:
  rgb = np.array(pil_img.convert("RGB"), dtype=np.uint8)
  lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
  l_chan, a_chan, b_chan = cv2.split(lab)
  clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
  merged = cv2.merge((clahe.apply(l_chan), a_chan, b_chan))
  return Image.fromarray(cv2.cvtColor(merged, cv2.COLOR_LAB2RGB))


@st.cache_resource
def muat_model():
  folder_model = Path(__file__).resolve().parent / "model"
  model = keras.models.load_model(folder_model / "cek_segar.keras")
  with open(folder_model / "kelas.json", "r", encoding="utf-8") as f:
    kelas = json.load(f)
  return model, kelas


def analisis_citra_tunggal(
    model,
    kelas: list[str],
    gambar: Image.Image,
    ambang_dataset: float = 0.52,
    use_enhancement: bool = False,
    filter_mode: str = "Tanpa Filter",
) -> dict:
  w_asli, h_asli = gambar.size
  gambar_proses = _terapkan_denoise(gambar, filter_mode)
  img_256 = gambar_proses.resize((256, 256), Image.BILINEAR)
  img_enh_256 = enhance_ringan(img_256) if use_enhancement else img_256
  metrik_kualitas = _metrik_kualitas(img_256, img_enh_256)

  arr_rgb = np.array(img_256, dtype=np.uint8)
  hsv = _rgb_ke_hsv(arr_rgb)
  ycrcb = _rgb_ke_ycrcb(arr_rgb)
  gray = ycrcb[..., 0] / 255.0
  h_ch, s_ch, v_ch = hsv[..., 0], hsv[..., 1], hsv[..., 2]
  cr_ch = ycrcb[..., 1]

  mask_fg, (x1, y1, x2, y2) = _segmentasi_objek_utama(gambar_proses)
  mag_sobel, lap_map = _deteksi_tepi_sobel_laplacian(gray)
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
  crop_clean, ada_jaring = _bersihkan_jaring_untuk_cnn(crop_box)
  img_full = gambar_proses.copy()

  # Netralkan latar belakang di luar masker objek pada crop_clean agar mirip dataset latih
  mask_full_res = (
      np.array(
          Image.fromarray(np.uint8(mask_fg) * 255).resize(
              (w_asli, h_asli), Image.NEAREST
          )
      )
      > 127
  )
  mask_crop = mask_full_res[oy1:oy2, ox1:ox2]
  arr_crop = np.array(crop_clean, dtype=np.uint8)
  if mask_crop.shape[:2] == arr_crop.shape[:2] and np.mean(mask_crop) > 0.15:
    arr_crop[~mask_crop] = 255
  crop_clean = Image.fromarray(arr_crop)

  if use_enhancement:
    crop_clean = enhance_ringan(crop_clean)
    img_full = enhance_ringan(img_full)

  x_crop = np.array(
      _pad_persegi(crop_clean).resize((UKURAN, UKURAN), Image.BILINEAR),
      dtype=np.float32,
  )
  x_full = np.array(
      _pad_persegi(img_full).resize((UKURAN, UKURAN), Image.BILINEAR),
      dtype=np.float32,
  )
  preds = model.predict(np.stack([x_full, x_crop], axis=0), verbose=0)
  prob_vec = 0.30 * preds[0] + 0.70 * preds[1]
  hasil_cnn = simpulkan(prob_vec, kelas)

  # Hitung probabilitas busuk khusus pada jenis komoditas yang terdeteksi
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
  p_rusak = ((n_nek + n_jam) / (float(n_kulit) + 1e-8)) * 100.0
  p_jamur = (n_jam / (float(n_kulit) + 1e-8)) * 100.0
  sobel_obj = float(np.mean(mag_sobel[kulit_interior]))

  prob_visual_busuk = float(np.clip(p_rusak / 32.0, 0.0, 1.0))
  yakin_jenis = float(hasil_cnn["yakin_jenis"])
  if ada_jaring:
    prob_busuk_akhir = float(0.45 * cnn_busuk + 0.55 * prob_visual_busuk)
  else:
    bobot_cnn = 0.85 if yakin_jenis >= 0.70 else 0.72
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

  objek_info = {
      "box": (bx1, by1, bx2, by2),
      "jenis": jenis_terpilih,
      "yakin_jenis": yakin_jenis,
      "di_bawah_ambang": yakin_jenis < ambang_dataset,
      "busuk": prob_busuk_akhir,
      "status_kondisi": status_kondisi,
      "skor_segar": skor_segar,
      "grade": grade,
      "persen_rusak": float(p_rusak),
      "sobel_mean": float(sobel_obj),
      "kematangan": _estimasi_kematangan(
          jenis_terpilih, h_med, s_med, v_med, p_rusak
      ),
      "diagnosis_singkat": _diagnosis_objek(
          status_kondisi, prob_busuk_akhir, p_rusak, p_jamur, sobel_obj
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
      "persen_nekrosis": (float(n_nek) / (float(n_kulit) + 1e-8)) * 100.0,
      "persen_jamur": (float(n_jam) / (float(n_kulit) + 1e-8)) * 100.0,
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


CONTOH_DIR = FOLDER.parent / "contoh"


def _contoh_b64(rel: str) -> str:
  try:
    return base64.b64encode((CONTOH_DIR.parent / rel).read_bytes()).decode("ascii")
  except Exception:
    return ""


def _kartu_contoh(item: dict, kind: str) -> str:
  rel = item.get(kind)
  src = _contoh_b64(rel) if rel else ""
  nama = html.escape(str(item.get("nama", item.get("kelas", ""))))
  if kind == "segar":
    label, tag_cls = "Layak konsumsi · Segar", "tag-segar"
  else:
    label, tag_cls = "Tidak layak · Busuk", "tag-busuk"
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
  try:
    katalog = json.loads((CONTOH_DIR / "katalog.json").read_text(encoding="utf-8"))
  except Exception:
    return ""
  segar_cards = "".join(_kartu_contoh(it, "segar") for it in katalog if it.get("segar"))
  busuk_cards = "".join(_kartu_contoh(it, "busuk") for it in katalog if it.get("busuk"))
  if not segar_cards and not busuk_cards:
    return ""
  total = len(katalog)
  return f"""
  <section class="contoh-section">
    <div class="contoh-header">
      <div>
        <span class="arch-kicker">SAMPEL UJI KALIBRASI DATASET</span>
        <h3>Contoh buah &amp; sayur: segar vs busuk</h3>
      </div>
      <span class="vp-badge">{total} Jenis Komoditas · Dataset Lokal</span>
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


def _arsitektur_html() -> str:
  return """
  <section class="arch-section">
    <span class="arch-kicker">ARSITEKTUR PENGOLAHAN CITRA</span>
    <h2 class="arch-title">Implementasi Algoritma Pengolahan Citra pada Kualitas Pangan.</h2>
    <div class="arch-grid">
      <div class="arch-card">
        <div class="arch-badge" style="background:rgba(22,48,32,0.1);color:#163020;">P02–P05</div>
        <h4>Restorasi &amp; Spatial Filtering</h4>
        <p>Menggunakan <strong>Gaussian LPF</strong> dan <strong>Median Filter</strong> (non-linear) untuk mereduksi <em>salt &amp; pepper noise</em>, <strong>Sharpen</strong> untuk penajaman tepi, serta <strong>CLAHE</strong> pada kanal Luminance LAB.</p>
      </div>
      <div class="arch-card">
        <div class="arch-badge" style="background:rgba(217,119,6,0.14);color:#D97706;">P04</div>
        <h4>Ekstraksi Ruang Warna HSV</h4>
        <p>Mengonversi RGB 24-bit ke model <strong>HSV (Hue, Saturation, Value)</strong> untuk memisahkan degradasi klorofil (hijau) menuju karotenoid, antosianin, maupun bercak gelap.</p>
      </div>
      <div class="arch-card">
        <div class="arch-badge" style="background:rgba(200,75,49,0.14);color:#C84B31;">P07–P09</div>
        <h4>Deteksi Tepi &amp; Segmentasi</h4>
        <p>Konvolusi gradien pertama <strong>Sobel</strong> dan turunan kedua <strong>Laplacian</strong> mendeteksi kerutan dehidrasi, lalu <strong>Thresholding Otsu</strong> mempartisi objek dan lesi nekrosis.</p>
      </div>
      <div class="arch-card">
        <div class="arch-badge" style="background:rgba(45,90,63,0.14);color:#2D5A3F;">CNN</div>
        <h4>Klasifikasi MobileNetV3</h4>
        <p>Menggabungkan ciri morfologi permukaan (persentase area rusak &amp; kapang) dengan probabilitas jaringan saraf konvolusional <strong>MobileNetV3</strong> untuk keputusan sortir.</p>
      </div>
    </div>
  </section>
  """


_contoh_markup = _contoh_html()

# ==============================================================================
# WORKSPACE BENTO 2 KOLOM (5:7)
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

    st.caption("Tahapan pemrosesan citra dari segmentasi biner Otsu hingga deteksi tepi Sobel.")

    sumber = st.segmented_control(
        "Sumber Akuisisi Citra",
        ["🖼️ Upload Galeri", "📷 Scan Kamera"],
        default="🖼️ Upload Galeri",
        key="sumber_foto",
    )
    if sumber is None:
      sumber = "🖼️ Upload Galeri"

    if sumber == "📷 Scan Kamera":
      berkas = st.camera_input(
          "Ambil foto buah / sayur", label_visibility="collapsed"
      )
    else:
      berkas = st.file_uploader(
          "Unggah foto buah atau sayur (JPG / PNG)",
          type=["jpg", "jpeg", "png"],
          label_visibility="collapsed",
      )

    filter_mode = st.segmented_control(
        "Pipeline Penapisan Citra (Spatial Filter)",
        ["Tanpa Filter", "Median", "Gaussian", "Sharpen"],
        default="Tanpa Filter",
        help="Median untuk noise bintik, Gaussian untuk noise halus, Sharpen untuk mempertegas foto agak blur.",
    )
    if filter_mode is None:
      filter_mode = "Tanpa Filter"

    pakai_enhancement = st.toggle(
        "Enhancement Kontras CLAHE (Kanal L - LAB)",
        value=False,
        help="Meningkatkan kontras lokal pada kanal Luminance (L) ruang warna LAB.",
    )

    ambang_dataset = st.slider(
        "Ambang Keyakinan Model",
        min_value=0.35,
        max_value=0.90,
        value=0.52,
        step=0.03,
        help="Menampilkan peringatan jika keyakinan klasifikasi jenis di bawah ambang ini.",
    )

    k_info = _info_kernel(filter_mode, pakai_enhancement)
    st.markdown(
        _html_bersih(f"""
        <div class="kernel-panel">
          <div class="kernel-head">
            <span class="kernel-head-title">Matriks Konvolusi &amp; Parameter</span>
            <span class="kernel-head-dim">{html.escape(k_info['dim'])}</span>
          </div>
          <div class="kernel-body">
            <div class="kernel-matrix-box">{html.escape(k_info['matrix'])}</div>
            <div>
              <div class="kernel-desc-title">{html.escape(k_info['title'])}</div>
              <div class="kernel-desc-text">{html.escape(k_info['desc'])}</div>
            </div>
          </div>
        </div>
        """),
        unsafe_allow_html=True,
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

  with col_kiri:
    with st.container(key="viewport_layer_scroll"):
      mode_view = st.segmented_control(
          "Layer Visualisasi Viewport",
          ["Lokalisasi CNN", "Citra Asli", "Tepi Sobel", "Segmentasi Lesi", "Biner Otsu", "Ruang HSV"],
          default="Lokalisasi CNN",
          key="viewport_layer",
      )
    if mode_view is None:
      mode_view = "Lokalisasi CNN"

  peta_img = {
      "Lokalisasi CNN": (hasil_scan["vis_deteksi"], "MODE: DETEKSI OBJEK & BOUNDING BOX"),
      "Citra Asli": (gambar, f"MODE: CITRA INPUT ({filter_mode.upper()})"),
      "Tepi Sobel": (hasil_scan["vis_sobel"], "P07: GRADIEN TEPI SOBEL M = √(Gx²+Gy²)"),
      "Segmentasi Lesi": (hasil_scan["vis_segmentasi"], "P09: SEGMENTASI NEKROSIS (MERAH) & KAPANG (BIRU)"),
      "Biner Otsu": (hasil_scan["vis_biner"], "P09: MASKER BINER OTSU + MORFOLOGI"),
      "Ruang HSV": (hasil_scan["vis_hsv"], "P04: TRANSFORMASI RUANG WARNA HSV"),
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
# ISI LAPORAN DIAGNOSTIK DI KOLOM KANAN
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

      <div class="telemetry-section">
        <div class="telemetry-head">
          <span class="telemetry-title">Telemetri Ekstraksi Matriks Piksel</span>
          <span class="telemetry-res">Resolusi Analisis: 256×256 px</span>
        </div>
        <div class="telemetry-grid">
          <div class="tele-card">
            <span class="tele-code">P04 • Ruang HSV</span>
            <span class="tele-val">H:— S:— V:—</span>
            <span class="tele-note">Menunggu citra</span>
          </div>
          <div class="tele-card">
            <span class="tele-code">P07 • Gradien Sobel</span>
            <span class="tele-val">0.000</span>
            <span class="tele-note">Tekstur epidermis</span>
          </div>
          <div class="tele-card">
            <span class="tele-code">P07 • Var. Laplacian</span>
            <span class="tele-val">0.00</span>
            <span class="tele-note">Ketajaman tepi</span>
          </div>
          <div class="tele-card">
            <span class="tele-code">P09 • Rasio Objek</span>
            <span class="tele-val">0.0%</span>
            <span class="tele-note">Segmentasi Otsu</span>
          </div>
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
      <strong>Deteksi Citra Blur (Var. Laplacian: {hasil_scan['laplacian_var']:.1f}):</strong> Fokus gambar rendah sehingga detail tekstur kulit &amp; tepi bercak berkurang. Aktifkan filter <strong>Sharpen</strong> atau ambil ulang foto dengan fokus lebih tajam.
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
            <span class="tele-code">P04 • Ruang HSV</span>
            <span class="tele-val">H:{hasil_scan['mean_h']:.0f}° S:{hasil_scan['mean_s']:.0f}% V:{hasil_scan['mean_v']:.0f}%</span>
            <span class="tele-note">{hue_note}</span>
          </div>
          <div class="tele-card">
            <span class="tele-code">P07 • Gradien Sobel</span>
            <span class="tele-val">{hasil_scan['sobel_mean']:.3f}</span>
            <span class="tele-note">{edge_note}</span>
          </div>
          <div class="tele-card">
            <span class="tele-code">P07 • Var. Laplacian</span>
            <span class="tele-val">{hasil_scan['laplacian_var']:.1f}</span>
            <span class="tele-note">Ketajaman detail tepi</span>
          </div>
          <div class="tele-card">
            <span class="tele-code">P09 • Rasio Objek</span>
            <span class="tele-val">{hasil_scan['persen_objek']:.1f}%</span>
            <span class="tele-note">{hasil_scan['n_objek']:,} px valid</span>
          </div>
        </div>

        <div class="hist-box">
          <div class="hist-head">
            <span>P03 • Distribusi Histogram Intensitas RGB Permukaan (0–255)</span>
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

      <div class="rec-box">
        <div class="rec-icon">
          <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2"><path d="M9 12l2 2 4-4"/><circle cx="12" cy="12" r="10"/></svg>
        </div>
        <div style="flex:1;">
          <h4 class="rec-title">Diagnosis &amp; Rekomendasi Penanganan</h4>
          <p class="rec-text">{html.escape(obj['diagnosis_singkat'])}</p>
          <div class="rec-top3">Top-3 Probabilitas: {kandidat_top}</div>
        </div>
      </div>
      """),
      unsafe_allow_html=True,
  )

  buf_csv = io.StringIO()
  penulis = csv.writer(buf_csv)
  penulis.writerow([
      "Jenis", "Grade", "Kondisi", "Skor segar", "Area rusak (%)",
      "Kematangan", "Keyakinan jenis", "Filter aktif", "Diagnosis",
  ])
  penulis.writerow([
      obj["jenis"], obj["grade"], obj["status_kondisi"], obj["skor_segar"],
      f"{obj['persen_rusak']:.2f}", obj["kematangan"],
      f"{obj['yakin_jenis']:.3f}", filter_mode, obj["diagnosis_singkat"],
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
# TAB ANALISIS MENDALAM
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
- **Rata-rata Gradien Sobel ($\\bar{{G}}_{{\\text{{Sobel}}}}$):** `{hasil_scan['sobel_mean']:.4f}` *(mengukur kekasaran/kerutan permukaan kulit)*
- **Varians Laplacian ($\\sigma^2_{{\\text{{Lap}}}}$):** `{hasil_scan['laplacian_var']:.2f}` *(mengukur ketajaman tepi detail citra)*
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

    st.caption(
        "Perbandingan filter peredam derau (P02/P05) dan peningkatan kontras"
        " CLAHE. Metrik dihitung pada kanal grayscale terhadap citra asli."
    )

    m1, m2, m3 = st.columns(3)
    m1.metric("MSE (asli vs CLAHE)", f"{metrik['mse']:.1f}")
    m2.metric("PSNR", f"{metrik['psnr']:.2f} dB")
    m3.metric("SSIM", f"{metrik['ssim']:.3f}")

    k1, k2, k3, k4 = st.columns(4)
    k1.image(dasar, caption="Asli 256×256", width="stretch")
    k2.image(citra_median, caption="Median 3×3", width="stretch")
    k3.image(citra_gauss, caption="Gaussian σ=1.1", width="stretch")
    k4.image(citra_clahe, caption="CLAHE (kanal L)", width="stretch")

    st.markdown("**Perbandingan metrik tiap filter:**")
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

    st.latex(
        r"\text{MSE} = \frac{1}{MN}\sum_{x=0}^{M-1}\sum_{y=0}^{N-1}\left[f(x,y)-g(x,y)\right]^2"
    )
    st.latex(
        r"\text{PSNR} = 10\log_{10}\left(\frac{255^2}{\text{MSE}}\right)\ \text{dB}"
    )
    st.latex(
        r"\text{SSIM} = \frac{(2\mu_f\mu_g + C_1)(2\sigma_{fg} + C_2)}{(\mu_f^2 + \mu_g^2 + C_1)(\sigma_f^2 + \sigma_g^2 + C_2)}"
    )


# ==============================================================================
# SEKSI ARSITEKTUR & CONTOH DATASET + FOOTER
# ==============================================================================
st.markdown(_html_bersih(_arsitektur_html()), unsafe_allow_html=True)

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

# ---------- Frontend-only smooth scroll + IntersectionObserver reveal ----------
st.iframe(
    r"""
<script>
(function(){
  const p = window.parent;
  const doc = p.document;
  if (!doc || !doc.body) return;
  const reduced = p.matchMedia && p.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const selectors = [
    '.editorial-hero',
    '.kpi', '.bento-box', '.tele-card', '.hist-box',
    '.rec-box', '.arch-card', '.contoh-card', '.step-card',
    '.scanner-shell', '.telemetry-section', '.kernel-panel',
    '.st-key-left_lab_card', '.st-key-right_report_card',
    '.st-key-viewport_layer', '[data-testid="stMetric"]',
    '.botaniq-footer'
  ].join(',');

  if (p.__cekSegarScrollObserver) { p.__cekSegarScrollObserver.disconnect(); }
  if (p.__cekSegarScrollMutation) { p.__cekSegarScrollMutation.disconnect(); }

  function show(el) {
    el.classList.add('is-visible');
  }

  function scan() {
    const els = Array.from(doc.querySelectorAll(selectors));
    if (reduced) {
      els.forEach(function(el){ el.classList.add('reveal','is-visible'); });
      return;
    }
    els.forEach(function(el){
      if (el.classList.contains('reveal')) return;
      el.classList.add('reveal');
      if (p.__cekSegarScrollObserver) p.__cekSegarScrollObserver.observe(el);
    });
  }

  doc.documentElement.style.scrollBehavior = reduced ? 'auto' : 'smooth';

  if (reduced || !('IntersectionObserver' in p)) {
    scan();
    return;
  }

  p.__cekSegarScrollObserver = new p.IntersectionObserver(function(entries){
    entries.forEach(function(entry){
      if (entry.isIntersecting) {
        show(entry.target);
        p.__cekSegarScrollObserver.unobserve(entry.target);
      }
    });
  }, { threshold: 0.12, rootMargin: '0px 0px -8% 0px' });

  scan();

  // Streamlit reruns append/replace nodes; rescan, jangan hide ulang.
  p.__cekSegarScrollMutation = new p.MutationObserver(function(){ scan(); });
  p.__cekSegarScrollMutation.observe(doc.body, { childList: true, subtree: true });
})();
</script>
""",
    height=1,
)