# -*- coding: utf-8 -*-
"""
Analytic ways — Dashboard Analytic Machine Learning (Streamlit)
Halaman : Home | Input Data dan Model | Result Analytic
Tema    : Lavender / Ungu (#794D8F - #FDF5FF)
Model   : Dimuat dari file eksternal (.pkl / .joblib) — tidak ada pelatihan di dalam dashboard
Jalankan: streamlit run app.py
"""

import base64
import io
import pathlib
import pickle
import time

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from streamlit.components.v1 import html as components_html

from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             davies_bouldin_score, f1_score,
                             mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score,
                             silhouette_score)

# ---------------------------------------------------------------------------
# Palet warna (poster "Сирень" — 7 warna lavender)
# ---------------------------------------------------------------------------
C_DARK = "#794D8F"
C_MID = "#9B6DB0"
C_SOFT = "#BA8FCC"
C_LIGHT = "#D8B3E6"
C_PALE = "#E9CEF2"
C_BG2 = "#F5E3FA"
C_BG = "#FDF5FF"
C_TEXT = "#3D2549"
CLUSTER_COLORS = [C_DARK, C_MID, C_SOFT, C_LIGHT, "#6B4A80", "#8E7BAF"]

_LOGO_FILE = pathlib.Path(__file__).with_name("assets") / "logo.png"
_LOGO_ICON = str(_LOGO_FILE) if _LOGO_FILE.exists() else "📊"

st.set_page_config(page_title="Analytic ways", page_icon=_LOGO_ICON, layout="wide",
                   initial_sidebar_state="expanded")


@st.cache_data
def logo_uri():
    """Logo sebagai data URI agar bisa dipakai di HTML kustom."""
    if not _LOGO_FILE.exists():
        return ""
    return "data:image/png;base64," + base64.b64encode(_LOGO_FILE.read_bytes()).decode()


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------
def get_state():
    ss = st.session_state
    ss.setdefault("df", None)
    ss.setdefault("data_name", None)
    ss.setdefault("results", None)
    ss.setdefault("model_name", None)
    ss.setdefault("model_class", None)
    return ss


# ---------------------------------------------------------------------------
# CSS kustom
# ---------------------------------------------------------------------------
def inject_css():
    st.markdown(r"""
    <style>
      html, body, [class*="css"], .stApp { font-family:'Segoe UI','Plus Jakarta Sans',-apple-system,sans-serif; color:#3D2549; }
      .stApp { background:#FDF5FF; overflow-x:hidden; }
      .block-container { padding-top:2.6rem; max-width:1200px; position:relative; z-index:1; }

      /* ===== Keyframes ===== */
      @keyframes fadeUp { from {opacity:0; transform:translateY(18px);} to {opacity:1; transform:translateY(0);} }
      @keyframes scaleIn { from {opacity:0; transform:scale(.9);} to {opacity:1; transform:scale(1);} }
      @keyframes slideRight { from {opacity:0; transform:translateX(-26px);} to {opacity:1; transform:translateX(0);} }
      @keyframes gradientShift { 0% {background-position:0% 50%;} 50% {background-position:100% 50%;} 100% {background-position:0% 50%;} }
      @keyframes floaty { 0%,100% {transform:translateY(0) scale(1);} 50% {transform:translateY(-26px) scale(1.06);} }
      @keyframes shimmer { 0% {background-position:-200% 0;} 100% {background-position:200% 0;} }
      @keyframes blinkDot { 0%,100% {opacity:.2;} 50% {opacity:1;} }

      /* ===== Dekorasi blob mengambang (semua halaman) ===== */
      .blob { position:fixed; border-radius:50%; filter:blur(70px); pointer-events:none; z-index:0; }
      .blob-a { width:430px; height:430px; background:#E9CEF2; opacity:.55; top:-130px; right:-110px; animation:floaty 9s ease-in-out infinite; }
      .blob-b { width:360px; height:360px; background:#F5E3FA; opacity:.6; bottom:-140px; left:-90px; animation:floaty 12s ease-in-out infinite reverse; }
      .blob-c { width:240px; height:240px; background:#D8B3E6; opacity:.35; top:42%; left:56%; animation:floaty 10s ease-in-out 1.2s infinite; }

      /* ===== Sidebar ===== */
      section[data-testid="stSidebar"] { background:#F5E3FA; border-right:2px solid #E9CEF2; }
      section[data-testid="stSidebar"] .brand { animation:slideRight .5s ease both; }
      section[data-testid="stSidebar"] .ds-card { animation:slideRight .55s .08s ease both; transition:transform .25s ease, box-shadow .25s ease; }
      section[data-testid="stSidebar"] .ds-card:hover { transform:translateX(5px); box-shadow:0 4px 14px rgba(121,77,143,.14); }
      section[data-testid="stSidebar"] .stRadio label { border-radius:10px; transition:background .2s ease, transform .2s ease; }
      section[data-testid="stSidebar"] .stRadio label:hover { background:#E9CEF2; transform:translateX(4px); }
      .brand { padding:6px 4px 14px 4px; }
      .brand-title { font-size:21px; font-weight:800; color:#794D8F; letter-spacing:.3px; }
      .brand-sub { font-size:10px; color:#9B6DB0; letter-spacing:2.5px; text-transform:uppercase; margin-top:2px; }
      .brand-sub::after { content:""; display:inline-block; width:6px; height:6px; margin-left:6px; border-radius:50%; background:#794D8F; animation:blinkDot 1.6s ease infinite; }
      .nav-label { font-size:10px; font-weight:700; color:#9B6DB0; letter-spacing:2px; margin:10px 0 2px 0; text-transform:uppercase; }
      .ds-card { background:#FFFFFF; border:1px solid #E9CEF2; border-radius:12px; padding:12px 14px; font-size:13px; color:#3D2549; }
      .ds-empty { color:#9B6DB0; font-style:italic; }

      /* ===== Judul & tag ===== */
      .h1 { font-size:34px; font-weight:800; color:#3D2549; margin-bottom:2px !important; animation:fadeUp .55s .06s ease both; }
      .accent { color:#794D8F; }
      .section-tag { display:inline-block; background:linear-gradient(90deg,#E9CEF2,#F5E3FA,#E9CEF2); background-size:200% 100%; color:#794D8F; font-weight:700; font-size:11px;
                     letter-spacing:1.5px; padding:4px 14px; border-radius:999px; margin-bottom:8px !important; text-transform:uppercase;
                     animation:fadeUp .5s ease both, shimmer 6s linear infinite; }

      /* ===== Banner (gradasi bergerak + glow saat hover) ===== */
      .banner { background:linear-gradient(95deg,#794D8F 0%,#9B6DB0 35%,#BA8FCC 70%,#9B6DB0 100%); background-size:220% 220%; color:#fff;
                border-radius:16px; padding:24px 28px; margin:14px 0 20px 0;
                animation:fadeUp .6s .1s ease both, gradientShift 9s ease infinite; transition:box-shadow .3s ease; }
      .banner:hover { box-shadow:0 14px 34px rgba(121,77,143,.30); }
      .banner h2 { margin:0; color:#fff; font-size:22px; font-weight:800; }
      .banner p { margin:6px 0 0 0; color:#F5E3FA; font-size:14px; }

      /* ===== Kartu metrik (muncul berurutan + hover lift) ===== */
      .metric-row { display:flex; gap:14px; margin:10px 0 18px 0; flex-wrap:wrap; }
      .metric-card { flex:1; min-width:170px; background:#FFFFFF; border:1px solid #E9CEF2; border-radius:14px;
                     padding:16px 18px; box-shadow:0 2px 10px rgba(121,77,143,.08);
                     animation:scaleIn .5s ease both; transition:transform .3s ease, box-shadow .3s ease, border-color .3s ease; }
      .metric-row .metric-card:nth-child(1) { animation-delay:.12s; }
      .metric-row .metric-card:nth-child(2) { animation-delay:.22s; }
      .metric-row .metric-card:nth-child(3) { animation-delay:.32s; }
      .metric-row .metric-card:nth-child(4) { animation-delay:.42s; }
      .metric-card:hover { transform:translateY(-6px) scale(1.02); box-shadow:0 14px 30px rgba(121,77,143,.20); border-color:#D8B3E6; }
      .metric-value { font-size:32px; font-weight:800; color:#794D8F; line-height:1.1; }
      .metric-label { font-size:11px; color:#6B5A78; margin-top:6px; text-transform:uppercase; letter-spacing:1px; font-weight:600; }
      .metric-note { font-size:12px; color:#9B6DB0; margin-top:3px; }

      /* ===== Kartu langkah (stagger + hover) ===== */
      .step-row { display:flex; gap:14px; margin:6px 0 22px 0; flex-wrap:wrap; }
      .step-card { flex:1; min-width:200px; background:#FFFFFF; border:1px solid #E9CEF2; border-radius:14px; padding:18px 20px;
                   animation:fadeUp .6s ease both; transition:transform .3s ease, box-shadow .3s ease, border-color .3s ease; }
      .step-row .step-card:nth-child(1) { animation-delay:.18s; }
      .step-row .step-card:nth-child(2) { animation-delay:.28s; }
      .step-row .step-card:nth-child(3) { animation-delay:.38s; }
      .step-card:hover { transform:translateY(-7px); box-shadow:0 14px 30px rgba(121,77,143,.16); border-color:#D8B3E6; }
      .step-card:hover .step-num { transform:scale(1.3); color:#794D8F; }
      .step-num { font-size:20px; font-weight:800; color:#BA8FCC; display:inline-block; transition:transform .3s ease, color .3s ease; }
      .step-title { font-size:16px; font-weight:700; color:#3D2549; margin:6px 0 4px 0; }
      .step-desc { font-size:13px; color:#6B5A78; line-height:1.5; }

      /* ===== Tabel (baris menyala saat hover) ===== */
      .md-table table { border-collapse:collapse; width:100%; }
      .md-table th { background:#794D8F; color:#fff; text-align:left; padding:8px 12px; font-size:13px; }
      .md-table td { border-bottom:1px solid #E9CEF2; padding:8px 12px; font-size:13px; transition:background .25s ease; }
      .md-table tr:nth-child(even) td { background:#FDF5FF; }
      .md-table tbody tr:hover td { background:#F0E0F7 !important; }

      /* ===== Tombol (lift + gradasi bergerak + tekan) ===== */
      .stButton > button, .stDownloadButton > button { border-radius:12px !important; border:1px solid #E9CEF2 !important;
                                                       font-weight:600 !important; transition:all .25s ease !important; }
      .stButton > button:hover, .stDownloadButton > button:hover { transform:translateY(-2px); box-shadow:0 8px 20px rgba(121,77,143,.20); border-color:#BA8FCC !important; }
      .stButton > button[kind="primary"] { background:linear-gradient(95deg,#794D8F,#9B6DB0,#794D8F); background-size:220% 220%;
                                           border:none !important; animation:gradientShift 7s ease infinite; }
      .stButton > button[kind="primary"]:hover { filter:brightness(1.08); }
      .stButton > button:active, .stDownloadButton > button:active { transform:scale(.97); }

      /* ===== Konten dinamis (grafik, tabel, expander, uploader) ===== */
      [data-testid="stPlotlyChart"], [data-testid="stDataFrame"], [data-testid="stExpander"],
      [data-testid="stFileUploader"], [data-testid="stInfo"], [data-testid="stWarning"] { animation:fadeUp .55s .12s ease both; }

      /* ===== Badge distribusi ===== */
      .badge { display:inline-block; background:#794D8F; color:#fff; font-size:11px; font-weight:700;
               padding:2px 10px; border-radius:999px; margin-left:6px; }
      .badge-soft { background:#E9CEF2; color:#794D8F; }

      /* ============================================================
         HOME v1.1 — layout sesuai referensi "Analytic ways"
         ============================================================ */

      /* ---- Sidebar bersih & terang ---- */
      section[data-testid="stSidebar"] { background:#FFFFFF; border-right:1px solid #EFE2F5; }
      section[data-testid="stSidebar"] .block-container { padding-top:1.6rem; }
      .brand { padding:2px 6px 16px 6px; border-bottom:1px solid #EFE2F5; margin-bottom:16px; }
      .brand-eyebrow { font-size:9px; letter-spacing:2.4px; color:#9B6DB0; font-weight:800; text-transform:uppercase; }
      .brand-title { font-size:22px; font-weight:800; color:#2E1B3A; line-height:1.15; margin-top:6px; letter-spacing:-.3px; }
      .brand-sub { font-size:11px; color:#7B6A86; line-height:1.5; margin-top:4px; }
      .brand-sub::after { content:none; }
      section[data-testid="stSidebar"] .nav-label { margin:6px 0 8px 4px; font-size:9px; letter-spacing:2px; color:#9B6DB0; }

      /* Navigasi radio: pil ungu saat aktif */
      section[data-testid="stSidebar"] div[data-testid="stRadio"] > div { gap:4px; }
      section[data-testid="stSidebar"] div[data-testid="stRadio"] label {
        width:100%; padding:9px 12px; border-radius:10px;
        transition:background .18s ease; cursor:pointer;
      }
      section[data-testid="stSidebar"] div[data-testid="stRadio"] label:hover { background:#F6EBFA; }
      section[data-testid="stSidebar"] div[data-testid="stRadio"] label:has(input:checked) { background:#794D8F; }
      section[data-testid="stSidebar"] div[data-testid="stRadio"] label:has(input:checked) p { color:#FFFFFF !important; }
      section[data-testid="stSidebar"] div[data-testid="stRadio"] label:has(input:checked) > div > div:first-of-type {
        box-shadow:0 0 0 2px rgba(255,255,255,.9);
      }

      /* Kartu status di dasar sidebar */
      section[data-testid="stSidebar"] div[data-testid="stSidebarUserContent"] > div {
        min-height: calc(100vh - 7rem); display:flex; flex-direction:column;
      }
      section[data-testid="stSidebar"] div[data-testid="stSidebarUserContent"] > div > div:last-child {
        flex:1 1 auto; display:flex; flex-direction:column;
      }
      section[data-testid="stSidebar"] div[data-testid="stSidebarUserContent"] > div > div:last-child > div:last-child {
        margin-top:auto;
      }
      .side-status { background:#FFFFFF; border:1px solid #EFE2F5; border-radius:14px;
                     padding:14px 16px; box-shadow:0 6px 18px rgba(121,77,143,.06); }
      .side-status-eyebrow { font-size:9px; letter-spacing:1.8px; font-weight:800; color:#9B6DB0; text-transform:uppercase; }
      .side-status-name { font-size:13px; font-weight:700; color:#2E1B3A; margin-top:6px; word-break:break-word; }
      .side-status-meta { font-size:11px; color:#7B6A86; margin-top:2px; }
      .side-status-div { height:1px; background:#F3E7F8; margin:11px 0; }
      .side-status-empty { font-size:11.5px; color:#9B6DB0; font-style:italic; }
      .side-version { font-size:10px; color:#A98FBA; margin-top:12px; padding-left:2px; }

      /* ---- Top bar halaman ---- */
      .topbar { display:flex; align-items:center; justify-content:space-between; margin-bottom:16px; }
      .crumb { font-size:10.5px; letter-spacing:1.8px; font-weight:800; color:#8A7595; text-transform:uppercase; }
      .crumb b { color:#2E1B3A; }

      /* ---- Judul halaman ---- */
      .home-title, h1.home-title { font-size:32px !important; font-weight:800; color:#2E1B3A; letter-spacing:-.6px;
                    margin:0 0 4px 0 !important; animation:fadeUp .5s ease both; }
      .home-sub { font-size:13.5px; color:#6B5A78; margin-bottom:20px; animation:fadeUp .5s .06s ease both; }

      /* ---- Hero ---- */
      .hero { position:relative; overflow:hidden; border-radius:16px; padding:24px 32px 26px;
              color:#fff; background:linear-gradient(115deg,#74458A 0%,#8B55A2 48%,#A469B9 100%);
              box-shadow:0 12px 30px rgba(121,77,143,.16); margin-bottom:20px;
              animation:fadeUp .55s .1s ease both; transition:box-shadow .3s ease; }
      .hero:hover { box-shadow:0 18px 40px rgba(121,77,143,.24); }
      .hero::after { content:""; position:absolute; right:-70px; top:-90px; width:300px; height:300px;
                     border-radius:50%; background:rgba(255,255,255,.07); }
      .hero-eyebrow { font-size:9.5px; letter-spacing:2.4px; font-weight:800; color:#F0DDF8; text-transform:uppercase; }
      .hero-title { font-size:40px; font-weight:800; letter-spacing:-.8px; margin:14px 0 8px; line-height:1.05; }
      .hero-sub { font-size:16px; font-weight:500; color:#FBF3FE; }
      .hero-note { font-size:12.5px; color:#E9D5F2; margin-top:10px; }

      /* ---- Kartu alur ---- */
      .flow-card { background:#FFFFFF; border:1px solid #EADAF2; border-radius:14px; padding:18px 22px;
                   margin-bottom:26px; animation:fadeUp .55s .14s ease both; }
      .flow-title { font-size:15px; font-weight:700; color:#2E1B3A; }
      .flow-desc { font-size:12.5px; color:#5F4E6C; line-height:1.6; margin-top:5px; }

      /* ---- Judul seksi ---- */
      .sec-title { font-size:20px; font-weight:800; color:#2E1B3A; letter-spacing:-.3px; margin:0; }
      .sec-sub { font-size:12.5px; color:#6B5A78; margin:5px 0 14px; }

      /* ---- Kartu langkah (container Streamlit ber-key step_*) ---- */
      div[class*="st-key-step_"] {
        background:#FFFFFF; border:1px solid #EADAF2; border-radius:14px;
        padding:18px 20px 10px; position:relative; overflow:hidden;
        min-height:206px; display:flex; flex-direction:column;
        transition:box-shadow .25s ease, transform .25s ease, border-color .25s ease;
        animation:fadeUp .55s ease both;
      }
      div[class*="st-key-step_"]:hover { transform:translateY(-4px); border-color:#DCC3EA;
                                         box-shadow:0 14px 30px rgba(121,77,143,.13); }
      div[class*="st-key-step_"]::before { content:""; position:absolute; top:0; left:0; right:0;
                                          height:3px; background:#8B55A2; }
      div[class*="st-key-step_"] > div:last-child { margin-top:auto; }
      div[class*="st-key-step_"] [data-testid="stButton"] button {
        background:transparent !important; border:none !important; box-shadow:none !important;
        padding:6px 0 4px !important; margin:0 !important; min-height:0 !important;
        color:#794D8F !important; font-size:11.5px !important; font-weight:700 !important;
        justify-content:flex-start; text-align:left; width:100%;
      }
      div[class*="st-key-step_"] [data-testid="stButton"] button:hover {
        transform:none !important; color:#5E3574 !important; text-decoration:underline;
      }
      div[class*="st-key-step_"] [data-testid="stButton"] button > div {
        width:100%; display:flex; justify-content:flex-start; text-align:left;
      }
      div[class*="st-key-step_"] [data-testid="stButton"] button p { text-align:left !important; }
      div[class*="st-key-step_"] [data-testid="stButton"] button:disabled {
        color:#8E7BA0 !important; opacity:1 !important; cursor:default;
      }
      .step-eyebrow { display:inline-block; background:#F3E7F8; color:#794D8F; font-size:10px;
                      font-weight:800; letter-spacing:1px; padding:4px 9px; border-radius:6px; }
      .step-head { font-size:15px; font-weight:700; color:#2E1B3A; margin:13px 0 6px; }
      .step-body { font-size:12.5px; color:#5F4E6C; line-height:1.55; }

      /* ---- Kartu fitur model ---- */
      .feature-card { background:#FFFFFF; border:1px solid #EADAF2; border-radius:14px;
                      overflow:hidden; height:100%; animation:fadeUp .55s .18s ease both; }
      .feature-head { background:#F1E4F7; padding:15px 20px 13px; border-bottom:1px solid #EADAF2; }
      .feature-tag { font-size:9px; letter-spacing:1.8px; font-weight:800; color:#6B3F84; text-transform:uppercase; }
      .feature-title { font-size:17.5px; font-weight:800; color:#2E1B3A; margin-top:6px; }
      .feature-sub { font-size:11.5px; color:#5F4E6C; margin-top:3px; }
      .feature-table { width:100%; border-collapse:collapse; }
      .feature-table td { padding:13px 20px; font-size:12px; border-bottom:1px solid #F2E7F7;
                          vertical-align:top; line-height:1.5; }
      .feature-table tr:last-child td { border-bottom:none; }
      .feature-table td:first-child { font-weight:700; color:#2E1B3A; width:34%; }
      .feature-table td:last-child { color:#5F4E6C; }

      /* ---- Tim pengembang ---- */
      .sec-head-row { display:flex; justify-content:space-between; align-items:baseline; margin:28px 0 12px; }
      .team-label { font-size:9px; letter-spacing:1.8px; color:#9B6DB0; font-weight:800; text-transform:uppercase; }
      .team-wrap { border:1px solid #EADAF2; border-radius:14px; overflow:hidden; background:#FFFFFF;
                   animation:fadeUp .55s .22s ease both; }
      .team-table { width:100%; border-collapse:collapse; }
      .team-table th { background:#E4C9F0; color:#2E1B3A; font-size:11.5px; text-align:left;
                       padding:11px 20px; font-weight:700; }
      .team-table td { padding:11px 20px; font-size:12.5px; color:#2E1B3A; border-bottom:1px solid #F2E7F7; }
      .team-table tr:last-child td { border-bottom:none; }
      .team-table .team-nim { text-align:right; }
      .team-note { font-size:11px; color:#8A7595; margin-top:10px; }

      /* ---- Footer halaman ---- */
      .home-footer { display:flex; justify-content:space-between; align-items:center; margin-top:34px;
                     padding-top:16px; border-top:1px solid #EFE2F5; font-size:11px; color:#7B6A86; }
      .home-footer b { color:#2E1B3A; font-weight:700; }

      /* Sembunyikan chrome Streamlit agar tampilan bersih */
      [data-testid="stToolbar"], [data-testid="stDecoration"],
      [data-testid="stStatusWidget"], #MainMenu { display:none !important; }

      /* Keterangan batas unggah CSV (ganti teks bawaan Streamlit) */
      div[class*="st-key-uploader"] [data-testid="stFileUploaderDropzoneInstructions"] span {
        font-size:0 !important;
      }
      div[class*="st-key-uploader"] [data-testid="stFileUploaderDropzoneInstructions"] span::after {
        content:"Upload CSV max 5 MB, 5,000 rows, 30 columns";
        font-size:12px !important; color:#6B5A78;
      }

      /* ============================================================
         LOGO + MOTION + SMOOTH SCROLL
         ============================================================ */
      html, body, .stApp, [data-testid="stAppViewContainer"],
      [data-testid="stMain"], section.main { scroll-behavior:smooth; }

      @keyframes logoFloat { 0%,100% { transform:translateY(0) rotate(0deg); }
                             50% { transform:translateY(-7px) rotate(-2deg); } }
      @keyframes heroFloat { 0%,100% { transform:translateY(-50%) rotate(-1.5deg); }
                             50% { transform:translateY(calc(-50% - 12px)) rotate(1.5deg); } }
      @keyframes heroGradient { 0% { background-position:0% 50%; }
                                50% { background-position:100% 50%; }
                                100% { background-position:0% 50%; } }
      @keyframes softPulse { 0%,100% { opacity:.55; transform:scale(1); }
                             50% { opacity:.85; transform:scale(1.06); } }

      .brand { display:flex; align-items:center; gap:12px; }
      .brand-logo { width:50px; height:50px; flex:0 0 auto; object-fit:contain;
                    filter:drop-shadow(0 6px 10px rgba(121,77,143,.25));
                    animation:logoFloat 7s ease-in-out infinite; }

      .home-head { display:flex; align-items:center; gap:18px; margin-bottom:20px;
                   animation:fadeUp .5s ease both; }
      .home-logo { width:76px; height:76px; flex:0 0 auto; object-fit:contain;
                   filter:drop-shadow(0 10px 18px rgba(121,77,143,.30));
                   animation:logoFloat 7.5s ease-in-out .3s infinite; }
      .home-head .home-title { margin:0 0 4px 0 !important; }
      .home-head .home-sub { margin:0; animation:none; }

      .hero { background-size:180% 180%; animation:fadeUp .55s .1s ease both,
              heroGradient 12s ease infinite; }
      .hero-copy { position:relative; z-index:2; max-width:calc(100% - 230px); }
      .hero-logo { position:absolute; right:34px; top:50%; width:172px; height:172px;
                   object-fit:contain; z-index:1;
                   filter:drop-shadow(0 18px 30px rgba(30,0,50,.35));
                   animation:heroFloat 8s ease-in-out infinite; }
      .hero-logo-glow { position:absolute; right:52px; top:50%; width:200px; height:200px;
                        margin-top:-100px; border-radius:50%; z-index:0;
                        background:radial-gradient(circle, rgba(255,255,255,.30), transparent 68%);
                        animation:softPulse 6s ease-in-out infinite; }
      @media (max-width: 1100px) {
        .hero-copy { max-width:calc(100% - 180px); }
        .hero-logo { width:136px; height:136px; right:22px; }
        .hero-logo-glow { width:160px; height:160px; margin-top:-80px; right:32px; }
      }
      @media (max-width: 820px) {
        .hero-copy { max-width:100%; }
        .hero-logo, .hero-logo-glow { display:none; }
      }

      /* Reveal on scroll */
      .motion-item { opacity:0; transform:translateY(26px) scale(.99);
                     transition:opacity .7s cubic-bezier(.22,.61,.36,1),
                                transform .7s cubic-bezier(.22,.61,.36,1); }
      .motion-item.motion-in { opacity:1; transform:none; }

      /* Transisi halus untuk elemen interaktif di semua halaman */
      .stButton > button, .stDownloadButton > button, [data-testid="stFileUploader"] section {
        transition:transform .22s ease, box-shadow .22s ease, border-color .22s ease, background .22s ease;
      }
      [data-testid="stDataFrame"], [data-testid="stPlotlyChart"] {
        transition:transform .3s ease, box-shadow .3s ease;
      }
      [data-testid="stDataFrame"]:hover, [data-testid="stPlotlyChart"]:hover {
        transform:translateY(-3px); box-shadow:0 12px 28px rgba(121,77,143,.12);
      }

      /* Scrollbar lembut */
      ::-webkit-scrollbar { width:10px; height:10px; }
      ::-webkit-scrollbar-track { background:transparent; }
      ::-webkit-scrollbar-thumb { background:#D8B3E6; border-radius:8px; border:2px solid #FBF5FE; }
      ::-webkit-scrollbar-thumb:hover { background:#BA8FCC; }

      @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after { animation-duration:.001ms !important; animation-iteration-count:1 !important;
                                 transition-duration:.001ms !important; scroll-behavior:auto !important; }
        .motion-item { opacity:1 !important; transform:none !important; }
      }
    </style>
    """, unsafe_allow_html=True)


def _count_up_js():
    """Animasi angka naik (count-up) untuk semua kartu metrik di halaman."""
    components_html(r"""
    <script>
    (function () {
      const doc = window.parent.document;
      doc.querySelectorAll('.metric-value').forEach((el, i) => {
        if (el.dataset.anim === "1") return;
        el.dataset.anim = "1";
        const raw = el.textContent.trim();
        const m = raw.match(/^(-?[\d.,]+)\s*(%?)$/);
        if (!m) { el.style.animation = "fadeUp .6s " + (i * 0.1) + "s ease both"; return; }
        const target = parseFloat(m[1].replace(/,/g, ""));
        if (isNaN(target)) { el.dataset.anim = "0"; return; }
        const suffix = m[2];
        const decimals = (m[1].split(".")[1] || "").length;
        const useSep = m[1].includes(",");
        const dur = 950, t0 = performance.now() + i * 120;
        function frame(t) {
          const p = Math.min(1, Math.max(0, (t - t0) / dur));
          const e = 1 - Math.pow(1 - p, 3);
          let v = (target * e).toFixed(decimals);
          if (useSep) v = Number(v).toLocaleString("en-US");
          el.textContent = v + suffix;
          if (p < 1) requestAnimationFrame(frame);
        }
        requestAnimationFrame(frame);
      });
    })();
    </script>
    """, height=0)


def _motion_js():
    """Reveal-on-scroll + smooth scroll untuk seluruh halaman."""
    components_html(r"""
    <script>
    (function () {
      const doc = window.parent.document;
      const reduce = window.parent.matchMedia &&
        window.parent.matchMedia('(prefers-reduced-motion: reduce)').matches;
      if (reduce) return;

      const SEL = '.topbar,.home-head,.hero,.flow-card,.sec-title,.sec-sub,' +
                  '.feature-card,.team-wrap,.home-footer,' +
                  'div[class*="st-key-step_"],.metric-row,.section-tag,.h1,' +
                  '[data-testid="stExpander"],[data-testid="stFileUploader"],' +
                  '[data-testid="stPlotlyChart"],[data-testid="stDataFrame"],' +
                  '[data-testid="stSubheader"],[data-testid="stInfo"],' +
                  '[data-testid="stWarning"],[data-testid="stSuccess"],' +
                  '[data-testid="stDownloadButton"]';

      function smooth() {
        [doc.documentElement, doc.body].forEach(function (el) {
          if (el) el.style.scrollBehavior = 'smooth';
        });
        ['[data-testid="stAppViewContainer"]', '[data-testid="stMain"]', 'section.main']
          .forEach(function (s) {
            const el = doc.querySelector(s);
            if (el) el.style.scrollBehavior = 'smooth';
          });
      }

      let io = null;
      const seen = new WeakSet();

      function scan() {
        if (!io) {
          const IO = window.parent.IntersectionObserver;
          if (!IO) return;
          io = new IO(function (entries) {
            entries.forEach(function (en) {
              if (!en.isIntersecting) return;
              en.target.classList.add('motion-in');
              io.unobserve(en.target);
            });
          }, { threshold: 0.08, rootMargin: '0px 0px -36px 0px' });
        }
        const els = doc.querySelectorAll(SEL);
        for (let i = 0; i < els.length; i++) {
          const el = els[i];
          if (seen.has(el) || el.classList.contains('motion-in') || el.offsetHeight <= 4) continue;
          seen.add(el);
          if (!el.classList.contains('motion-item')) {
            el.classList.add('motion-item');
            el.style.transitionDelay = (Math.min(i, 6) * 55) + 'ms';
          }
          io.observe(el);
        }
      }

      let timer = null;
      let booted = false;
      function boot() {
        if (booted) return;
        booted = true;
        smooth();
        scan();
        const MO = window.parent.MutationObserver;
        if (MO) {
          new MO(function () {
            clearTimeout(timer);
            timer = setTimeout(function () { smooth(); scan(); }, 100);
          }).observe(doc.body, { childList: true, subtree: true });
        }
        // jaring pengaman untuk elemen yang sudah terlihat
        setTimeout(function () {
          const vh = window.parent.innerHeight || 800;
          doc.querySelectorAll('.motion-item').forEach(function (el) {
            if (!el.classList.contains('motion-in') &&
                el.getBoundingClientRect().top < vh * 1.2) {
              el.classList.add('motion-in');
            }
          });
        }, 1800);
      }

      window.parent.setTimeout(boot, 120);
      if (doc.readyState !== 'complete') {
        window.parent.addEventListener('load', function () {
          window.parent.setTimeout(boot, 120);
        }, { once: true });
      }
    })();
    </script>
    """, height=0)


def metric_row(items):
    """items: list of (label, value, note)"""
    cards = "".join(
        f'<div class="metric-card"><div class="metric-value">{v}</div>'
        f'<div class="metric-label">{l}</div>'
        f'<div class="metric-note">{n}</div></div>'
        for l, v, n in items)
    st.markdown(f'<div class="metric-row">{cards}</div>', unsafe_allow_html=True)
    _count_up_js()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
def render_sidebar():
    ss = get_state()
    logo = logo_uri()
    with st.sidebar:
        st.markdown(
            f'<div class="brand"><img class="brand-logo" src="{logo}" alt="Analytic ways">'
            '<div class="brand-text"><div class="brand-eyebrow">Analytic / Ways</div>'
            '<div class="brand-title">Analytic ways</div>'
            '<div class="brand-sub">Machine Learning<br>Model Deployment</div></div></div>',
            unsafe_allow_html=True)
        st.markdown('<div class="nav-label">Workspace</div>', unsafe_allow_html=True)
        st.radio("Navigasi", ["Home", "Input Data dan Model", "Result Analytic"],
                 key="nav", label_visibility="collapsed")

        # --- Status pemakaian dashboard: hanya tampil saat dataset/model aktif,
        #     dan ditempel di paling bawah menu bar.
        parts = []
        if ss["df"] is not None:
            parts.append(
                '<div class="side-status-eyebrow">Dataset Aktif</div>'
                f'<div class="side-status-name">{ss["data_name"]}</div>'
                f'<div class="side-status-meta">{len(ss["df"]):,} baris &middot; '
                f'{ss["df"].shape[1]} variabel</div>')
        if ss.get("model_name"):
            parts.append(
                '<div class="side-status-eyebrow">Model Aktif</div>'
                f'<div class="side-status-name">{ss["model_name"]}</div>'
                f'<div class="side-status-meta">{ss["model_class"]}</div>')

        if parts:
            status = '<div class="side-status-div"></div>'.join(parts)
            bottom = (f'<div class="side-status">{status}</div>'
                      '<div class="side-version">Analytic ways / v1.0</div>')
        else:
            bottom = '<div class="side-version">Analytic ways / v1.0</div>'
        st.markdown(bottom, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Halaman: Home
# ---------------------------------------------------------------------------
def page_home():
    ss = get_state()

    st.markdown(
        '<div class="topbar"><div class="crumb">Workspace / <b>Home</b></div></div>',
        unsafe_allow_html=True)

    logo = logo_uri()
    st.markdown(
        f'<div class="home-head"><img class="home-logo" src="{logo}" alt="Analytic ways">'
        '<div class="home-head-text">'
        '<h1 class="home-title">Selamat datang di '
        '<span class="accent">Analytic ways</span></h1>'
        '<div class="home-sub">Dari data mentah menjadi insight, tanpa menulis kode.</div>'
        '</div></div>',
        unsafe_allow_html=True)

    st.markdown(
        '<div class="hero">'
        f'<img class="hero-logo" src="{logo}" alt="Logo Analytic ways">'
        '<div class="hero-logo-glow"></div>'
        '<div class="hero-copy">'
        '<div class="hero-eyebrow">Interactive Machine Learning</div>'
        '<div class="hero-title">Analytic ways</div>'
        '<div class="hero-sub">Eksplorasi data. Latih model. Temukan insight.</div>'
        '<div class="hero-note">Analisis Supervised dan Unsupervised Learning '
        'dalam satu workspace, tanpa kode.</div>'
        '</div>'
        '</div>',
        unsafe_allow_html=True)

    st.markdown(
        '<div class="flow-card">'
        '<div class="flow-title">Satu alur, dari CSV hingga hasil analisis</div>'
        '<div class="flow-desc">Unggah dataset CSV, periksa kualitas data, lalu pilih algoritma '
        'yang sesuai. Atur parameter, jalankan model, dan evaluasi hasil secara interaktif. '
        'Unduh prediksi atau label cluster untuk analisis lanjutan.</div>'
        '</div>',
        unsafe_allow_html=True)

    st.markdown('<div class="sec-title">Mulai dalam 3 langkah</div>',
                unsafe_allow_html=True)
    st.markdown('<div style="height:14px;"></div>', unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        with st.container(key="step_home"):
            st.markdown(
                '<div class="step-eyebrow">01</div>'
                '<div class="step-head">1. Home</div>'
                '<div class="step-body">Kenali platform dan alur analisis sebelum '
                'memulai eksperimen.</div>',
                unsafe_allow_html=True)
            st.button("Anda berada di sini", key="go_home", disabled=True,
                      use_container_width=True)
    with c2:
        with st.container(key="step_input"):
            st.markdown(
                '<div class="step-eyebrow">02</div>'
                '<div class="step-head">2. Input Data dan Model</div>'
                '<div class="step-body">Unggah data, pilih fitur dan algoritma, '
                'lalu jalankan model Anda.</div>',
                unsafe_allow_html=True)
            if st.button("Siapkan eksperimen →", key="go_input",
                         use_container_width=True):
                ss["redirect"] = "Input Data dan Model"
                st.rerun()
    with c3:
        with st.container(key="step_result"):
            st.markdown(
                '<div class="step-eyebrow">03</div>'
                '<div class="step-head">3. Result Analytic</div>'
                '<div class="step-body">Evaluasi performa, eksplorasi visualisasi, '
                'dan ekspor hasil analisis.</div>',
                unsafe_allow_html=True)
            if st.button("Lihat insight →", key="go_result",
                         use_container_width=True):
                ss["redirect"] = "Result Analytic"
                st.rerun()

    st.markdown('<div class="sec-title" style="margin-top:30px;">Fitur model</div>',
                unsafe_allow_html=True)
    st.markdown('<div class="sec-sub">Jika dataset punya kolom target, pilih Supervised '
                'Learning. Jika ingin menemukan kelompok tanpa target, pilih '
                'Unsupervised Learning.</div>', unsafe_allow_html=True)

    f1, f2 = st.columns(2, gap="medium")
    with f1:
        st.markdown(
            '<div class="feature-card">'
            '<div class="feature-head">'
            '<div class="feature-tag">Klasifikasi &amp; Regresi</div>'
            '<div class="feature-title">Supervised Learning</div>'
            '<div class="feature-sub">Prediksi kategori atau nilai numerik dari kolom target.</div>'
            '</div>'
            '<table class="feature-table">'
            '<tr><td>Random Forest</td><td>Gabungan pohon keputusan untuk klasifikasi '
            'dan regresi.</td></tr>'
            '<tr><td>Ridge</td><td>Regresi linear dengan penalti untuk menahan '
            'koefisien besar.</td></tr>'
            '<tr><td>Logistic Regression</td><td>Memperkirakan probabilitas kelas, '
            'misalnya spesies bunga.</td></tr>'
            '<tr><td>SVM</td><td>Memisahkan kelas dengan batas bermargin lebar.</td></tr>'
            '</table></div>',
            unsafe_allow_html=True)
    with f2:
        st.markdown(
            '<div class="feature-card">'
            '<div class="feature-head">'
            '<div class="feature-tag">Clustering</div>'
            '<div class="feature-title">Unsupervised Learning</div>'
            '<div class="feature-sub">Temukan kelompok data yang mirip tanpa kolom target.</div>'
            '</div>'
            '<table class="feature-table">'
            '<tr><td>K-Means</td><td>Membagi data ke sejumlah kelompok yang '
            'ditentukan di awal.</td></tr>'
            '<tr><td>GMM</td><td>Memperkirakan peluang tiap data menjadi anggota '
            'setiap cluster.</td></tr>'
            '<tr><td>Agglomerative</td><td>Menggabungkan kelompok terdekat '
            'secara bertahap.</td></tr>'
            '<tr><td>DBSCAN</td><td>Membentuk cluster dari area padat dan menandai '
            'noise.</td></tr>'
            '</table></div>',
            unsafe_allow_html=True)

    st.markdown(
        '<div class="sec-head-row"><div class="sec-title">Tim pengembang</div>'
        '<div class="team-label">Identitas Tim</div></div>',
        unsafe_allow_html=True)
    st.markdown(
        '<div class="team-wrap"><table class="team-table">'
        '<tr><th style="width:70%;">Nama Lengkap</th>'
        '<th class="team-nim" style="width:30%;">NIM</th></tr>'
        '<tr><td>Farrel Pandyatama Ismail</td><td class="team-nim">24031030037</td></tr>'
        '<tr><td>Alfina Rahmayanti</td><td class="team-nim">24031030017</td></tr>'
        '<tr><td>Syamaidzar Alisandaru Ar Rozin</td><td class="team-nim">24031030051</td></tr>'
        '<tr><td>Amalia Tetra Sahara</td><td class="team-nim">24031030034</td></tr>'
        '<tr><td>Ridho Adhirangga Satryatama</td><td class="team-nim">24031030011</td></tr>'
        '</table></div>',
        unsafe_allow_html=True)

    st.markdown(
        '<div class="home-footer"><div><b>Analytic ways</b></div>'
        '<div>Interactive Machine Learning Model Deployment</div></div>',
        unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Analisis dengan model eksternal (file .pkl / .joblib)
# ---------------------------------------------------------------------------
def _extract_importance(model):
    """Ambil kepentingan fitur / koefisien, termasuk dari dalam Pipeline."""
    chain = [model]
    if hasattr(model, "steps"):
        chain += [est for _, est in reversed(model.steps)]
    for est in chain:
        if hasattr(est, "feature_importances_"):
            return np.asarray(est.feature_importances_), None
    for est in chain:
        if hasattr(est, "coef_"):
            c = np.asarray(est.coef_)
            if c.ndim == 2:
                c = np.abs(c).mean(axis=0)
            return None, np.abs(c)
    return None, None


def analyze_with_model(df, task, feats, target, model, model_name):
    """Jalankan model eksternal pada seluruh dataset dan susun hasil analitik."""
    X = df[feats].astype(float)
    pred = np.asarray(model.predict(X))

    res = {
        "task": task, "model_name": model_name,
        "model_class": type(model).__name__,
        "features": list(feats), "target": target, "n_obs": len(df),
        "out_df": df.copy(),
    }
    imp, coef = _extract_importance(model)
    res["importances"], res["coefs"] = imp, coef

    if task == "Klastering":
        out = res["out_df"]
        if np.issubdtype(pred.dtype, np.number):
            out["Cluster_Label"] = ["Noise" if l == -1 else f"Klaster {int(l)}"
                                    for l in pred]
        else:
            out["Cluster_Label"] = [str(l) for l in pred]

        dist = (out.groupby("Cluster_Label").size()
                .reset_index(name="Jumlah").sort_values("Cluster_Label"))
        dist["Persentase (%)"] = (dist["Jumlah"] / dist["Jumlah"].sum() * 100).round(1)

        metrics = {}
        if dist["Cluster_Label"].nunique() >= 2:
            try:
                metrics["Silhouette Score"] = float(silhouette_score(X, pred))
                metrics["Davies-Bouldin"] = float(davies_bouldin_score(X, pred))
            except Exception:
                pass

        pca = PCA(n_components=2, random_state=42)
        pcs = pca.fit_transform(X)

        res.update({
            "kind": "clustering", "metrics": metrics, "pca": pcs,
            "var_ratio": pca.explained_variance_ratio_,
            "distribution": dist,
            "n_clusters": int(dist["Cluster_Label"].nunique()),
        })
        return res

    # --- supervised (klasifikasi / regresi)
    out = res["out_df"]
    out["Prediksi"] = pred

    if target is None:
        res["metrics"] = None
        res["kind"] = "supervised"
        return res

    if task == "Klasifikasi":
        y = df[target].astype(str)
        yp = pd.Series(pred).astype(str)
        res["metrics"] = {
            "Akurasi": accuracy_score(y, yp),
            "Presisi (Macro)": precision_score(y, yp, average="macro", zero_division=0),
            "Recall (Macro)": recall_score(y, yp, average="macro", zero_division=0),
            "F1-Score (Macro)": f1_score(y, yp, average="macro", zero_division=0),
        }
        labels = sorted(set(y.unique()) | set(yp.unique()))
        res["cm"] = confusion_matrix(y, yp, labels=labels)
        res["cm_labels"] = labels
        out["Benar"] = np.where(y.values == yp.values, "Ya", "Tidak")
    else:  # Regresi
        y = df[target].astype(float)
        res["metrics"] = {
            "R²": r2_score(y, pred),
            "MAE": mean_absolute_error(y, pred),
            "RMSE": float(np.sqrt(mean_squared_error(y, pred))),
            "Rata-rata Aktual": float(np.mean(y)),
        }
    res["kind"] = "supervised"
    return res


def _load_model(task, df, feats, target, up_file):
    """Muat model dari file unggahan, validasi, lalu jalankan analisis."""
    ss = get_state()
    prog = st.progress(0, text="Menyiapkan pemuatan model...")
    try:
        prog.progress(25, text="Membaca & memuat objek model (joblib / pickle)...")
        data = up_file.read()
        try:
            model = joblib.load(io.BytesIO(data))
        except Exception:
            model = pickle.load(io.BytesIO(data))
        if not hasattr(model, "predict"):
            raise ValueError("Objek dalam file tidak memiliki metode predict() - "
                             "simpan objek estimator/pipeline, bukan dictionary.")
        prog.progress(65, text=f"Objek {type(model).__name__} dimuat - validasi prediksi awal...")
        model.predict(df[feats].astype(float).head(5))
        prog.progress(90, text="Menjalankan analisis pada seluruh dataset...")
        ss["results"] = analyze_with_model(df, task, feats, target, model, up_file.name)
        ss["model_name"] = up_file.name
        ss["model_class"] = type(model).__name__
        prog.progress(100, text="Selesai! Mengalihkan ke halaman Result Analytic...")
    except Exception as e:
        prog.empty()
        st.error(f"Model gagal dimuat atau divalidasi: {e}")
        return
    time.sleep(0.6)
    prog.empty()
    ss["redirect"] = "Result Analytic"
    st.rerun()


# ---------------------------------------------------------------------------
# Halaman: Input Data dan Model
# ---------------------------------------------------------------------------
def page_input():
    ss = get_state()
    st.markdown('<p class="section-tag">01 &middot; Dataset</p>', unsafe_allow_html=True)
    st.markdown('<h1 class="h1">Input Data dan Model</h1>', unsafe_allow_html=True)
    st.caption("Unggah dataset CSV, tinjau statistiknya, lalu unggah file model eksternal untuk dianalisis.")

    up = st.file_uploader("Seret & letakkan file CSV di sini, atau klik untuk memilih",
                          type=["csv"], key="uploader")

    MAX_CSV_BYTES = 5 * 1024 * 1024   # 5 MB
    MAX_ROWS = 5000
    MAX_COLS = 30
    if up is not None:
        if up.size > MAX_CSV_BYTES:
            st.error("Ukuran file CSV melebihi 5 MB. Perkecil dataset lalu unggah ulang.")
        else:
            try:
                df_up = pd.read_csv(up)
                if len(df_up) > MAX_ROWS or df_up.shape[1] > MAX_COLS:
                    st.error(f"Dataset melebihi batas: {len(df_up):,} baris × "
                             f"{df_up.shape[1]} kolom. Maksimal 5.000 baris dan 30 kolom.")
                else:
                    changed = ss["data_name"] != up.name
                    ss["df"] = df_up
                    ss["data_name"] = up.name
                    if changed:
                        # render ulang agar kartu status di sidebar ikut diperbarui
                        st.rerun()
            except Exception as e:
                st.error(f"Gagal membaca file CSV: {e}")

    df = ss["df"]
    if df is None:
        st.info("Unggah file CSV untuk memulai.")
        return

    # --- kartu statistik
    n_missing = int(df.isna().sum().sum())
    n_num = int(df.select_dtypes("number").shape[1])
    metric_row([
        ("Observasi", f"{len(df):,}", "Total baris data"),
        ("Variabel", str(df.shape[1]), "Total kolom"),
        ("Nilai Hilang", str(n_missing), "Sel kosong / NaN"),
        ("Variabel Numerik", str(n_num), "Siap dimodelkan"),
    ])
    with st.expander("Pratinjau data (10 baris pertama)"):
        st.dataframe(df.head(10), use_container_width=True)

    # --- penjelajah kolom interaktif
    num_preview = list(df.select_dtypes("number").columns)
    if num_preview:
        with st.expander("Jelajahi Kolom (interaktif)"):
            col_sel = st.selectbox("Pilih variabel numerik untuk dilihat distribusinya",
                                   num_preview, key="explore_col")
            hcol, scol = st.columns([3, 2])
            with hcol:
                fig = px.histogram(df, x=col_sel, nbins=30,
                                   color_discrete_sequence=[C_MID])
                fig.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10),
                                  plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF",
                                  xaxis=dict(gridcolor="#F5E3FA"),
                                  yaxis=dict(gridcolor="#F5E3FA"),
                                  title=f"Distribusi — {col_sel}")
                st.plotly_chart(fig, use_container_width=True)
            with scol:
                st.markdown("**Statistik Ringkas**")
                desc = df[col_sel].describe().round(3)
                st.dataframe(desc.reset_index().set_axis(["Statistik", "Nilai"], axis=1),
                             use_container_width=True, hide_index=True)

    st.markdown('<p class="section-tag">02 &middot; Model Eksternal</p>',
                unsafe_allow_html=True)
    st.caption("Model dilatih di luar dashboard lalu disimpan sebagai file "
               '(misalnya dengan joblib.dump(model, "model.pkl")). '
               "Unggah file model di sini untuk dianalisis.")

    with st.expander("Panduan: membuat file model di luar dashboard"):
        st.code(
            "# contoh: melatih model di luar dashboard lalu menyimpannya ke file\n"
            "import joblib\n"
            "from sklearn.datasets import load_iris\n"
            "from sklearn.pipeline import make_pipeline\n"
            "from sklearn.preprocessing import StandardScaler\n"
            "from sklearn.cluster import KMeans\n\n"
            "iris = load_iris()\n"
            "model = make_pipeline(StandardScaler(), KMeans(n_clusters=3, random_state=42))\n"
            "model.fit(iris.data)\n"
            'joblib.dump(model, "model.pkl")   # file ini yang diunggah ke dashboard\n',
            language="python")
        st.caption("Disarankan menyimpan Pipeline (praproses + model) agar penskalaan "
                   "fitur ikut tersimpan dalam file.")

    mup = st.file_uploader("Seret & letakkan file model (.pkl / .joblib), atau klik untuk memilih",
                           type=["pkl", "joblib", "pickle"], key="model_uploader")

    cols = list(df.columns)
    num_cols = list(df.select_dtypes("number").columns)
    if not num_cols:
        st.error("Dataset tidak memiliki variabel numerik untuk dimodelkan.")
        return
    default_target = "species" if "species" in cols else cols[-1]

    t1, t2 = st.columns(2)
    task = t1.selectbox("Tipe Tugas Model", ["Klasifikasi", "Regresi", "Klastering"],
                        key="cfg_task")
    if task == "Klastering":
        target = None
        feat_default = [c for c in num_cols if c != default_target] or num_cols
        feats = st.multiselect("Variabel Fitur (urutan & jumlah harus sesuai saat model dilatih)",
                               num_cols, default=feat_default)
    else:
        no_target = "(Tidak ada - hanya prediksi)"
        target = t2.selectbox("Variabel Target (opsional, untuk evaluasi)",
                              [no_target] + cols,
                              index=(cols.index(default_target) + 1)
                              if default_target in cols else 0)
        target = None if target == no_target else target
        feat_pool = [c for c in cols if c != target] if target else cols
        feat_default = [c for c in feat_pool if c in num_cols] or feat_pool
        feats = st.multiselect("Variabel Fitur (urutan & jumlah harus sesuai saat model dilatih)",
                               feat_pool, default=feat_default)

    if not feats:
        st.warning("Pilih minimal satu variabel fitur sesuai yang dipakai saat melatih model.")
        return

    _, bcol = st.columns([3, 1])
    if bcol.button("Muat & Validasi Model", type="primary", use_container_width=True,
                   disabled=(mup is None)):
        _load_model(task, df, feats, target, mup)
    if mup is None:
        st.caption("Menunggu file model diunggah...")


# ---------------------------------------------------------------------------
# Halaman: Result Analytic
# ---------------------------------------------------------------------------
def page_result():
    ss = get_state()
    res = ss["results"]
    st.markdown('<p class="section-tag">03 &middot; Analisis Hasil</p>', unsafe_allow_html=True)
    st.markdown('<h1 class="h1">Result Analytic</h1>', unsafe_allow_html=True)

    if res is None:
        st.warning("Belum ada model yang dimuat. Buka halaman **Input Data dan Model**, "
                   "unggah file model (.pkl / .joblib), lalu klik *Muat & Validasi Model*.")
        return

    if res["kind"] == "clustering":
        _render_clustering(res)
    else:
        _render_supervised(res)


def _render_clustering(res):
    st.subheader(f"Analisis Klasterisasi — {res['model_name']}")
    st.caption(f"Model: {res['model_class']} · {len(res['features'])} fitur numerik "
               f"({', '.join(res['features'])})")

    m = res["metrics"]
    sil = f"{m['Silhouette Score']:.3f}" if "Silhouette Score" in m else "—"
    db = f"{m['Davies-Bouldin']:.3f}" if "Davies-Bouldin" in m else "—"
    metric_row([
        ("Silhouette Score", sil, "Makin dekat ke 1 makin baik"),
        ("Davies-Bouldin", db, "Makin kecil makin baik"),
        ("Jumlah Klaster", str(res["n_clusters"]), "Klaster terbentuk"),
        ("Observasi", f"{res['n_obs']:,}", "Baris dianalisis"),
    ])

    left, right = st.columns([3, 2])
    with left:
        st.markdown("**Proyeksi 2D (PCA)**")
        pca_df = pd.DataFrame(res["pca"], columns=["PC1", "PC2"])
        pca_df["Klaster"] = res["out_df"]["Cluster_Label"].values
        fig = px.scatter(pca_df, x="PC1", y="PC2", color="Klaster",
                         color_discrete_sequence=CLUSTER_COLORS,
                         labels={"Klaster": ""})
        fig.update_traces(marker=dict(size=8, opacity=0.85,
                                      line=dict(width=1, color="#FFFFFF")))
        fig.update_layout(height=430, plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF",
                          legend=dict(orientation="h", y=1.06, x=0),
                          margin=dict(l=10, r=10, t=30, b=10),
                          xaxis=dict(gridcolor="#F5E3FA", zerolinecolor="#E9CEF2"),
                          yaxis=dict(gridcolor="#F5E3FA", zerolinecolor="#E9CEF2"))
        st.plotly_chart(fig, use_container_width=True)
        vr = res["var_ratio"]
        st.caption(f"PC1 menjelaskan {vr[0]*100:.1f}% variansi · "
                   f"PC2 menjelaskan {vr[1]*100:.1f}% variansi")
    with right:
        st.markdown("**Distribusi Klaster**")
        dist = res["distribution"].copy()
        top = dist["Jumlah"].idxmax()
        bot = dist["Jumlah"].idxmin()
        dist["Keterangan"] = ["Terbanyak" if i == top else
                              ("Tersedikit" if i == bot else "") for i in dist.index]
        st.dataframe(dist, use_container_width=True, hide_index=True)

    st.divider()
    st.markdown("**Data Hasil Klasterisasi**")
    out = res["out_df"]
    csv_buf = io.StringIO()
    out.to_csv(csv_buf, index=False)
    d1, d2 = st.columns([3, 1])
    d2.download_button("Unduh CSV Hasil", csv_buf.getvalue(),
                       "hasil_klasterisasi.csv", "text/csv",
                       use_container_width=True)
    st.dataframe(out, use_container_width=True, height=320)


def _render_supervised(res):
    task = res["task"]
    st.subheader(f"Evaluasi Model — {res['model_name']} ({task})")
    target_txt = res["target"] if res["target"] else "— (tanpa evaluasi)"
    st.caption(f"Model: {res['model_class']} · Target: {target_txt} · "
               f"Fitur: {', '.join(res['features'])} · "
               f"Evaluasi pada seluruh {res['n_obs']:,} baris dataset")

    m = res["metrics"]
    if m is None:
        st.info("Variabel target tidak dipilih — dashboard hanya menampilkan hasil prediksi "
                "tanpa evaluasi.")
        _render_importance(res)
    elif task == "Klasifikasi":
        metric_row([
            ("Akurasi", f"{m['Akurasi']*100:.1f}%", "Seluruh dataset"),
            ("Presisi (Macro)", f"{m['Presisi (Macro)']:.3f}", "Rata-rata semua kelas"),
            ("Recall (Macro)", f"{m['Recall (Macro)']:.3f}", "Rata-rata semua kelas"),
            ("F1-Score (Macro)", f"{m['F1-Score (Macro)']:.3f}", "Harmonik presisi-recall"),
        ])
        left, right = st.columns([2, 2])
        with left:
            st.markdown("**Confusion Matrix**")
            fig = px.imshow(res["cm"], text_auto=True, aspect="auto",
                            x=res["cm_labels"], y=res["cm_labels"],
                            color_continuous_scale="Purples",
                            labels=dict(x="Prediksi", y="Aktual", color="Jumlah"))
            fig.update_layout(height=380, margin=dict(l=10, r=10, t=20, b=10),
                              coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)
        with right:
            _render_importance(res)
    else:
        metric_row([
            ("R²", f"{m['R²']:.3f}", "Proporsi variansi terjelaskan"),
            ("MAE", f"{m['MAE']:.3f}", "Rata-rata galat absolut"),
            ("RMSE", f"{m['RMSE']:.3f}", "Akar galat kuadrat rata-rata"),
            ("Rata-rata Aktual", f"{m['Rata-rata Aktual']:.2f}", "Skala target"),
        ])
        _render_importance(res)

    st.divider()
    st.markdown("**Data Hasil Prediksi**")
    out = res["out_df"]
    csv_buf = io.StringIO()
    out.to_csv(csv_buf, index=False)
    d1, d2 = st.columns([3, 1])
    d2.download_button("Unduh CSV Hasil", csv_buf.getvalue(),
                       "hasil_prediksi.csv", "text/csv", use_container_width=True)
    st.dataframe(out, use_container_width=True, height=320)


def _render_importance(res):
    imp = res.get("importances")
    coef = res.get("coefs")
    if imp is None and coef is None:
        st.info(f"Model {res['model_class']} tidak menyediakan ukuran kepentingan fitur.")
        return
    st.markdown("**Kepentingan Fitur**" if imp is not None
                else "**Besaran Koefisien Fitur**")
    vals = imp if imp is not None else coef
    title = "Kepentingan" if imp is not None else "Koefisien (abs)"
    imp_df = (pd.DataFrame({"Fitur": res["features"], title: np.asarray(vals)})
              .sort_values(title))
    fig = px.bar(imp_df, x=title, y="Fitur", orientation="h",
                 color_discrete_sequence=[C_MID])
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=20, b=10),
                      plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF",
                      xaxis=dict(gridcolor="#F5E3FA"),
                      yaxis=dict(gridcolor="#F5E3FA"))
    st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ss = get_state()
    # Terapkan navigasi terprogram SEBELUM widget radio dibuat
    if ss.get("redirect"):
        ss["nav"] = ss.pop("redirect")
    inject_css()
    render_sidebar()
    page = st.session_state.get("nav", "Home")
    if page == "Home":
        page_home()
    elif page == "Input Data dan Model":
        page_input()
    else:
        page_result()
    _motion_js()


if __name__ == "__main__":
    main()
