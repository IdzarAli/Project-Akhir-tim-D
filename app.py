# -*- coding: utf-8 -*-
"""
Analytic ways — Dashboard Analytic Machine Learning (Streamlit)
Halaman : Home | Upload Data | Supervised Learning | Unsupervised Learning | Results
Tema    : Claymorphism - ungu pastel (palet Siril, #794D8F - #EFE0FA)
Model   : Dilatih langsung di dashboard dari dataset yang diunggah
Jalankan: streamlit run app.py
"""

import base64
import io
import json
import pathlib

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from streamlit.components.v1 import html as components_html

from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR

from models.rf_module import train_random_forest
from models.skater_module import (default_skater_attributes, skater_map_figure,
                                  train_skater)
from models.stdbscan_module import (detect_time_columns, suggest_stdbscan_params,
                                    train_stdbscan)
from models.xgboost_module import load_dataset, train_xgboost

# ---------------------------------------------------------------------------
# Palet warna (poster "Сирень" — 7 warna lavender)
# ---------------------------------------------------------------------------
C_DARK = "#794D8F"
C_MID = "#9B6DB0"
C_SOFT = "#BA8FCC"
C_LIGHT = "#D8B3E6"
C_PALE = "#E9CEF2"
C_BG2 = "#F5E3FA"
C_BG = "#F5E3FA"
C_TEXT = "#3D2549"
CLUSTER_COLORS = [C_DARK, C_MID, C_SOFT, C_LIGHT, C_PALE, "#5E3C72"]

NAV_PAGES = ["Home", "Upload Data", "Supervised Learning",
             "Unsupervised Learning", "Results"]

TEAM_MEMBERS = [
    {
        "name": "Farrel Pandyatama Ismail", "nim": "24031030037", "initials": "FP",
        "role": "The Leader",
        "desc": "Mengawal arah proyek, menyelaraskan ekspektasi pemangku kepentingan "
                "(stakeholder), dan memastikan dashboard selaras dengan visi bisnis.",
    },
    {
        "name": "Amalia Tetra Sahara", "nim": "24031030034", "initials": "AT",
        "role": "The Strategist",
        "desc": "Menerjemahkan masalah bisnis menjadi metrik utama (KPI) dan memastikan "
                "setiap visualisasi mendorong keputusan yang berdampak.",
    },
    {
        "name": "Ridho Adhirangga Satryatama", "nim": "24031030011", "initials": "RS",
        "role": "The Designer",
        "desc": "Merancang antarmuka (UI/UX), hierarki visual, dan alur interaksi agar "
                "dashboard intuitif, estetis, dan mudah dipahami.",
    },
    {
        "name": "Alfina Rahmayanti", "nim": "24031030017", "initials": "AR",
        "role": "The Architect",
        "desc": "Membangun fondasi teknis, data modeling, dan optimasi query agar "
                "pemrosesan data cepat, akurat, dan stabil.",
    },
    {
        "name": "Syamaidzar Alisandaru Ar Rozin", "nim": "24031030051", "initials": "SA",
        "role": "The Survivor",
        "desc": "Menangani masalah mendesak, data kotor, perubahan kebutuhan mendadak "
                "(ad-hoc), dan keterbatasan sumber daya agar dashboard tetap rilis "
                "tepat waktu.",
    },
]

REVIEWS = [
    {
        "name": "Jokowi dodo", "initials": "JD",
        "text": "Saya cukup unggah file CSV, lalu dashboard langsung menampilkan "
                "statistik dan pratinjau data. Tidak perlu menulis kode sama sekali.",
    },
    {
        "name": "Prabowo Subianto", "initials": "PS",
        "text": "Latih model klasifikasi dan regresi sangat mudah. Parameter bisa "
                "diatur, lalu hasilnya langsung terlihat di halaman Results.",
    },
    {
        "name": "Andi Amran Sulaiman", "initials": "AA",
        "text": "Metrik evaluasi dan grafik pentingnya fitur membantuku memahami "
                "model mana yang paling cocok untuk data saya.",
    },
    {
        "name": "Windah Basudara", "initials": "WB",
        "text": "Klastering ST-DBSCAN dan SKATER sangat berguna. Label klaster "
                "bisa diunduh dalam CSV untuk laporan berikutnya.",
    },
]


def _review_group(reviews):
    """Satu kelompok kartu ulasan untuk lintasan marquee."""
    cards = []
    for i, r in enumerate(reviews * 2):
        alt = " alt" if i % 2 else ""
        cards.append(
            f'<div class="review-card{alt}">'
            f'<div class="review-head">'
            f'<div class="review-avatar">{r["initials"]}</div>'
            f'<div><div class="review-name">{r["name"]}</div>'
            f'<div class="review-stars">&#9733;&#9733;&#9733;&#9733;&#9733;</div></div>'
            f'</div>'
            f'<p class="review-text">&ldquo;{r["text"]}&rdquo;</p>'
            f'</div>')
    return f'<div class="reviews-group">{"".join(cards)}</div>'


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
    ss.setdefault("res_supervised", None)
    ss.setdefault("res_unsupervised", None)
    ss.setdefault("model_name", None)
    ss.setdefault("model_class", None)
    return ss


# ---------------------------------------------------------------------------
# CSS kustom
# ---------------------------------------------------------------------------
def inject_css():
    st.markdown(r"""
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Fredoka:wght@500;600;700&family=Nunito:wght@400;600;700;800;900&display=swap');
      html, body, [class*="css"], .stApp {
        font-family:'Nunito','Segoe UI','Plus Jakarta Sans',-apple-system,sans-serif;
        color:#33203F;
      }
      :root {
        /* Palet pastel clay (turunan ungu Siril / "Сирень") */
        --neu-bg:#E7DAF4;
        --neu-bg-soft:#FBF3FF;
        --neu-dark:rgba(155,109,176,.32);
        --neu-light:#FFFFFF;
        --neu-accent:#794D8F;
        --neu-accent-dark:#5F3A78;
        --neu-text:#33203F;
        --neu-muted:#6C5A80;
        /* Claymorphism: bayangan luar lembut + dua bayangan dalam (terang & gelap) */
        --clay-out:0 12px 22px rgba(121,77,143,.22), 0 3px 6px rgba(121,77,143,.12);
        --clay-out-sm:0 8px 15px rgba(121,77,143,.20), 0 2px 4px rgba(121,77,143,.10);
        --clay-out-lg:0 20px 36px rgba(121,77,143,.26), 0 6px 10px rgba(121,77,143,.10);
        --clay-in:inset -7px -7px 14px rgba(255,255,255,.85), inset 6px 6px 14px rgba(155,109,176,.30);
        --clay-in-sm:inset -4px -4px 9px rgba(255,255,255,.82), inset 4px 4px 9px rgba(155,109,176,.27);
        --clay-in-lg:inset -10px -10px 20px rgba(255,255,255,.88), inset 9px 9px 20px rgba(155,109,176,.32);
        --neu-raised:var(--clay-out), var(--clay-in);
        --neu-raised-sm:var(--clay-out-sm), var(--clay-in-sm);
        --neu-raised-lg:var(--clay-out-lg), var(--clay-in-lg);
        --neu-inset:inset 6px 6px 12px rgba(155,109,176,.33), inset -6px -6px 12px rgba(255,255,255,.85), 0 3px 7px rgba(121,77,143,.10);
        --neu-inset-sm:inset 4px 4px 8px rgba(155,109,176,.30), inset -4px -4px 8px rgba(255,255,255,.85), 0 2px 4px rgba(121,77,143,.08);
      }

      html, body, .stApp, [data-testid="stAppViewContainer"] {
        background:#E4D8F0 !important;
        background-image:none !important;
      }
      .h1, h1, .home-title, h1.home-title, .hero-title, .sec-title, .home-head .home-title,
      .banner h2, .brand-title, .feature-title, .flow-title, .metric-value {
        font-family:'Fredoka','Nunito','Segoe UI',sans-serif;
        letter-spacing:.1px;
      }
      .stApp { overflow-x:hidden; }
      [data-testid="stHeader"] { background:transparent; }
      .block-container { padding:clamp(1.4rem, 3vw, 2.4rem) clamp(1rem, 3vw, 2.5rem) 2.5rem;
                         max-width:1200px; position:relative; z-index:1; }

      /* ===== Keyframes halus ===== */
      @keyframes fadeUp { from {opacity:0; transform:translateY(14px);} to {opacity:1; transform:translateY(0);} }
      @keyframes scaleIn { from {opacity:0; transform:scale(.96);} to {opacity:1; transform:scale(1);} }
      @keyframes slideRight { from {opacity:0; transform:translateX(-18px);} to {opacity:1; transform:translateX(0);} }
      @keyframes blinkDot { 0%,100% {opacity:.2;} 50% {opacity:1;} }

      /* ===== Sidebar ===== */
      section[data-testid="stSidebar"] {
        background:var(--neu-bg);
        border-right:none;
        box-shadow:4px 0 14px rgba(186,143,204,.3);
      }
      section[data-testid="stSidebar"] .block-container { padding-top:1.4rem; }
      section[data-testid="stSidebar"] .brand { animation:slideRight .5s ease both; }
      .brand { display:flex; align-items:center; gap:12px; padding:4px 6px 16px 6px;
               border-bottom:1px solid rgba(186,143,204,.45); margin-bottom:14px; }
      .brand-logo { width:46px; height:46px; flex:0 0 auto; object-fit:contain; }
      .brand-eyebrow { font-size:10px; letter-spacing:2px; color:#5E5070; font-weight:700; text-transform:uppercase; }
      .brand-title { font-size:21px; font-weight:800; color:var(--neu-accent-dark); line-height:1.15; margin-top:4px; letter-spacing:-.3px; }
      .brand-sub { font-size:11px; color:var(--neu-muted); line-height:1.5; margin-top:4px; }
      .nav-label { font-size:11px; font-weight:700; color:#5E5070; letter-spacing:1.6px; margin:6px 0 12px 4px; text-transform:uppercase; }

      /* Navigasi radio: pil inset saat aktif, berjarak antar pilihan */
      section[data-testid="stSidebar"] div[data-testid="stRadio"] > div,
      section[data-testid="stSidebar"] div[data-testid="stRadio"] div[role="radiogroup"] {
        display:flex; flex-direction:column; gap:12px; width:100%;
      }
      section[data-testid="stSidebar"] div[data-testid="stRadio"] label {
        width:100%; padding:11px 14px; margin:0 !important; border-radius:14px; background:var(--neu-bg);
        box-shadow:var(--neu-raised-sm); cursor:pointer; border:none;
        transition:box-shadow .2s ease, color .2s ease, transform .2s ease;
      }
      section[data-testid="stSidebar"] div[data-testid="stRadio"] label:hover { box-shadow:var(--neu-raised); }
      section[data-testid="stSidebar"] div[data-testid="stRadio"] label:has(input:checked) { box-shadow:var(--neu-inset); }
      section[data-testid="stSidebar"] div[data-testid="stRadio"] label:has(input:checked) p {
        color:var(--neu-accent-dark) !important; font-weight:700;
      }
      section[data-testid="stSidebar"] div[data-testid="stRadio"] label p { color:var(--neu-text); font-weight:600; }

      /* Kartu status di dasar sidebar */
      section[data-testid="stSidebar"] div[data-testid="stSidebarUserContent"] > div {
        min-height:calc(100vh - 7rem); display:flex; flex-direction:column;
      }
      section[data-testid="stSidebar"] div[data-testid="stSidebarUserContent"] > div > div:last-child {
        flex:1 1 auto; display:flex; flex-direction:column;
      }
      section[data-testid="stSidebar"] div[data-testid="stSidebarUserContent"] > div > div:last-child > div:last-child {
        margin-top:auto;
      }
      .side-status { background:var(--neu-bg); border:none; border-radius:18px;
                     padding:14px 16px; box-shadow:var(--neu-raised-sm);
                     animation:slideRight .55s .08s ease both; }
      .side-status-eyebrow { font-size:10px; letter-spacing:1.4px; font-weight:700; color:var(--neu-accent); text-transform:uppercase; }
      .side-status-name { font-size:13px; font-weight:700; color:var(--neu-text); margin-top:6px; word-break:break-word; }
      .side-status-meta { font-size:11px; color:var(--neu-muted); margin-top:2px; }
      .side-status-div { height:1px; background:rgba(186,143,204,.45); margin:11px 0; }
      .side-version { font-size:10px; color:#5E5070; margin-top:12px; padding-left:2px; }
      .ds-card { background:var(--neu-bg); border:none; border-radius:14px; padding:12px 14px; font-size:13px;
                 color:var(--neu-text); box-shadow:var(--neu-raised-sm); }
      .ds-empty { color:#5E5070; font-style:italic; }

      /* ===== Judul, tag, topbar ===== */
      .topbar { display:flex; align-items:center; justify-content:space-between; margin-bottom:14px; }
      .crumb { font-size:11px; letter-spacing:1.4px; font-weight:700; color:#5E5070; text-transform:uppercase; }
      .crumb b { color:var(--neu-accent-dark); }
      .h1, h1 { color:var(--neu-text); }
      .h1 { font-size:34px; font-weight:800; margin-bottom:2px !important; animation:fadeUp .5s .06s ease both; }
      .accent { color:var(--neu-accent); }
      .section-tag { display:inline-block; background:var(--neu-bg); color:var(--neu-accent); font-weight:700;
                     font-size:11px; letter-spacing:1.4px; padding:5px 14px; border-radius:999px;
                     margin-bottom:8px !important; text-transform:uppercase; box-shadow:var(--neu-inset-sm);
                     animation:fadeUp .5s ease both; }
      .banner { background:var(--neu-bg); color:var(--neu-text); border-radius:22px; padding:22px 26px;
                margin:14px 0 20px 0; box-shadow:var(--neu-raised); animation:fadeUp .55s .1s ease both; }
      .banner h2 { margin:0; color:var(--neu-text); font-size:22px; font-weight:800; }
      .banner p { margin:6px 0 0 0; color:var(--neu-muted); font-size:14px; }

      /* ===== Kartu metrik ===== */
      .metric-row { display:grid; grid-template-columns:repeat(auto-fit, minmax(180px, 1fr));
                    gap:16px; margin:12px 0 20px 0; }
      .metric-card { background:var(--neu-bg); border:none; border-radius:20px;
                     padding:18px 20px; box-shadow:var(--neu-raised-sm);
                     transform-style:preserve-3d;
                     animation:scaleIn .5s ease both; transition:box-shadow .25s ease; }
      .metric-row .metric-card:nth-child(1) { animation-delay:.08s; }
      .metric-row .metric-card:nth-child(2) { animation-delay:.16s; }
      .metric-row .metric-card:nth-child(3) { animation-delay:.24s; }
      .metric-row .metric-card:nth-child(4) { animation-delay:.32s; }
      .metric-card:hover { box-shadow:var(--neu-raised); }
      .metric-value { font-size:32px; font-weight:800; color:var(--neu-accent); line-height:1.1; }
      .metric-label { font-size:11px; color:var(--neu-muted); margin-top:6px; text-transform:uppercase; letter-spacing:1px; font-weight:600; }
      .metric-note { font-size:12px; color:#5E5070; margin-top:3px; }

      /* ===== Tabel kustom ===== */
      .md-table table { border-collapse:collapse; width:100%; }
      .md-table th { background:var(--neu-accent); color:#fff; text-align:left; padding:8px 12px; font-size:13px; }
      .md-table td { border-bottom:1px solid rgba(186,143,204,.35); padding:8px 12px; font-size:13px; }
      .md-table tbody tr:hover td { background:rgba(121,77,143,.06); }
      .badge { display:inline-block; background:var(--neu-accent); color:#fff; font-size:11px; font-weight:700;
               padding:2px 10px; border-radius:999px; margin-left:6px; }
      .badge-soft { background:var(--neu-bg); color:var(--neu-accent-dark); box-shadow:var(--neu-inset-sm); }

      /* ============================================================
         HOME — Soft UI / Neumorphism
         ============================================================ */
      .home-title, h1.home-title { font-size:clamp(26px, 3.2vw, 32px) !important; font-weight:800; color:var(--neu-text);
                    letter-spacing:-.6px; margin:0 0 4px 0 !important; animation:fadeUp .5s ease both; }
      .home-sub { font-size:13.5px; color:var(--neu-muted); margin-bottom:20px; animation:fadeUp .5s .06s ease both; }
      .home-head { display:flex; align-items:center; gap:18px; margin-bottom:20px; flex-wrap:wrap;
                   animation:fadeUp .5s ease both; }
      .home-head-text { min-width:0; flex:1 1 260px; }
      .home-logo { width:72px; height:72px; flex:0 0 auto; object-fit:contain; }
      .home-head .home-title { margin:0 0 4px 0 !important; }
      .home-head .home-sub { margin:0; animation:none; }

      /* Hero: panel raised lembut, tanpa gradasi */
      .hero { position:relative; overflow:hidden; border-radius:26px; padding:clamp(20px, 3vw, 32px) clamp(20px, 3.4vw, 38px);
              color:var(--neu-text); background:var(--neu-bg);
              box-shadow:var(--neu-raised-lg); margin-bottom:24px;
              animation:fadeUp .55s .1s ease both; }
      .hero-copy { position:relative; z-index:2; max-width:calc(100% - 230px); }
      .hero-eyebrow { font-size:11px; letter-spacing:1.8px; font-weight:700; color:var(--neu-accent); text-transform:uppercase; }
      .hero-title { font-size:clamp(30px, 4.2vw, 40px); font-weight:800; letter-spacing:-.8px; margin:12px 0 8px; line-height:1.08;
                    color:var(--neu-accent-dark); }
      .hero-sub { font-size:16px; font-weight:600; color:var(--neu-text); }
      .hero-note { font-size:12.5px; color:var(--neu-muted); margin-top:10px; line-height:1.55; }
      .hero-logo { position:absolute; right:36px; top:50%; width:150px; height:150px;
                   object-fit:contain; z-index:1; transform:translateY(-50%); }
      .hero-logo-glow { display:none; }
      @media (max-width: 1100px) {
        .hero-copy { max-width:calc(100% - 180px); }
        .hero-logo { width:124px; height:124px; right:24px; }
      }
      @media (max-width: 820px) {
        .hero-copy { max-width:100%; }
        .hero-logo { display:none; }
      }

      /* Kartu alur */
      .flow-card { background:var(--neu-bg); border:none; border-radius:20px; padding:20px 24px;
                   margin-bottom:28px; box-shadow:var(--neu-raised-sm);
                   animation:fadeUp .55s .14s ease both; }
      .flow-title { font-size:15px; font-weight:700; color:var(--neu-text); }
      .flow-desc { font-size:12.5px; color:var(--neu-muted); line-height:1.6; margin-top:5px; }
      .flow-desc b { color:var(--neu-accent-dark); }

      /* Judul seksi */
      .sec-title { font-size:20px; font-weight:800; color:var(--neu-text); letter-spacing:-.3px; margin:0; }
      .sec-sub { font-size:12.5px; color:var(--neu-muted); margin:5px 0 14px; }
      .sec-sub b { color:var(--neu-accent-dark); }

      /* Kartu langkah (container Streamlit ber-key step_*) */
      div[class*="st-key-step_"] {
        background:var(--neu-bg); border:none; border-radius:22px;
        padding:20px 20px 12px; position:relative; overflow:hidden;
        min-height:206px; display:flex; flex-direction:column;
        box-shadow:var(--neu-raised);
        transform-style:preserve-3d;
        transition:box-shadow .25s ease;
        animation:fadeUp .55s ease both;
      }
      div[class*="st-key-step_"]:hover { box-shadow:var(--neu-raised-lg); }
      div[class*="st-key-step_"] > div:last-child { margin-top:auto; }
      div[class*="st-key-step_"] [data-testid="stButton"] button {
        background:transparent !important; border:none !important; box-shadow:none !important;
        padding:6px 0 4px !important; margin:0 !important; min-height:0 !important;
        color:var(--neu-accent) !important; font-size:11.5px !important; font-weight:700 !important;
        justify-content:flex-start; text-align:left; width:100%;
      }
      div[class*="st-key-step_"] [data-testid="stButton"] button:hover {
        transform:none !important; box-shadow:none !important;
        color:var(--neu-accent-dark) !important; text-decoration:underline;
      }
      div[class*="st-key-step_"] [data-testid="stButton"] button > div {
        width:100%; display:flex; justify-content:flex-start; text-align:left;
      }
      div[class*="st-key-step_"] [data-testid="stButton"] button p { text-align:left !important; color:inherit !important; }
      div[class*="st-key-step_"] [data-testid="stButton"] button:disabled {
        color:#5E5070 !important; opacity:1 !important; cursor:default;
      }
      .step-eyebrow { display:inline-block; align-self:flex-start; background:var(--neu-bg); color:var(--neu-accent);
                      font-size:10px; font-weight:800; letter-spacing:1px; padding:5px 11px;
                      border-radius:999px; box-shadow:var(--neu-inset-sm); }
      .step-head { font-size:15.5px; font-weight:700; color:var(--neu-text); margin:14px 0 6px; }
      .step-body { font-size:12.5px; color:var(--neu-muted); line-height:1.55; }

      /* Kartu fitur model */
      .feature-card { background:var(--neu-bg); border:none; border-radius:22px;
                      overflow:hidden; height:100%; box-shadow:var(--neu-raised);
                      transform-style:preserve-3d;
                      animation:fadeUp .55s .18s ease both;
                      transition:box-shadow .25s ease; }
      .feature-card:hover { box-shadow:var(--neu-raised-lg); }
      .feature-head { background:transparent; padding:18px 20px 12px;
                      border-bottom:1px solid rgba(186,143,204,.4); }
      .feature-tag { font-size:10px; letter-spacing:1.4px; font-weight:700; color:var(--neu-accent); text-transform:uppercase; }
      .feature-title { font-size:17.5px; font-weight:800; color:var(--neu-text); margin-top:6px; }
      .feature-sub { font-size:11.5px; color:var(--neu-muted); margin-top:3px; }
      .feature-table { width:100%; border-collapse:collapse; }
      .feature-table td { padding:12px 20px; font-size:12.5px; border-bottom:1px solid rgba(186,143,204,.3);
                          vertical-align:top; line-height:1.5; color:var(--neu-muted); }
      .feature-table tr:last-child td { border-bottom:none; }
      .feature-table td:first-child { font-weight:700; color:var(--neu-text); width:34%; }
      .algo-for { display:block; margin-top:3px; font-size:10px; font-weight:700;
                  letter-spacing:.5px; color:var(--neu-accent); text-transform:uppercase; }
      .feature-note { margin-top:14px; font-size:11.5px; color:var(--neu-muted); line-height:1.55;
                      background:var(--neu-bg); border:none; border-radius:16px;
                      padding:12px 16px; box-shadow:var(--neu-inset-sm); }
      .feature-note b { color:var(--neu-accent-dark); }

      /* Tim pengembang (kartu peran): 2 baris, 3 lalu 2 */
      .sec-head-row { display:flex; justify-content:space-between; align-items:baseline; gap:8px; flex-wrap:wrap;
                      margin:clamp(22px, 3vw, 32px) 0 14px; }
      .team-label { font-size:11px; letter-spacing:1.4px; color:#5E5070; font-weight:700; text-transform:uppercase; }
      .team-grid { display:grid; grid-template-columns:repeat(6, minmax(0, 1fr)); gap:16px; }
      .team-grid .team-card { grid-column:span 2; }
      .team-grid .team-card:nth-child(n+4) { grid-column:span 3; }
      .team-card { background:var(--neu-bg); border:none; border-radius:22px; padding:18px 16px 16px;
                   position:relative; overflow:hidden; display:flex; flex-direction:column;
                   transform-style:preserve-3d;
                   animation:fadeUp .55s ease both; box-shadow:var(--neu-raised-sm);
                   transition:box-shadow .25s ease; }
      .team-grid .team-card:nth-child(2) { animation-delay:.06s; }
      .team-grid .team-card:nth-child(3) { animation-delay:.12s; }
      .team-grid .team-card:nth-child(4) { animation-delay:.18s; }
      .team-grid .team-card:nth-child(5) { animation-delay:.24s; }
      .team-card:hover { box-shadow:var(--neu-raised); }
      .team-avatar { width:42px; height:42px; border-radius:14px; background:var(--neu-bg); color:var(--neu-accent-dark);
                     display:flex; align-items:center; justify-content:center; font-weight:800;
                     font-size:13.5px; letter-spacing:.5px; margin-bottom:12px; flex:0 0 auto;
                     box-shadow:var(--neu-inset-sm); }
      .team-name { font-size:13.5px; font-weight:800; color:var(--neu-text); line-height:1.35; }
      .team-nim { font-size:10.5px; font-weight:700; color:var(--neu-accent); letter-spacing:.8px; margin-top:2px; }
      .team-role { display:inline-block; align-self:flex-start; margin-top:9px; background:var(--neu-bg); color:var(--neu-accent-dark);
                   font-size:10px; font-weight:700; letter-spacing:.5px; padding:5px 10px;
                   border-radius:999px; text-transform:uppercase; box-shadow:var(--neu-inset-sm); }
      .team-desc { font-size:12px; color:var(--neu-muted); line-height:1.55; margin-top:9px; }
      @media (max-width: 900px) {
        .team-grid { grid-template-columns:repeat(2, minmax(0, 1fr)); }
        .team-grid .team-card, .team-grid .team-card:nth-child(n+4) { grid-column:span 1; }
        .team-grid .team-card:last-child:nth-child(odd) {
          grid-column:1 / -1; justify-self:center; width:calc(50% - 8px);
        }
      }
      @media (max-width: 620px) {
        .team-grid { grid-template-columns:1fr; }
        .team-grid .team-card:last-child:nth-child(odd) { width:100%; }
        .feature-card, .flow-card, .banner { border-radius:18px; }
        .home-head { gap:12px; }
        .home-logo { width:58px; height:58px; }
      }
      .team-note { font-size:11px; color:#5E5070; margin-top:10px; }

      /* Footer halaman */
      .home-footer { display:flex; justify-content:space-between; align-items:center; margin-top:36px;
                     padding-top:16px; border-top:1px solid rgba(186,143,204,.45); font-size:11px; color:#5E5070; }
      .home-footer b { color:var(--neu-accent-dark); font-weight:700; }

      /* ===== Tombol Soft UI ===== */
      .stButton > button, .stDownloadButton > button {
        border-radius:14px !important; border:none !important; background:var(--neu-bg) !important;
        color:var(--neu-text) !important; font-weight:600 !important;
        box-shadow:var(--neu-raised-sm) !important;
        transition:box-shadow .2s ease, transform .2s ease, background .2s ease !important;
      }
      .stButton > button:hover, .stDownloadButton > button:hover {
        transform:translateY(-1px); box-shadow:var(--neu-raised) !important; border:none !important;
      }
      .stButton > button:active, .stDownloadButton > button:active {
        transform:translateY(0); box-shadow:var(--neu-inset-sm) !important;
      }
      .stButton > button[kind="primary"] {
        background:var(--neu-accent) !important; color:#FFFFFF !important;
        box-shadow:5px 5px 12px rgba(186,143,204,.55), -5px -5px 12px rgba(255,255,255,.95) !important;
      }
      .stButton > button[kind="primary"]:hover { background:#6A3F7F !important; }
      .stButton > button[kind="primary"]:active {
        box-shadow:inset 3px 3px 7px rgba(46,25,58,.45), inset -3px -3px 7px rgba(255,255,255,.18) !important;
      }
      .stButton > button[kind="primary"] p,
      .stButton > button[kind="primary"] div { color:#FFFFFF !important; }
      .stButton > button p, .stDownloadButton > button p { color:inherit; }
      .stButton > button:disabled { opacity:.55 !important; box-shadow:none !important; }

      /* ===== Input & kontrol (inset lembut) ===== */
      [data-testid="stSelectbox"] [data-baseweb="select"] > div,
      [data-testid="stMultiSelect"] [data-baseweb="select"] > div,
      [data-testid="stTextInput"] [data-baseweb="input"],
      [data-testid="stNumberInput"] [data-baseweb="input"],
      [data-testid="stTextArea"] [data-baseweb="textarea"],
      [data-baseweb="input"], [data-baseweb="textarea"], [data-baseweb="select"] > div {
        background:var(--neu-bg) !important;
        border:none !important;
        border-radius:12px !important;
        box-shadow:var(--neu-inset-sm) !important;
      }
      [data-testid="stNumberInput"] button {
        background:var(--neu-bg) !important; border:none !important; box-shadow:none !important;
        color:var(--neu-text) !important;
      }
      [data-baseweb="input"] input, [data-baseweb="textarea"] textarea,
      [data-testid="stTextInput"] input, [data-testid="stNumberInput"] input {
        color:var(--neu-text) !important; background:transparent !important;
      }
      [data-testid="stSelectbox"] .react-aria-ComboBox > div[role="group"],
      [data-testid="stMultiSelect"] div[role="group"]:has(> [data-testid="stMultiSelectTagsContainer"]),
      [data-testid="stSelectbox"] .react-aria-ComboBox > div[role="group"]:focus-within {
        background:var(--neu-bg) !important;
        border:none !important;
        border-radius:12px !important;
        box-shadow:var(--neu-inset-sm) !important;
      }
      [data-testid="stSelectbox"] .react-aria-ComboBox input,
      [data-testid="stSelectbox"] .react-aria-ComboBox button,
      [data-testid="stMultiSelect"] input { background:transparent !important; color:var(--neu-text) !important; }
      [data-testid="stMultiSelectTagsContainer"] [data-tag] {
        background:var(--neu-bg) !important; color:var(--neu-accent-dark) !important;
        border-radius:999px !important; box-shadow:var(--neu-inset-sm) !important;
      }
      [data-testid="stMultiSelectTagsContainer"] [data-tag] span,
      [data-testid="stMultiSelectTagsContainer"] [data-tag] button { color:var(--neu-accent-dark) !important; }
      [data-testid="stSelectboxVirtualDropdown"], .react-aria-Popover, [role="listbox"] {
        background:var(--neu-bg-soft) !important; border:none !important;
        border-radius:14px !important; box-shadow:var(--neu-raised) !important;
      }
      [role="option"]:hover, [role="option"][aria-selected="true"] { background:rgba(121,77,143,.10) !important; }
      [data-testid="stSlider"] div[data-rac][style*="position: absolute"][style*="transform"] {
        background:var(--neu-bg) !important; box-shadow:var(--neu-raised-sm) !important;
        border:2px solid var(--neu-accent) !important; border-radius:50% !important;
        width:16px !important; height:16px !important;
      }
      [data-baseweb="popover"] [role="listbox"], [data-baseweb="menu"] {
        background:var(--neu-bg-soft) !important; border:none !important; border-radius:14px !important;
        box-shadow:var(--neu-raised) !important;
      }
      [data-baseweb="popover"] [role="option"]:hover, [data-baseweb="popover"] [aria-selected="true"] {
        background:rgba(121,77,143,.10) !important;
      }

      /* Expander */
      [data-testid="stExpander"] details {
        background:var(--neu-bg); border:none; border-radius:18px;
        box-shadow:var(--neu-raised-sm); overflow:hidden;
      }
      [data-testid="stExpander"] summary { padding:13px 18px; }
      [data-testid="stExpander"] summary:hover { color:var(--neu-accent-dark); }
      [data-testid="stExpander"] summary p { font-weight:600; }

      /* ===== Konten dinamis (grafik, tabel, uploader) ===== */
      [data-testid="stPlotlyChart"], [data-testid="stDataFrame"] {
        background:var(--neu-bg); border-radius:18px; box-shadow:var(--neu-raised-sm);
        padding:10px; transition:box-shadow .25s ease;
      }
      [data-testid="stDataFrame"] { padding:4px; overflow:hidden; }
      [data-testid="stPlotlyChart"]:hover, [data-testid="stDataFrame"]:hover { box-shadow:var(--neu-raised); }

      [data-testid="stFileUploaderDropzone"] {
        background:var(--neu-bg) !important; border:none !important; border-radius:18px !important;
        box-shadow:var(--neu-inset-sm) !important; padding:18px 20px !important;
      }
      [data-testid="stFileUploaderDropzone"]:hover { box-shadow:var(--neu-inset) !important; }
      [data-testid="stFileUploaderDropzone"] button { box-shadow:var(--neu-raised-sm) !important; }

      [data-testid="stFileUploader"], [data-testid="stInfo"], [data-testid="stWarning"],
      [data-testid="stSuccess"], [data-testid="stError"] { animation:fadeUp .5s .1s ease both; }
      [data-testid="stAlert"] {
        border-radius:16px !important; border:none !important; box-shadow:var(--neu-inset-sm) !important;
        background:var(--neu-bg) !important;
      }
      [data-testid="stAlert"] > div { background:transparent !important; }

      /* Tabs */
      [data-baseweb="tab-list"] { gap:8px; border-bottom:none !important; background:transparent; }
      button[data-baseweb="tab"] {
        border-radius:12px !important; padding:8px 16px !important; background:var(--neu-bg);
        box-shadow:var(--neu-raised-sm); color:var(--neu-muted) !important; border:none !important;
        transition:box-shadow .2s ease, color .2s ease;
      }
      button[data-baseweb="tab"][aria-selected="true"] {
        box-shadow:var(--neu-inset-sm); color:var(--neu-accent-dark) !important;
      }
      button[data-baseweb="tab"] p { color:inherit !important; font-weight:600; }
      [data-baseweb="tab-highlight"], [data-baseweb="tab-border"] { display:none !important; }
      [data-testid="stSubheader"] h3 { color:var(--neu-text); font-weight:700; }
      [data-testid="stCaptionContainer"] { color:var(--neu-muted); }
      hr { border-color:rgba(186,143,204,.45) !important; }

      /* Chrome Streamlit disembunyikan agar bersih */
      [data-testid="stToolbarActions"], [data-testid="stAppDeployButton"],
      [data-testid="stDecoration"], [data-testid="stStatusWidget"],
      #MainMenu { display:none !important; }
      [data-testid="stExpandSidebarButton"] button,
      [data-testid="stSidebarCollapseButton"] button {
        width:32px; height:32px; border-radius:10px !important;
        background:var(--neu-bg) !important; border:none !important;
        box-shadow:var(--neu-raised-sm) !important; color:var(--neu-text) !important;
      }
      [data-testid="stExpandSidebarButton"] button:hover,
      [data-testid="stSidebarCollapseButton"] button:hover { box-shadow:var(--neu-raised) !important; }

      /* Keterangan batas unggah CSV (ganti teks bawaan Streamlit) */
      div[class*="st-key-uploader"] [data-testid="stFileUploaderDropzoneInstructions"] span {
        font-size:0 !important;
      }
      div[class*="st-key-uploader"] [data-testid="stFileUploaderDropzoneInstructions"] span::after {
        content:"Upload CSV max 5 MB, 5,000 rows, 30 columns";
        font-size:12px !important; color:#6A5C7B;
      }

      /* ============================================================
         CLAYMORPHISM — lapisan bentuk empuk (matte clay 3D)
         ============================================================ */
      .hero, .banner, div[class*="st-key-step_"], .feature-card, .team-card,
      .metric-card, .flow-card, .side-status {
        border-radius:30px;
      }
      .hero { border-radius:36px; padding:clamp(24px, 3.2vw, 38px) clamp(24px, 3.6vw, 44px); }
      .hero-logo {
        width:160px; height:160px; padding:14px;
        background:var(--neu-bg); border-radius:42px;
        box-shadow:var(--neu-raised);
      }
      .metric-card { border-radius:28px; padding:22px 24px; }
      .metric-value { font-size:34px; }
      .banner { border-radius:30px; padding:26px 30px; }
      .flow-card { border-radius:28px; padding:22px 26px; }
      div[class*="st-key-step_"] { border-radius:30px; padding:24px 22px 14px; }
      .feature-card { border-radius:30px; }
      .feature-head { padding:22px 24px 14px; }
      .feature-table td { padding:14px 24px; }
      .feature-note { border-radius:22px; padding:14px 18px; }
      .team-card { border-radius:28px; padding:22px 20px 20px; }
      .team-avatar {
        width:48px; height:48px; border-radius:18px;
        background:#D8B3E6;
        box-shadow:var(--neu-raised-sm);
      }
      .section-tag, .step-eyebrow, .team-role {
        padding:6px 15px; font-weight:800;
      }
      .brand-logo {
        width:54px; height:54px; padding:5px; border-radius:20px;
        background:var(--neu-bg); box-shadow:var(--neu-raised-sm);
      }
      .side-status, .ds-card { border-radius:24px; padding:16px 18px; }
      .side-status-div, .brand, .home-footer { border-color:transparent; }
      .brand { border-bottom:none; padding-bottom:14px; margin-bottom:12px; }
      .home-footer { margin-top:40px; padding-top:20px; }

      /* Navigasi & kontrol empuk */
      section[data-testid="stSidebar"] div[data-testid="stRadio"] label {
        border-radius:20px; padding:13px 16px;
      }
      section[data-testid="stSidebar"] div[data-testid="stRadio"] label:has(input:checked) {
        box-shadow:var(--neu-inset);
      }
      section[data-testid="stSidebar"] { box-shadow:8px 0 26px rgba(121,77,143,.16); }

      .stButton > button, .stDownloadButton > button {
        border-radius:20px !important; font-weight:800 !important;
        padding:.6rem 1.25rem !important;
        box-shadow:var(--neu-raised-sm) !important;
      }
      .stButton > button:hover, .stDownloadButton > button:hover {
        transform:translateY(-2px); box-shadow:var(--neu-raised) !important;
      }
      .stButton > button:active, .stDownloadButton > button:active {
        transform:translateY(0); box-shadow:var(--neu-inset-sm) !important;
      }
      .stButton > button[kind="primary"] {
        background:#794D8F !important;
        color:#FFFFFF !important;
        box-shadow:0 12px 20px rgba(95,58,120,.34), inset -4px -4px 9px rgba(58,30,78,.35), inset 4px 4px 9px rgba(225,195,245,.35) !important;
      }
      .stButton > button[kind="primary"]:hover {
        background:#8B5CA6 !important;
      }
      .stButton > button[kind="primary"]:active {
        box-shadow:inset 5px 5px 10px rgba(46,25,58,.45), inset -4px -4px 9px rgba(225,195,245,.22), 0 4px 8px rgba(95,58,120,.22) !important;
      }
      div[class*="st-key-step_"] [data-testid="stButton"] button {
        background:transparent !important; box-shadow:none !important; padding:6px 0 4px !important;
      }

      /* Input, dropdown, tab, expander, grafik */
      [data-testid="stSelectbox"] [data-baseweb="select"] > div,
      [data-testid="stMultiSelect"] [data-baseweb="select"] > div,
      [data-testid="stTextInput"] [data-baseweb="input"],
      [data-testid="stNumberInput"] [data-baseweb="input"],
      [data-testid="stTextArea"] [data-baseweb="textarea"],
      [data-baseweb="input"], [data-baseweb="textarea"], [data-baseweb="select"] > div,
      [data-testid="stSelectbox"] .react-aria-ComboBox > div[role="group"],
      [data-testid="stMultiSelect"] div[role="group"]:has(> [data-testid="stMultiSelectTagsContainer"]),
      [data-testid="stSelectbox"] .react-aria-ComboBox > div[role="group"]:focus-within {
        border-radius:18px !important;
      }
      [data-testid="stSelectboxVirtualDropdown"], .react-aria-Popover, [role="listbox"],
      [data-baseweb="popover"] [role="listbox"], [data-baseweb="menu"] { border-radius:20px !important; }
      button[data-baseweb="tab"] { border-radius:18px !important; padding:10px 18px !important; font-weight:800; }
      [data-testid="stExpander"] details { border-radius:24px; }
      [data-testid="stPlotlyChart"], [data-testid="stDataFrame"] { border-radius:26px; padding:12px; }
      [data-testid="stDataFrame"] { padding:6px; }
      [data-testid="stFileUploaderDropzone"] { border-radius:26px !important; }
      [data-testid="stAlert"] { border-radius:22px !important; }
      [data-testid="stExpandSidebarButton"] button,
      [data-testid="stSidebarCollapseButton"] button { border-radius:14px !important; }
      .badge, .section-tag, .team-role, .step-eyebrow { border-radius:999px !important; }

      /* ============================================================
         WARNA PASTEL / PALET SIRIL — kartu berwarna clay
         ============================================================ */
      /* Latar dibuat tenang & netral agar komponen berwarna menonjol */
      html, body, .stApp, [data-testid="stAppViewContainer"] {
        background-color:#E4D8F0 !important;
        background-image:none !important;
      }
      section[data-testid="stSidebar"] {
        background:#F1E9F8 !important;
      }

      /* Hero berwarna lembut dengan blob clay */
      .hero {
        background:#F5E3FA !important;
      }
      .hero::before {
        content:""; position:absolute; right:48px; top:50%;
        width:230px; height:230px; transform:translateY(-50%);
        border-radius:50%; z-index:0;
        background:#BA8FCC;
        box-shadow:inset -10px -10px 22px rgba(255,255,255,.45),
                   inset 10px 10px 22px rgba(74,42,98,.30),
                   0 16px 28px rgba(95,58,120,.26);
      }
      .hero-copy { max-width:calc(100% - 300px); }
      .hero-title { color:#4A2A62; }
      .hero-note { color:#43305A; }
      @media (max-width: 1100px) {
        .hero-copy { max-width:calc(100% - 250px); }
        .hero::before { width:180px; height:180px; right:34px; }
      }
      @media (max-width: 820px) {
        .hero-copy { max-width:100%; }
        .hero::before { display:none; }
      }
      .hero-eyebrow { color:#5F3A78; }

      /* Banner & kartu alur berwarna */
      .banner { background:#D8B3E6 !important; }
      .banner h2 { color:#3A214E; }
      .banner p { color:#3F2A55; }
      .flow-card { background:#FDF5FF !important; }
      .flow-desc { color:#43305A; }
      .side-status { background:#FFFFFF !important; }

      /* Navigasi: pil aktif ungu clay, hover pastel */
      section[data-testid="stSidebar"] div[data-testid="stRadio"] label {
        background:#FDF5FF !important;
      }
      section[data-testid="stSidebar"] div[data-testid="stRadio"] label:hover {
        background:#F5E3FA !important;
      }
      section[data-testid="stSidebar"] div[data-testid="stRadio"] label:has(input:checked) {
        background:#794D8F !important;
        box-shadow:0 10px 18px rgba(95,58,120,.32),
                   inset -4px -4px 9px rgba(58,30,78,.30),
                   inset 4px 4px 9px rgba(235,210,250,.30);
      }
      section[data-testid="stSidebar"] div[data-testid="stRadio"] label:has(input:checked) p {
        color:#FFFFFF !important;
      }

      /* Label pil berwarna */
      .section-tag {
        background:#794D8F !important; color:#FFFFFF;
        box-shadow:0 7px 13px rgba(121,77,143,.26),
                   inset -3px -3px 6px rgba(58,30,78,.28),
                   inset 3px 3px 6px rgba(235,210,250,.30);
      }
      .feature-tag { color:var(--neu-accent); }
      .team-role { background:#F5E3FA !important; }
      .step-eyebrow {
        background:#794D8F !important; color:#FFFFFF;
        box-shadow:0 6px 12px rgba(121,77,143,.26),
                   inset -3px -3px 6px rgba(58,30,78,.26),
                   inset 3px 3px 6px rgba(235,210,250,.28);
      }

      /* Kartu langkah berwarna */
      div[class*="st-key-step_upload"] { background:#FFFFFF !important; }
      div[class*="st-key-step_model"]  { background:#F5E3FA !important; }
      div[class*="st-key-step_result"] { background:#D8B3E6 !important; }
      .step-body { color:#43305A; }

      /* Kartu fitur: warna berbeda per kolom */
      [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(1) .feature-card {
        background:#F5E3FA !important;
      }
      [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(2) .feature-card {
        background:#E9CEF2 !important;
      }
      [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(3) .feature-card {
        background:#D8B3E6 !important;
      }
      .feature-card .feature-note { background:rgba(253,245,255,.78); box-shadow:var(--neu-inset-sm); }
      .feature-table td { border-bottom-color:rgba(121,77,143,.18); color:#43305A; }
      .feature-head { border-bottom-color:rgba(121,77,143,.20); }

      /* Kartu metrik: 4 warna pastel yang makin kuat */
      .metric-card:nth-child(1) { background:#F5E3FA !important; }
      .metric-card:nth-child(2) { background:#E9CEF2 !important; }
      .metric-card:nth-child(3) { background:#D8B3E6 !important; }
      .metric-card:nth-child(4) { background:#9B6DB0 !important; }
      .metric-card:nth-child(1) .metric-value { color:#794D8F; }
      .metric-card:nth-child(2) .metric-value { color:#744790; }
      .metric-card:nth-child(3) .metric-value { color:#5F3A78; }
      .metric-card:nth-child(4) .metric-value { color:#FFFFFF; }
      .metric-card:nth-child(4) .metric-label { color:#F5E3FA; }
      .metric-card:nth-child(4) .metric-note { color:#F1DDFB; }
      .metric-label { color:#4B355E; }
      .metric-note { color:#43305A; }

      /* Kartu tim: 5 warna pastel yang makin kuat */
      .team-grid .team-card:nth-child(1) { background:#F5E3FA !important; }
      .team-grid .team-card:nth-child(2) { background:#E9CEF2 !important; }
      .team-grid .team-card:nth-child(3) { background:#D8B3E6 !important; }
      .team-grid .team-card:nth-child(4) { background:#BA8FCC !important; }
      .team-grid .team-card:nth-child(5) { background:#E9CEF2 !important; }
      .team-desc { color:#3F2A55; }
      .team-avatar {
        background:#794D8F !important; color:#FFFFFF;
        box-shadow:0 8px 14px rgba(95,58,120,.28),
                   inset -3px -3px 7px rgba(58,30,78,.28),
                   inset 3px 3px 7px rgba(235,210,250,.30);
      }

      /* Tombol, tab, expander, tabel */
      .stButton > button:not([kind="primary"]), .stDownloadButton > button {
        background:#F5E3FA !important;
      }
      .stButton > button:not([kind="primary"]):hover, .stDownloadButton > button:hover {
        background:#FFFFFF !important;
      }
      button[data-baseweb="tab"] { background:#F5E3FA !important; }
      button[data-baseweb="tab"][aria-selected="true"] {
        background:#794D8F !important;
        color:#FFFFFF !important;
        box-shadow:0 8px 14px rgba(95,58,120,.28),
                   inset -3px -3px 7px rgba(58,30,78,.28),
                   inset 3px 3px 7px rgba(235,210,250,.28) !important;
      }
      button[data-baseweb="tab"][aria-selected="true"] p { color:#FFFFFF !important; }
      [data-testid="stExpander"] details { background:#FDF5FF !important; }
      [data-testid="stPlotlyChart"], [data-testid="stDataFrame"] {
        background:#FDF5FF !important;
      }
      .md-table th { background:#794D8F; }
      .badge { background:#794D8F; }
      [data-testid="stFileUploaderDropzone"] {
        background:#FDF5FF !important;
      }

      /* ============================================================
         KONSEP WARNA SOLID — panel ungu pekat, kartu putih, aksen solid
         ============================================================ */
      html, body, .stApp, [data-testid="stAppViewContainer"] {
        background:#F3ECFB !important;
        background-image:none !important;
      }

      /* Sidebar: panel ungu solid, teks putih, pil aktif putih */
      section[data-testid="stSidebar"] {
        background:#794D8F !important;
        box-shadow:6px 0 22px rgba(74,42,98,.28) !important;
      }
      section[data-testid="stSidebar"] .brand { border-bottom-color:rgba(255,255,255,.20) !important; }
      section[data-testid="stSidebar"] .brand-eyebrow,
      section[data-testid="stSidebar"] .nav-label,
      section[data-testid="stSidebar"] .side-version { color:#E9CEF2 !important; }
      section[data-testid="stSidebar"] .brand-title { color:#FFFFFF !important; }
      section[data-testid="stSidebar"] .brand-sub { color:#E9CEF2 !important; }
      section[data-testid="stSidebar"] .brand-logo { background:#FFFFFF !important; }
      section[data-testid="stSidebar"] div[data-testid="stRadio"] label {
        background:#8B5CA6 !important;
        box-shadow:inset 3px 3px 7px rgba(58,30,78,.35),
                   inset -3px -3px 7px rgba(233,206,242,.22),
                   0 6px 12px rgba(58,30,78,.24) !important;
      }
      section[data-testid="stSidebar"] div[data-testid="stRadio"] label:hover {
        background:#9B6DB0 !important;
      }
      section[data-testid="stSidebar"] div[data-testid="stRadio"] label p {
        color:#FFFFFF !important; font-weight:700;
      }
      section[data-testid="stSidebar"] div[data-testid="stRadio"] label:has(input:checked) {
        background:#FFFFFF !important;
        box-shadow:0 10px 18px rgba(58,30,78,.30),
                   inset -3px -3px 7px rgba(186,143,204,.30),
                   inset 3px 3px 7px rgba(255,255,255,.90) !important;
      }
      section[data-testid="stSidebar"] div[data-testid="stRadio"] label:has(input:checked) p {
        color:#794D8F !important;
      }

      /* Hero: panel ungu solid dengan teks putih */
      .hero {
        background:#794D8F !important;
        box-shadow:0 20px 34px rgba(74,42,98,.32),
                   inset -6px -6px 14px rgba(58,30,78,.30),
                   inset 6px 6px 14px rgba(233,206,242,.22),
                   0 8px 14px rgba(74,42,98,.20) !important;
      }
      .hero-eyebrow { color:#E9CEF2 !important; }
      .hero-title { color:#FFFFFF !important; }
      .hero-sub { color:#FFFFFF !important; }
      .hero-note { color:#F5E3FA !important; }
      .hero::before {
        background:#9B6DB0 !important;
        box-shadow:inset -10px -10px 22px rgba(58,30,78,.35),
                   inset 10px 10px 22px rgba(233,206,242,.30),
                   0 14px 24px rgba(58,30,78,.30) !important;
      }
      .hero-logo {
        background:#FFFFFF !important;
        box-shadow:0 12px 20px rgba(58,30,78,.28),
                   inset -4px -4px 9px rgba(186,143,204,.35),
                   inset 4px 4px 9px rgba(255,255,255,.90) !important;
      }

      /* Banner: panel ungu solid */
      .banner {
        background:#794D8F !important;
        box-shadow:0 16px 28px rgba(74,42,98,.28),
                   inset -5px -5px 12px rgba(58,30,78,.28),
                   inset 5px 5px 12px rgba(233,206,242,.22) !important;
      }
      .banner h2 { color:#FFFFFF !important; }
      .banner p { color:#F5E3FA !important; }

      /* Kartu isi: putih solid dengan bayangan clay */
      .flow-card, .side-status { background:#FFFFFF !important; }
      div[class*="st-key-step_upload"],
      div[class*="st-key-step_model"],
      div[class*="st-key-step_result"] { background:#FFFFFF !important; }
      [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(1) .feature-card,
      [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(2) .feature-card,
      [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(3) .feature-card {
        background:#FFFFFF !important;
      }
      .team-grid .team-card:nth-child(1),
      .team-grid .team-card:nth-child(2),
      .team-grid .team-card:nth-child(3),
      .team-grid .team-card:nth-child(4),
      .team-grid .team-card:nth-child(5) { background:#FFFFFF !important; }
      .feature-note { background:#F5E3FA !important; }

      /* Label kecil: pil warna solid */
      .step-eyebrow { color:#FFFFFF !important; }
      div[class*="st-key-step_upload"] .step-eyebrow { background:#794D8F !important; }
      div[class*="st-key-step_model"] .step-eyebrow { background:#9B6DB0 !important; }
      div[class*="st-key-step_result"] .step-eyebrow { background:#BA8FCC !important; }
      .feature-tag {
        display:inline-block; padding:4px 12px; border-radius:999px;
        background:#794D8F; color:#FFFFFF !important;
        box-shadow:0 5px 10px rgba(74,42,98,.22);
      }
      [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(2) .feature-tag { background:#9B6DB0; }
      [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(3) .feature-tag { background:#BA8FCC; }
      .team-role { background:#E9CEF2 !important; }

      /* Kartu metrik: putih dan ungu solid bertingkat */
      .metric-card:nth-child(1) { background:#FFFFFF !important; }
      .metric-card:nth-child(2) { background:#D8B3E6 !important; }
      .metric-card:nth-child(3) { background:#9B6DB0 !important; }
      .metric-card:nth-child(4) { background:#794D8F !important; }
      .metric-card:nth-child(2) .metric-value { color:#4A2A62 !important; }
      .metric-card:nth-child(2) .metric-label { color:#4A2A62 !important; }
      .metric-card:nth-child(2) .metric-note { color:#3F2A55 !important; }
      .metric-card:nth-child(3) .metric-value,
      .metric-card:nth-child(4) .metric-value { color:#FFFFFF !important; }
      .metric-card:nth-child(3) .metric-label,
      .metric-card:nth-child(4) .metric-label { color:#F5E3FA !important; }
      .metric-card:nth-child(3) .metric-note,
      .metric-card:nth-child(4) .metric-note { color:#F5E3FA !important; }

      /* Tombol sekunder, tab, panel data: putih solid */
      .stButton > button:not([kind="primary"]), .stDownloadButton > button {
        background:#FFFFFF !important;
      }
      .stButton > button:not([kind="primary"]):hover, .stDownloadButton > button:hover {
        background:#F5E3FA !important;
      }
      button[data-baseweb="tab"] { background:#FFFFFF !important; }
      [data-testid="stExpander"] details,
      [data-testid="stPlotlyChart"], [data-testid="stDataFrame"],
      [data-testid="stFileUploaderDropzone"] { background:#FFFFFF !important; }

      /* ============================================================
         CLAY 3D — kedalaman ekstra (isometrik, empuk, matte)
         ============================================================ */
      :root {
        /* Bayangan lebih dalam: benda terlihat tebal & melayang */
        --clay-out:0 22px 36px rgba(95,58,120,.28), 0 9px 15px rgba(95,58,120,.18), 0 2px 4px rgba(95,58,120,.14);
        --clay-out-sm:0 15px 25px rgba(95,58,120,.26), 0 6px 10px rgba(95,58,120,.16), 0 2px 3px rgba(95,58,120,.12);
        --clay-out-lg:0 34px 56px rgba(95,58,120,.32), 0 14px 22px rgba(95,58,120,.18), 0 4px 7px rgba(95,58,120,.12);
        /* Cahaya dari kiri atas, gelap di kanan bawah, plus bibir tebal di tepi */
        --clay-in:inset -9px -9px 18px rgba(255,255,255,.95), inset 9px 9px 18px rgba(121,77,143,.40),
                  inset 3px 3px 2px rgba(255,255,255,.60), inset -3px -3px 3px rgba(95,58,120,.22),
                  inset 0 -7px 12px rgba(95,58,120,.16);
        --clay-in-sm:inset -5px -5px 10px rgba(255,255,255,.92), inset 5px 5px 10px rgba(121,77,143,.36),
                     inset 2px 2px 1px rgba(255,255,255,.60), inset -2px -2px 2px rgba(95,58,120,.20),
                     inset 0 -4px 7px rgba(95,58,120,.14);
        --clay-in-lg:inset -12px -12px 24px rgba(255,255,255,.95), inset 12px 12px 24px rgba(121,77,143,.42),
                     inset 4px 4px 3px rgba(255,255,255,.62), inset -4px -4px 4px rgba(95,58,120,.24),
                     inset 0 -9px 16px rgba(95,58,120,.18);
        --neu-raised:var(--clay-out), var(--clay-in);
        --neu-raised-sm:var(--clay-out-sm), var(--clay-in-sm);
        --neu-raised-lg:var(--clay-out-lg), var(--clay-in-lg);
      }

      /* Kartu terlihat mengambang: naik saat disentuh, bayangan melebar */
      .metric-card, .feature-card, .team-card, div[class*="st-key-step_"], .flow-card {
        transition:box-shadow .25s ease, translate .25s ease;
        will-change:translate, transform;
      }
      .metric-card:hover, .feature-card:hover, .team-card:hover,
      div[class*="st-key-step_"]:hover, .flow-card:hover {
        translate:0 -6px;
        box-shadow:var(--clay-out-lg), var(--clay-in);
      }

      /* Tombol utama lebih tebal dan kenyal */
      .stButton > button[kind="primary"] {
        box-shadow:0 16px 26px rgba(95,58,120,.36), 0 6px 9px rgba(95,58,120,.22),
                   inset -5px -5px 10px rgba(58,30,78,.40), inset 5px 5px 10px rgba(235,210,250,.38) !important;
      }
      .stButton > button[kind="primary"]:hover {
        translate:0 -3px;
        box-shadow:0 20px 32px rgba(95,58,120,.40), 0 8px 12px rgba(95,58,120,.24),
                   inset -5px -5px 10px rgba(58,30,78,.34), inset 5px 5px 10px rgba(235,210,250,.42) !important;
      }
      .stButton > button[kind="primary"]:active {
        translate:0 0;
      }

      /* Grafik & tabel ikut terasa empuk: bingkai dalam clay */
      [data-testid="stPlotlyChart"], [data-testid="stDataFrame"] {
        box-shadow:var(--clay-out-sm), var(--clay-in-sm);
      }
      [data-testid="stExpander"] details {
        box-shadow:var(--clay-out-sm), var(--clay-in-sm);
      }
      [data-testid="stFileUploaderDropzone"] {
        box-shadow:var(--clay-in), var(--clay-out-sm) !important;
      }

      /* ===== Ulasan berjalan (marquee) ===== */
      @keyframes reviews-left {
        0% { transform:translateX(0); }
        100% { transform:translateX(-50%); }
      }
      .reviews-sec { margin-top:34px;
                     margin-left:calc(50% - 50vw); margin-right:calc(50% - 50vw);
                     overflow:hidden; }
      .reviews-head { text-align:center; margin-bottom:16px; padding:0 16px; }
      .reviews-head .sec-title { margin-bottom:6px; }
      .reviews-sub { font-size:13px; color:#5E5070; max-width:560px; margin:0 auto; }
      .reviews-marquee { position:relative; width:100%; overflow:hidden; padding:10px 0;
                         display:flex; flex-direction:column; gap:16px; }
      .reviews-track { display:flex; width:max-content; gap:0;
                       animation:reviews-left 55s linear infinite; }
      .reviews-track.reverse { animation-direction:reverse; }
      .reviews-track:hover { animation-play-state:paused; }
      .reviews-group { display:flex; gap:18px; padding-right:18px; }
      .review-card { width:320px; flex-shrink:0; text-align:left; padding:18px 20px;
                     border-radius:22px; background:#FFFFFF;
                     box-shadow:var(--clay-out-sm), var(--clay-in-sm);
                     transition:transform .25s ease, box-shadow .25s ease; }
      .review-card.alt { background:#F5E3FA; }
      .review-card:hover { transform:translateY(-4px); }
      .review-head { display:flex; align-items:center; gap:12px; margin-bottom:10px; }
      .review-avatar { width:42px; height:42px; flex-shrink:0; border-radius:50%;
                       background:#794D8F; color:#FFFFFF; font-weight:800; font-size:14px;
                       display:flex; align-items:center; justify-content:center;
                       box-shadow:var(--clay-out-sm); }
      .review-card.alt .review-avatar { background:#9B6DB0; }
      .review-name { font-weight:700; font-size:15px; color:#4A2A62; line-height:1.2; }
      .review-stars { color:#794D8F; font-size:12px; letter-spacing:2px; margin-top:3px; }
      .review-text { font-size:13.5px; line-height:1.55; color:#3D2549; margin:0; }
      @media (max-width:640px) {
        .review-card { width:270px; }
      }

      /* ===== Smooth scroll & reveal ===== */
      html, body, .stApp, [data-testid="stAppViewContainer"],
      [data-testid="stMain"], section.main { scroll-behavior:smooth; }

      /* Fokus keyboard yang jelas untuk aksesibilitas */
      .stButton > button:focus-visible, .stDownloadButton > button:focus-visible,
      button[data-baseweb="tab"]:focus-visible,
      [data-testid="stExpander"] summary:focus-visible,
      [role="option"]:focus-visible {
        outline:2px solid var(--neu-accent) !important; outline-offset:3px;
      }
      section[data-testid="stSidebar"] div[data-testid="stRadio"] label:has(input:focus-visible) {
        outline:2px solid var(--neu-accent) !important; outline-offset:2px;
      }

      /* Scrollbar lembut */
      ::-webkit-scrollbar { width:10px; height:10px; }
      ::-webkit-scrollbar-track { background:transparent; }
      ::-webkit-scrollbar-thumb { background:#D8B3E6; border-radius:8px; border:2px solid var(--neu-bg); }
      ::-webkit-scrollbar-thumb:hover { background:#BA8FCC; }

      @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after { animation-duration:.001ms !important; animation-iteration-count:1 !important;
                                 transition-duration:.001ms !important; scroll-behavior:auto !important; }
      }
    </style>
    """, unsafe_allow_html=True)


def _gsap_js(page):
    """Animasi GSAP, reveal saat scroll, tilt kartu, dan smooth scrolling."""
    script = r"""
    <script>
    (function () {
      const doc = window.parent.document;
      const win = window.parent;
      const PAGE = __PAGE__;

      // Buka sidebar navigasi sekali per sesi bila sebelumnya tertutup.
      try {
        const sb = doc.querySelector('[data-testid="stSidebar"]');
        if (sb && sb.getAttribute('aria-expanded') === 'false' &&
            !win.sessionStorage.getItem('aw_nav_autoexpanded')) {
          win.sessionStorage.setItem('aw_nav_autoexpanded', '1');
          const openBtn = doc.querySelector('[data-testid="stExpandSidebarButton"]');
          if (openBtn) openBtn.click();
        }
      } catch (e) {}

      function render() {
        if (!win.gsap || !win.ScrollTrigger) return;
        const gsap = win.gsap;
        const ST = win.ScrollTrigger;
        if (win.__awGsap) { win.__awGsap.refresh(PAGE); return; }
        if (win.ScrollToPlugin) gsap.registerPlugin(ST, win.ScrollToPlugin);
        else gsap.registerPlugin(ST);

        const reduce = win.matchMedia &&
          win.matchMedia('(prefers-reduced-motion: reduce)').matches;
        const canHover = win.matchMedia && win.matchMedia('(hover: hover)').matches;

        function findScroller() {
          const cands = ['[data-testid="stMain"]', '[data-testid="stAppViewContainer"]', 'section.main'];
          for (let i = 0; i < cands.length; i++) {
            const el = doc.querySelector(cands[i]);
            if (!el) continue;
            const cs = win.getComputedStyle(el);
            if (el.scrollHeight > el.clientHeight + 8 &&
                /(auto|scroll|overlay)/.test(cs.overflowY)) return el;
          }
          return doc.scrollingElement || doc.documentElement;
        }

        let scroller = findScroller();
        const isWinScroll = function () {
          return scroller === doc.scrollingElement || scroller === doc.documentElement ||
                 scroller === doc.body;
        };
        const getScroller = function () {
          if (!isWinScroll() && doc.body.contains(scroller)) return scroller;
          scroller = findScroller();
          return scroller;
        };
        const stCfg = function () { return isWinScroll() ? undefined : scroller; };
        const scrollTopOf = function () {
          const el = getScroller();
          return isWinScroll() ? (doc.scrollingElement.scrollTop || 0) : el.scrollTop;
        };
        const maxScroll = function () {
          const el = getScroller();
          return isWinScroll()
            ? (doc.scrollingElement.scrollHeight - win.innerHeight)
            : (el.scrollHeight - el.clientHeight);
        };

        // ---------- Smooth scrolling (wheel) ----------
        if (!reduce && !win.__awWheel) {
          win.__awWheel = true;
          let target = 0, tween = null;
          win.addEventListener('wheel', function (e) {
            if (e.ctrlKey || e.defaultPrevented) return;
            const t = e.target;
            if (!t || !t.closest) return;
            if (t.closest('[data-testid="stPlotlyChart"],[data-testid="stDataFrame"],' +
                          '[role="listbox"],[data-baseweb="popover"],[data-baseweb="select"],' +
                          'pre,textarea,.stNumberInput')) return;
            const el = getScroller();
            if (!el) return;
            // biarkan elemen dalam yang memang bisa di-scroll sendiri
            let p = t;
            while (p && p !== el && p.nodeType === 1) {
              const cs = win.getComputedStyle(p);
              if (p.scrollHeight > p.clientHeight + 4 && /(auto|scroll)/.test(cs.overflowY)) return;
              p = p.parentElement;
            }
            e.preventDefault();
            if (!tween || !tween.isActive()) target = scrollTopOf();
            target = Math.max(0, Math.min(maxScroll(), target + e.deltaY));
            if (isWinScroll()) {
              tween = gsap.to(win, { scrollTo: { y: target, autoKill: false },
                                     duration: 0.7, ease: 'power3.out', overwrite: true });
            } else {
              tween = gsap.to(el, { scrollTop: target, duration: 0.7,
                                    ease: 'power3.out', overwrite: true });
            }
          }, { passive: false });
        }

        const scrollToTop = function () {
          const el = getScroller();
          if (isWinScroll()) win.scrollTo(0, 0);
          else el.scrollTop = 0;
        };

        if (reduce) { win.__awGsap = { refresh: function () {} }; return; }

        // ---------- Reveal saat scroll ----------
        const REVEAL = '.home-head,.hero,.flow-card,.sec-title,.sec-sub,.feature-note,' +
          '.feature-card,.team-card,.metric-card,.side-status,div[class*="st-key-step_"],' +
          '.home-footer,[data-testid="stExpander"],[data-testid="stSubheader"],' +
          '[data-testid="stPlotlyChart"],[data-testid="stDataFrame"],' +
          '[data-testid="stFileUploader"],[data-testid="stDownloadButton"],[data-testid="stAlert"]';
        const seen = new WeakSet();

        // ---------- Tilt kartu ----------
        const TILT = '.metric-card,.feature-card,.team-card,div[class*="st-key-step_"]';
        function bindTilt() {
          if (!canHover) return;
          doc.querySelectorAll(TILT).forEach(function (el) {
            if (el.dataset.tiltBound === '1') return;
            el.dataset.tiltBound = '1';
            gsap.set(el, { transformPerspective: 900 });
            const rx = gsap.quickTo(el, 'rotationX', { duration: 0.5, ease: 'power2.out' });
            const ry = gsap.quickTo(el, 'rotationY', { duration: 0.5, ease: 'power2.out' });
            let raf = 0, nx = 0, ny = 0;
            el.addEventListener('pointermove', function (ev) {
              const r = el.getBoundingClientRect();
              if (!r.width || !r.height) return;
              nx = ((ev.clientY - r.top) / r.height - 0.5) * -8;
              ny = ((ev.clientX - r.left) / r.width - 0.5) * 10;
              if (!raf) raf = win.requestAnimationFrame(function () {
                rx(nx); ry(ny); raf = 0;
              });
            });
            el.addEventListener('pointerleave', function () { rx(0); ry(0); });
          });
        }

        // ---------- Parallax logo hero ----------
        function bindParallax() {
          const logo = doc.querySelector('.hero-logo');
          if (!logo || logo.dataset.pxBound === '1') return;
          logo.dataset.pxBound = '1';
          gsap.to(logo, {
            y: '+=42', ease: 'none',
            scrollTrigger: { trigger: logo.closest('.hero') || logo, scroller: stCfg(),
                             start: 'top top', end: 'bottom top', scrub: true }
          });
        }

        function scan() {
          const all = doc.querySelectorAll(REVEAL);
          const fresh = [];
          all.forEach(function (el) {
            if (seen.has(el)) return;
            if (el.offsetHeight <= 4) return;
            if (el.closest('.metric-row')) return;
            seen.add(el);
            fresh.push(el);
          });
          if (fresh.length) {
            ST.batch(fresh, {
              scroller: stCfg(), start: 'top 92%', once: true,
              onEnter: function (batch) {
                gsap.fromTo(batch,
                  { y: 30, opacity: 0 },
                  { y: 0, opacity: 1, duration: 0.65, ease: 'power3.out',
                    stagger: 0.07, clearProps: 'transform,opacity' });
              }
            });
          }
          bindTilt();
          bindParallax();
          ST.refresh();
        }

        let scanTimer = null;
        function scheduleScan() {
          win.clearTimeout(scanTimer);
          scanTimer = win.setTimeout(scan, 90);
        }

        win.__awGsap = {
          refresh: function (newPage) {
            if (newPage && newPage !== win.__awPage) {
              win.__awPage = newPage;
              scrollToTop();
            }
            scheduleScan();
          }
        };
        win.__awPage = PAGE;
        // Halaman baru: mulai dari atas.
        scrollToTop();
        scan();
        const MO = win.MutationObserver;
        if (MO && !win.__awMO) {
          win.__awMO = new MO(scheduleScan);
          win.__awMO.observe(doc.body, { childList: true, subtree: true });
        }
      }

      function load(src, cb) {
        const key = 'data-aw-gsap';
        if (doc.querySelector('script[' + key + '="' + src + '"]')) { cb(); return; }
        const s = doc.createElement('script');
        s.src = src; s.async = false;
        s.setAttribute(key, src);
        s.onload = cb;
        doc.head.appendChild(s);
      }
      const CDN = 'https://cdnjs.cloudflare.com/ajax/libs/gsap/3.12.5/';
      load(CDN + 'gsap.min.js', function () {
        load(CDN + 'ScrollTrigger.min.js', function () {
          load(CDN + 'ScrollToPlugin.min.js', render);
        });
      });
    })();
    </script>
    """
    components_html(script.replace("__PAGE__", json.dumps(page)), height=0)


def metric_row(items):
    """items: list of (label, value, note)"""
    cards = "".join(
        f'<div class="metric-card"><div class="metric-value">{v}</div>'
        f'<div class="metric-label">{l}</div>'
        f'<div class="metric-note">{n}</div></div>'
        for l, v, n in items)
    st.markdown(f'<div class="metric-row">{cards}</div>', unsafe_allow_html=True)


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
        st.radio("Navigasi", NAV_PAGES, key="nav", label_visibility="collapsed")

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
        '<div class="hero-note">Analisis Supervised Learning untuk klasifikasi dan '
        'regresi serta Unsupervised Learning untuk klastering dalam satu workspace, '
        'tanpa kode.</div>'
        '</div>'
        '</div>',
        unsafe_allow_html=True)

    st.markdown(
        '<div class="flow-card">'
        '<div class="flow-title">Lima halaman, dari CSV hingga hasil analisis</div>'
        '<div class="flow-desc">Unggah dataset CSV di <b>Upload Data</b>, lalu latih model di '
        '<b>Supervised Learning</b> (klasifikasi/regresi) atau <b>Unsupervised Learning</b> '
        '(klastering). Atur fitur, target, dan parameter, jalankan model, lalu buka '
        '<b>Results</b> untuk melihat metrik evaluasi, visualisasi, dan mengunduh hasil '
        'dalam format CSV.</div>'
        '</div>',
        unsafe_allow_html=True)

    st.markdown('<div class="sec-title">Mulai dalam 3 langkah</div>',
                unsafe_allow_html=True)
    st.markdown('<div style="height:14px;"></div>', unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        with st.container(key="step_upload"):
            st.markdown(
                '<div class="step-eyebrow">01</div>'
                '<div class="step-head">1. Upload Data</div>'
                '<div class="step-body">Unggah dataset CSV, periksa statistik ringkas, '
                'pratinjau data, dan jelajahi distribusi kolom.</div>',
                unsafe_allow_html=True)
            if st.button("Buka Upload Data →", key="go_upload_home",
                         use_container_width=True):
                ss["redirect"] = "Upload Data"
                st.rerun()
    with c2:
        with st.container(key="step_model"):
            st.markdown(
                '<div class="step-eyebrow">02</div>'
                '<div class="step-head">2. Latih Model</div>'
                '<div class="step-body">Pilih Supervised Learning untuk klasifikasi/regresi '
                'atau Unsupervised Learning untuk klastering, atur fitur dan parameter, lalu '
                'latih model.</div>',
                unsafe_allow_html=True)
            if st.button("Supervised Learning →", key="go_sup_home",
                         use_container_width=True):
                ss["redirect"] = "Supervised Learning"
                st.rerun()
            if st.button("Unsupervised Learning →", key="go_unsup_home",
                         use_container_width=True):
                ss["redirect"] = "Unsupervised Learning"
                st.rerun()
    with c3:
        with st.container(key="step_result"):
            st.markdown(
                '<div class="step-eyebrow">03</div>'
                '<div class="step-head">3. Results</div>'
                '<div class="step-body">Tinjau metrik evaluasi, visualisasi hasil analisis, '
                'dan unduh prediksi atau label klaster dalam format CSV.</div>',
                unsafe_allow_html=True)
            if st.button("Lihat Results →", key="go_results_home",
                         use_container_width=True):
                ss["redirect"] = "Results"
                st.rerun()

    st.markdown('<div class="sec-title" style="margin-top:30px;">Fitur model</div>',
                unsafe_allow_html=True)
    st.markdown('<div class="sec-sub">Pilih tipe tugas <b>Klasifikasi</b>, <b>Regresi</b>, '
                'atau <b>Klastering</b>. Algoritma supervised memakai kolom target; '
                'klastering mencari kelompok data tanpa target.</div>',
                unsafe_allow_html=True)

    f1, f2, f3 = st.columns(3, gap="medium")
    with f1:
        st.markdown(
            '<div class="feature-card">'
            '<div class="feature-head">'
            '<div class="feature-tag">Klasifikasi</div>'
            '<div class="feature-title">Supervised Learning</div>'
            '<div class="feature-sub">Prediksi kategori dari kolom target.</div>'
            '</div>'
            '<table class="feature-table">'
            '<tr><td>SVM · Klasifikasi<span class="algo-for">Klasifikasi</span></td>'
            '<td>Mencari hyperplane terbaik yang memisahkan kelas target.</td></tr>'
            '<tr><td>Random Forest<span class="algo-for">Klasifikasi</span></td>'
            '<td>Kumpulan pohon keputusan yang stabil untuk data tabular.</td></tr>'
            '<tr><td>XGBoost<span class="algo-for">Klasifikasi</span></td>'
            '<td>Gradient boosting pohon untuk menekan kesalahan prediksi.</td></tr>'
            '</table></div>',
            unsafe_allow_html=True)
    with f2:
        st.markdown(
            '<div class="feature-card">'
            '<div class="feature-head">'
            '<div class="feature-tag">Regresi</div>'
            '<div class="feature-title">Supervised Learning</div>'
            '<div class="feature-sub">Prediksi nilai numerik dari kolom target.</div>'
            '</div>'
            '<table class="feature-table">'
            '<tr><td>SVM · Regresi<span class="algo-for">Regresi</span></td>'
            '<td>Support Vector Regression dengan toleransi galat epsilon.</td></tr>'
            '<tr><td>Random Forest<span class="algo-for">Regresi</span></td>'
            '<td>Ensemble pohon keputusan untuk memprediksi nilai kontinu.</td></tr>'
            '<tr><td>XGBoost<span class="algo-for">Regresi</span></td>'
            '<td>Gradient boosting untuk regresi dengan galat terkendali.</td></tr>'
            '</table></div>',
            unsafe_allow_html=True)
    with f3:
        st.markdown(
            '<div class="feature-card">'
            '<div class="feature-head">'
            '<div class="feature-tag">Klastering</div>'
            '<div class="feature-title">Unsupervised Learning</div>'
            '<div class="feature-sub">Temukan kelompok data tanpa kolom target.</div>'
            '</div>'
            '<table class="feature-table">'
            '<tr><td>ST-DBSCAN<span class="algo-for">Klastering Spasio-Temporal</span></td>'
            '<td>Density-based clustering untuk data koordinat ruang dan waktu.</td></tr>'
            '<tr><td>SKATER<span class="algo-for">Klastering Spasial</span></td>'
            '<td>Mengelompokkan wilayah berdasarkan atribut dan graf ketetanggaan.</td></tr>'
            '</table></div>',
            unsafe_allow_html=True)

    st.markdown(
        '<div class="feature-note"><b>Lima halaman</b> &mdash; Home, Upload Data, '
        'Supervised Learning, Unsupervised Learning, dan Results. Algoritma SVM, '
        'Random Forest, dan XGBoost dipilih di halaman <b>Supervised Learning</b>, '
        'sedangkan ST-DBSCAN dan SKATER dipilih di halaman <b>Unsupervised Learning</b>. '
        'Hasil evaluasi, visualisasi, dan unduhan CSV tersedia di halaman '
        '<b>Results</b>.</div>',
        unsafe_allow_html=True)

    st.markdown(
        '<div class="sec-head-row"><div class="sec-title">Tim pengembang</div>'
        '<div class="team-label">Peran &amp; Deskripsi</div></div>',
        unsafe_allow_html=True)
    team_cards = "".join(
        f'<div class="team-card">'
        f'<div class="team-avatar">{m["initials"]}</div>'
        f'<div class="team-name">{m["name"]}</div>'
        f'<div class="team-nim">NIM {m["nim"]}</div>'
        f'<div class="team-role">{m["role"]}</div>'
        f'<div class="team-desc">{m["desc"]}</div>'
        f'</div>'
        for m in TEAM_MEMBERS)
    st.markdown(f'<div class="team-grid">{team_cards}</div>',
                unsafe_allow_html=True)

    st.markdown(
        '<div class="reviews-sec">'
        '<div class="reviews-head">'
        '<div class="sec-title">Apa Kata Mereka?</div>'
        '<div class="reviews-sub">Cerita pengguna yang mengubah data mentah menjadi '
        'insight bersama Analytic ways.</div>'
        '</div>'
        '<div class="reviews-marquee">'
        f'<div class="reviews-track">{_review_group(REVIEWS)}'
        f'{_review_group(REVIEWS)}</div>'
        f'<div class="reviews-track reverse">{_review_group(REVIEWS[::-1])}'
        f'{_review_group(REVIEWS[::-1])}</div>'
        '</div>'
        '</div>',
        unsafe_allow_html=True)

    st.markdown(
        '<div class="home-footer"><div><b>Analytic ways</b></div>'
        '<div>Interactive Machine Learning Model Deployment</div></div>',
        unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Pelatihan model di dalam dashboard
# ---------------------------------------------------------------------------
SUPERVISED_ALGOS = {
    "Klasifikasi": ["XGBoost", "Random Forest", "SVM"],
    "Regresi": ["XGBoost", "Random Forest", "SVM"],
}
CLUSTER_ALGOS = ["ST-DBSCAN", "SKATER"]
ALGO_BY_TASK = {**SUPERVISED_ALGOS, "Klastering": CLUSTER_ALGOS}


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


def _model_class(model):
    """Nama kelas estimator asli (bukan 'Pipeline')."""
    if hasattr(model, "steps"):
        return type(model.steps[-1][1]).__name__
    return type(model).__name__


def _supervised_pipeline(task, params):
    """Pipeline SVM: imputasi + penskalaan + estimator."""
    if task == "Klasifikasi":
        est = SVC(C=params["C"], kernel=params["kernel"])
    else:
        est = SVR(C=params["C"], epsilon=params["epsilon"])
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), est)


def train_and_analyze(df, task, feats, target, algo, params, test_size=0.2):
    """Latih model di dashboard, lalu susun hasil analitiknya."""
    res = {
        "task": task, "algo": algo, "features": list(feats),
        "target": target, "n_obs": len(df), "params": dict(params),
    }

    # ----- Klastering: ST-DBSCAN & SKATER (modul hasil clone) -----
    if task == "Klastering" and algo == "ST-DBSCAN":
        r = train_stdbscan(
            df, params["lat_col"], params["lon_col"], params["time_col"],
            params["eps1"], params["eps2_hours"], params["min_pts"])
        res.update({
            "kind": "stdbscan", "metrics": r["metrics"], "out_df": r["out_df"],
            "n_obs": r["n_obs"], "n_clusters": r["n_clusters"],
            "n_noise": r["n_noise"], "noise_pct": r["noise_pct"],
            "features": [r["lat_col"], r["lon_col"], r["time_col"]],
            "lat_col": r["lat_col"], "lon_col": r["lon_col"],
            "time_col": r["time_col"], "parsed_time": r["parsed_time"],
            "model_class": "ST-DBSCAN (DBSCAN spatio-temporal)",
            "model_name": "ST-DBSCAN",
            "eval_desc": (f"Model dilatih pada {r['n_obs']:,} baris valid "
                          f"(koordinat + waktu)"),
        })
        return res

    if task == "Klastering" and algo == "SKATER":
        r = train_skater(
            df, params["lat_col"], params["lon_col"], feats,
            k=params["k"], knn=params["knn"], min_size=params["min_size"],
            geographic=params["geographic"], criterion=params["criterion"],
            id_col=params.get("id_col"), nb_col=params.get("nb_col"))
        res.update({
            "kind": "skater", "metrics": r["metrics"] or {}, "out_df": r["out"],
            "n_obs": len(r["out"]),
            "n_clusters": int(r["out"]["Cluster"].nunique()),
            "features": [r["lat"], r["lon"]] + list(r["feats"]),
            "skater": r,
            "model_class": "SKATER (Spatial Clustering)",
            "model_name": "SKATER",
            "eval_desc": (f"Model dilatih pada {len(r['out']):,} baris valid · "
                          f"k={r['k_req']} · KNN={params['knn']}"),
        })
        return res

    X_raw = df[feats].astype(float)
    y_all = df[target]
    mask = y_all.notna()
    if int(mask.sum()) < 10:
        raise ValueError("Data dengan target valid terlalu sedikit (minimal 10 baris).")

    imp_labels = list(feats)
    if algo == "XGBoost":
        bundle, results = train_xgboost(
            df=df, task=task, target=target, features=feats,
            test_size=test_size,
            n_estimators=int(params.get("n_estimators", 200)),
            max_depth=int(params.get("max_depth", 6)),
            learning_rate=float(params.get("learning_rate", 0.05)))
        model = bundle["model"]
        le = bundle["label_encoder"]
        raw_all = np.asarray(model.predict(df[feats]))
        pred_all = (le.inverse_transform(raw_all.astype(int))
                    if le is not None else raw_all)
        if task == "Klasifikasi":
            y_true_te = np.asarray(results["actual"]).astype(str)
            y_pred_te = np.asarray(results["predicted"]).astype(str)
        else:
            y_true_te = np.asarray(results["actual"], dtype=float)
            y_pred_te = np.asarray(results["predicted"], dtype=float)
        n_train = bundle.get("n_train", 0)
        n_test = bundle.get("n_test", len(y_true_te))
        imp_labels = bundle.get("feature_names") or list(feats)
        imp, coef = _extract_importance(model)
        model_class = _model_class(model)

    elif algo == "Random Forest":
        r = train_random_forest(
            df, target, feats, task,
            n_estimators=int(params.get("n_estimators", 100)),
            max_depth=params.get("max_depth"),
            test_size=test_size)
        model = r["pipeline"]
        raw_all = np.asarray(model.predict(df[feats]))
        pred_all = raw_all.astype(str) if task == "Klasifikasi" else raw_all
        rdf = r["result_df"]
        if task == "Klasifikasi":
            y_true_te = rdf["Aktual"].astype(str).to_numpy()
            y_pred_te = rdf["Prediksi"].astype(str).to_numpy()
        else:
            y_true_te = rdf["Aktual"].astype(float).to_numpy()
            y_pred_te = rdf["Prediksi"].astype(float).to_numpy()
        n_train, n_test = r["n_train"], r["n_test"]
        imp = r["importance"]["Importance"].to_numpy()
        imp_labels = [str(n).split("__", 1)[-1] for n in r["importance"]["Fitur"]]
        coef = None
        model_class = _model_class(model)

    else:  # SVM
        Xs = X_raw[mask]
        if task == "Klasifikasi":
            y_fit = y_all[mask].astype(str)
        else:
            y_fit = pd.to_numeric(y_all[mask], errors="coerce")
            ok = y_fit.notna()
            Xs, y_fit = Xs[ok], y_fit[ok]
        try:
            X_tr, X_te, y_tr, y_te = train_test_split(
                Xs, y_fit, test_size=test_size, random_state=42,
                stratify=y_fit if task == "Klasifikasi" else None)
        except ValueError:
            X_tr, X_te, y_tr, y_te = train_test_split(
                Xs, y_fit, test_size=test_size, random_state=42)
        model = _supervised_pipeline(task, params)
        model.fit(X_tr, y_tr)
        pred_te = np.asarray(model.predict(X_te))
        raw_all = np.asarray(model.predict(X_raw))
        if task == "Klasifikasi":
            pred_all = raw_all.astype(str)
            y_true_te = y_te.to_numpy().astype(str)
            y_pred_te = pred_te.astype(str)
        else:
            pred_all = raw_all
            y_true_te = y_te.to_numpy().astype(float)
            y_pred_te = pred_te.astype(float)
        n_train, n_test = len(y_tr), len(y_te)
        imp, coef = _extract_importance(model)
        model_class = _model_class(model)

    out = df.copy()
    out["Prediksi"] = pred_all
    res.update({
        "kind": "supervised", "out_df": out,
        "model_class": model_class,
        "model_name": algo,
        "eval_desc": (f"Evaluasi pada {n_test:,} baris data uji "
                      f"({int(round(test_size * 100))}%) · "
                      f"latih {n_train:,} baris"),
        "importances": imp, "coefs": coef,
        "importance_labels": imp_labels,
    })

    if task == "Klasifikasi":
        res["metrics"] = {
            "Akurasi": accuracy_score(y_true_te, y_pred_te),
            "Presisi (Macro)": precision_score(y_true_te, y_pred_te, average="macro",
                                               zero_division=0),
            "Recall (Macro)": recall_score(y_true_te, y_pred_te, average="macro",
                                           zero_division=0),
            "F1-Score (Macro)": f1_score(y_true_te, y_pred_te, average="macro",
                                         zero_division=0),
        }
        labels = sorted(set(np.unique(y_true_te)) | set(np.unique(y_pred_te)))
        res["cm"] = confusion_matrix(y_true_te, y_pred_te, labels=labels)
        res["cm_labels"] = labels
        benar = (pd.Series(np.asarray(pred_all).astype(str), index=df.index)
                 == y_all.astype(str))
        out["Benar"] = np.where(y_all.isna(), "—", np.where(benar, "Ya", "Tidak"))
    else:
        res["metrics"] = {
            "R²": r2_score(y_true_te, y_pred_te),
            "MAE": mean_absolute_error(y_true_te, y_pred_te),
            "RMSE": float(np.sqrt(mean_squared_error(y_true_te, y_pred_te))),
            "Rata-rata Aktual": float(np.mean(y_true_te)),
        }
    return res


# ---------------------------------------------------------------------------
# Halaman: Upload Data
# ---------------------------------------------------------------------------
def _dataset_required():
    """Tampilkan ajakan ke halaman Upload Data bila dataset belum diunggah."""
    ss = get_state()
    if ss["df"] is not None:
        return True
    st.info("Belum ada dataset. Unggah file CSV di halaman **Upload Data** terlebih dahulu.")
    if st.button("Buka Upload Data →", key="go_upload_empty"):
        ss["redirect"] = "Upload Data"
        st.rerun()
    return False


def page_upload():
    ss = get_state()
    st.markdown(
        '<div class="topbar"><div class="crumb">Workspace / <b>Upload Data</b></div></div>',
        unsafe_allow_html=True)
    st.markdown('<p class="section-tag">02 &middot; Dataset</p>', unsafe_allow_html=True)
    st.markdown('<h1 class="h1">Upload Data</h1>', unsafe_allow_html=True)
    st.caption("Unggah dataset CSV, tinjau statistiknya, dan periksa pratinjau data "
               "sebelum melatih model.")

    up = st.file_uploader("Seret & letakkan file CSV di sini, atau klik untuk memilih",
                          type=["csv"], key="uploader")

    if up is not None:
        try:
            df_up = load_dataset(up)
        except Exception as e:
            st.error(f"Gagal membaca file CSV: {e}")
        else:
            changed = ss["data_name"] != up.name
            ss["df"] = df_up
            ss["data_name"] = up.name
            if changed:
                # dataset baru -> hasil model lama tidak relevan lagi
                ss["results"] = None
                ss["res_supervised"] = None
                ss["res_unsupervised"] = None
                ss["model_name"] = None
                ss["model_class"] = None
                for k in [k for k in ss.keys()
                          if k.startswith("skater_res_")]:
                    ss.pop(k, None)
                # render ulang agar kartu status di sidebar ikut diperbarui
                st.rerun()

    df = ss["df"]
    if df is None:
        st.info("Unggah file CSV untuk memulai.")
        return

    st.caption(f"Dataset aktif: **{ss['data_name']}**")

    # --- kartu statistik
    n_missing = int(df.isna().sum().sum())
    n_num = int(df.select_dtypes("number").shape[1])
    metric_row([
        ("Observasi", f"{len(df):,}", "Total baris data"),
        ("Variabel", str(df.shape[1]), "Total kolom"),
        ("Nilai Hilang", str(n_missing), "Sel kosong / NaN"),
        ("Variabel Numerik", str(n_num), "Siap dimodelkan"),
    ])
    with st.expander("Pratinjau data (10 baris pertama)", expanded=True):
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
                                  plot_bgcolor="#F2E4FB", paper_bgcolor="#F2E4FB",
                                  xaxis=dict(gridcolor="#E4D3F5"),
                                  yaxis=dict(gridcolor="#E4D3F5"),
                                  title=f"Distribusi — {col_sel}")
                st.plotly_chart(fig, use_container_width=True)
            with scol:
                st.markdown("**Statistik Ringkas**")
                desc = df[col_sel].describe().round(3)
                st.dataframe(desc.reset_index().set_axis(["Statistik", "Nilai"], axis=1),
                             use_container_width=True, hide_index=True)

    st.divider()
    st.markdown('<p class="section-tag">Langkah Berikutnya</p>', unsafe_allow_html=True)
    b1, b2 = st.columns(2)
    if b1.button("Lanjut ke Supervised Learning →", key="upload_go_sup",
                 use_container_width=True):
        ss["redirect"] = "Supervised Learning"
        st.rerun()
    if b2.button("Lanjut ke Unsupervised Learning →", key="upload_go_unsup",
                 use_container_width=True):
        ss["redirect"] = "Unsupervised Learning"
        st.rerun()


# ---------------------------------------------------------------------------
# Halaman: Supervised Learning
# ---------------------------------------------------------------------------
def page_supervised():
    ss = get_state()
    st.markdown(
        '<div class="topbar"><div class="crumb">Workspace / <b>Supervised Learning</b>'
        '</div></div>', unsafe_allow_html=True)
    st.markdown('<p class="section-tag">03 &middot; Supervised Learning</p>',
                unsafe_allow_html=True)
    st.markdown('<h1 class="h1">Supervised Learning</h1>', unsafe_allow_html=True)
    st.caption("Latih model klasifikasi atau regresi dari dataset yang sudah diunggah, "
               "atur parameter, lalu evaluasi hasil prediksinya.")

    if not _dataset_required():
        return

    df = ss["df"]
    st.markdown(
        f'<div class="feature-note"><b>Dataset aktif</b> &mdash; {ss["data_name"]} '
        f'&middot; {len(df):,} baris &middot; {df.shape[1]} kolom</div>',
        unsafe_allow_html=True)

    cols = list(df.columns)
    num_cols = list(df.select_dtypes("number").columns)
    if not num_cols:
        st.error("Dataset tidak memiliki variabel numerik untuk dimodelkan.")
        return

    if ss.get("cfg_task") not in SUPERVISED_ALGOS:
        ss["cfg_task"] = "Klasifikasi"
    t1, t2 = st.columns(2)
    task = t1.selectbox("Tipe Tugas Model", list(SUPERVISED_ALGOS), key="cfg_task")
    if ss.get("cfg_algo") not in SUPERVISED_ALGOS[task]:
        ss["cfg_algo"] = SUPERVISED_ALGOS[task][0]
    algo = t2.selectbox("Algoritma", SUPERVISED_ALGOS[task], key="cfg_algo")

    if task == "Regresi":
        target_options = [c for c in cols
                          if pd.api.types.is_numeric_dtype(df[c])] or cols
        default_target = target_options[-1]
    else:
        target_options = cols
        default_target = "species" if "species" in cols else cols[-1]
    if ss.get("cfg_target") not in target_options:
        ss["cfg_target"] = (default_target if default_target in target_options
                            else target_options[0])
    target = st.selectbox(
        "Variabel Target", target_options, key="cfg_target",
        help="Kolom yang ingin diprediksi (kategori untuk klasifikasi, angka untuk regresi).")

    feat_pool = [c for c in num_cols if c != target] or num_cols
    feats = st.multiselect("Variabel Fitur (kolom numerik dataset)", feat_pool,
                           default=feat_pool,
                           help="Pilih kolom numerik sebagai input model.")

    params = {}
    with st.expander("Parameter model", expanded=True):
        p1, p2 = st.columns(2)
        if task == "Klasifikasi":
            if algo == "XGBoost":
                params["n_estimators"] = p1.slider(
                    "Jumlah pohon (n_estimators)", 50, 500, 200, 50)
                params["max_depth"] = p2.slider("Kedalaman maksimum", 2, 12, 6)
                params["learning_rate"] = p1.slider(
                    "Learning rate", 0.01, 0.5, 0.1, 0.01)
            elif algo == "Random Forest":
                params["n_estimators"] = p1.slider(
                    "Jumlah pohon", 50, 500, 200, 50)
                depth = p2.selectbox("Kedalaman maksimum",
                                     ["Tidak dibatasi", 3, 5, 10, 20])
                params["max_depth"] = (None if depth == "Tidak dibatasi"
                                       else int(depth))
            else:  # SVM
                params["C"] = p1.slider("Nilai C", 0.01, 10.0, 1.0, 0.01)
                params["kernel"] = p2.selectbox("Kernel", ["rbf", "linear", "poly"])
        else:
            if algo == "XGBoost":
                params["n_estimators"] = p1.slider(
                    "Jumlah pohon (n_estimators)", 50, 500, 200, 50)
                params["max_depth"] = p2.slider("Kedalaman maksimum", 2, 12, 6)
                params["learning_rate"] = p1.slider(
                    "Learning rate", 0.01, 0.5, 0.1, 0.01)
            elif algo == "Random Forest":
                params["n_estimators"] = p1.slider(
                    "Jumlah pohon", 50, 500, 200, 50)
                depth = p2.selectbox("Kedalaman maksimum",
                                     ["Tidak dibatasi", 3, 5, 10, 20])
                params["max_depth"] = (None if depth == "Tidak dibatasi"
                                       else int(depth))
            else:  # SVM
                params["C"] = p1.slider("Nilai C", 0.01, 10.0, 1.0, 0.01)
                params["epsilon"] = p2.slider("Epsilon (toleransi galat)",
                                              0.01, 1.0, 0.1, 0.01)

    test_size = st.slider("Proporsi data uji", 0.1, 0.4, 0.2, 0.05,
                          help="Sisanya dipakai untuk melatih model.")

    _, bcol = st.columns([3, 1])
    if bcol.button("Latih & Analisis Model", type="primary",
                   use_container_width=True, key="btn_train_supervised"):
        if not feats:
            st.warning("Pilih minimal satu variabel fitur.")
        elif len(df) < 10:
            st.warning("Dataset terlalu kecil — minimal 10 baris.")
        else:
            with st.spinner("Melatih model dan menyusun analisis..."):
                try:
                    res = train_and_analyze(df, task, feats, target, algo,
                                            params, test_size)
                except Exception as e:
                    st.error(f"Model gagal dilatih: {e}")
                else:
                    ss["results"] = res
                    ss["res_supervised"] = res
                    ss["model_name"] = res["model_name"]
                    ss["model_class"] = res["model_class"]
                    st.rerun()

    res_sup = ss.get("res_supervised")
    if res_sup is not None:
        st.markdown('<p class="section-tag">Hasil &middot; Supervised Learning</p>',
                    unsafe_allow_html=True)
        _render_result(res_sup)
        if st.button("Buka halaman Results →", key="go_results_sup"):
            ss["redirect"] = "Results"
            st.rerun()


# ---------------------------------------------------------------------------
# Halaman: Unsupervised Learning
# ---------------------------------------------------------------------------
def page_unsupervised():
    ss = get_state()
    st.markdown(
        '<div class="topbar"><div class="crumb">Workspace / <b>Unsupervised Learning</b>'
        '</div></div>', unsafe_allow_html=True)
    st.markdown('<p class="section-tag">04 &middot; Unsupervised Learning</p>',
                unsafe_allow_html=True)
    st.markdown('<h1 class="h1">Unsupervised Learning</h1>', unsafe_allow_html=True)
    st.caption("Temukan kelompok data tanpa kolom target menggunakan ST-DBSCAN atau "
               "SKATER, lalu evaluasi metrik klaster dan visualisasinya.")

    if not _dataset_required():
        return

    df = ss["df"]
    st.markdown(
        f'<div class="feature-note"><b>Dataset aktif</b> &mdash; {ss["data_name"]} '
        f'&middot; {len(df):,} baris &middot; {df.shape[1]} kolom</div>',
        unsafe_allow_html=True)

    cols = list(df.columns)
    num_cols = list(df.select_dtypes("number").columns)
    if not num_cols:
        st.error("Dataset tidak memiliki variabel numerik untuk dimodelkan.")
        return

    if ss.get("cfg_unsup_algo") not in CLUSTER_ALGOS:
        ss["cfg_unsup_algo"] = CLUSTER_ALGOS[0]
    algo = st.selectbox(
        "Algoritma Clustering", CLUSTER_ALGOS, key="cfg_unsup_algo",
        help="ST-DBSCAN untuk data spatio-temporal; SKATER untuk klastering spasial "
             "berbasis graf ketetanggaan.")
    if algo == "ST-DBSCAN":
        st.caption("ST-DBSCAN mengelompokkan titik berdasarkan kedekatan spasial "
                   "(koordinat) sekaligus kedekatan waktu (temporal), dengan deteksi noise.")
    else:
        st.caption("SKATER mengelompokkan wilayah berdasarkan atribut dan graf "
                   "ketetanggaan antartitik melalui pemotongan minimum spanning tree.")

    feats = []
    params = {}
    setup_error = None

    if algo == "ST-DBSCAN":
        # --- Pemilihan fitur spatio-temporal ---
        time_cols = detect_time_columns(df)
        if len(num_cols) < 2:
            setup_error = ("ST-DBSCAN membutuhkan minimal 2 kolom numerik "
                           "(koordinat) dan 1 kolom waktu.")
            st.warning(setup_error)
        elif not time_cols:
            setup_error = ("Tidak ditemukan kolom tanggal/waktu (temporal) yang valid "
                           "pada dataset ini.")
            st.warning(setup_error)
        else:
            st.markdown("**Pemilihan Fitur Spatio-Temporal**")
            lat_default = next((c for c in num_cols if any(
                k in c.lower() for k in ["lat", "lintang"])), num_cols[0])
            lon_candidates = [c for c in num_cols if c != lat_default] or num_cols
            lon_default = next((c for c in lon_candidates if any(
                k in c.lower() for k in ["lon", "lng", "bujur"])), lon_candidates[0])
            c1, c2, c3 = st.columns(3)
            lat_col = c1.selectbox("Koordinat Y (Latitude)", num_cols,
                                   index=num_cols.index(lat_default),
                                   key="cfg_stdb_lat")
            lon_candidates = [c for c in num_cols if c != lat_col] or num_cols
            lon_idx = (lon_candidates.index(lon_default)
                       if lon_default in lon_candidates else 0)
            lon_col = c2.selectbox("Koordinat X (Longitude)", lon_candidates,
                                   index=lon_idx, key="cfg_stdb_lon")
            time_col = c3.selectbox("Variabel Waktu (Temporal)", time_cols,
                                    key="cfg_stdb_time")
            if lat_col == lon_col:
                setup_error = "Kolom Latitude dan Longitude tidak boleh sama."
                st.error(setup_error)
            else:
                s_eps1, s_eps2 = suggest_stdbscan_params(df, lat_col, lon_col, time_col)
                with st.expander("Parameter model", expanded=True):
                    p1, p2, p3 = st.columns(3)
                    params["eps1"] = p1.number_input(
                        "Spatial Epsilon (ε1 - Radius Jarak)", min_value=0.0001,
                        value=float(s_eps1), format="%.4f", key="cfg_stdb_eps1")
                    params["eps2_hours"] = p2.number_input(
                        "Temporal Epsilon (ε2 - Dalam Jam)", min_value=0.01,
                        value=float(s_eps2), format="%.2f", key="cfg_stdb_eps2")
                    params["min_pts"] = p3.slider(
                        "MinPts (Minimum Titik Inti)", 2, 50, 5,
                        key="cfg_stdb_minpts")
                params.update(lat_col=lat_col, lon_col=lon_col, time_col=time_col)
                feats = [lat_col, lon_col, time_col]

    elif algo == "SKATER":
        # --- Pemilihan koordinat & atribut spasial ---
        if len(num_cols) < 3:
            setup_error = ("SKATER butuh minimal 3 kolom numerik (latitude, longitude, "
                           "dan minimal 1 atribut).")
            st.warning(setup_error)
        else:
            st.markdown("**Pemilihan Koordinat & Atribut Spasial**")
            lat_default = next((c for c in num_cols if any(
                k in c.lower() for k in ["lat", "lintang"])), num_cols[0])
            lon_candidates = [c for c in num_cols if c != lat_default] or num_cols
            lon_default = next((c for c in lon_candidates if any(
                k in c.lower() for k in ["lon", "lng", "bujur"])), lon_candidates[0])
            c1, c2 = st.columns(2)
            lat_col = c1.selectbox("Koordinat Y (Latitude)", num_cols,
                                   index=num_cols.index(lat_default),
                                   key="cfg_sk_lat")
            lon_candidates = [c for c in num_cols if c != lat_col] or num_cols
            lon_idx = (lon_candidates.index(lon_default)
                       if lon_default in lon_candidates else 0)
            lon_col = c2.selectbox("Koordinat X (Longitude)", lon_candidates,
                                   index=lon_idx, key="cfg_sk_lon")
            attr_opts = [c for c in num_cols if c not in (lat_col, lon_col)]
            if not attr_opts:
                setup_error = ("Tidak ada atribut numerik selain koordinat "
                               "untuk SKATER.")
                st.warning(setup_error)
            else:
                default_attrs = [c for c in default_skater_attributes(
                    df, lat_col, lon_col) if c in attr_opts]
                if not default_attrs:
                    default_attrs = attr_opts[:min(3, len(attr_opts))]
                feats = st.multiselect(
                    "Atribut yang dikelompokkan (jangan pilih kolom ID)", attr_opts,
                    default=default_attrs, key="cfg_sk_feats")
                with st.expander("Parameter model", expanded=True):
                    p1, p2, p3 = st.columns(3)
                    params["k"] = p1.number_input("Jumlah klaster (k)", 2, 20, 4,
                                                  key="cfg_sk_k")
                    params["knn"] = p2.number_input(
                        "Jumlah tetangga graf (KNN)", 2, 20, 5, key="cfg_sk_knn",
                        help="Makin besar, graf makin rapat dan jarang terpecah.")
                    params["min_size"] = p3.number_input(
                        "Ukuran minimum klaster", 1, 100, 1, key="cfg_sk_minsize",
                        help="1 = SKATER murni; naikkan untuk mencegah klaster "
                             "berisi 1-2 titik.")
                    p4, p5 = st.columns(2)
                    params["geographic"] = p4.checkbox(
                        "Koordinat dalam derajat (pakai jarak haversine)", value=True,
                        key="cfg_sk_geo",
                        help="Matikan jika koordinat berupa meter / UTM / x-y biasa.")
                    crit_label = p5.selectbox(
                        "Kriteria pemotongan edge",
                        ["SSD: jumlah kuadrat simpangan (Assuncao et al., 2006)",
                         "Jarak ke centroid, tanpa kuadrat (setara skater() di R)"],
                        key="cfg_sk_crit")
                    params["criterion"] = ("ssd" if crit_label.startswith("SSD")
                                           else "dist")
                    src = st.radio(
                        "Sumber hubungan ketetanggaan",
                        ["Dibentuk otomatis dari koordinat (KNN)",
                         "Dari kolom daftar tetangga di CSV"],
                        horizontal=True, key="cfg_sk_src")
                    if src.startswith("Dari kolom"):
                        n1, n2 = st.columns(2)
                        params["id_col"] = n1.selectbox(
                            "Kolom ID wilayah", list(df.columns), key="cfg_sk_id")
                        nb_opts = [c for c in df.columns if c != params["id_col"]]
                        params["nb_col"] = n2.selectbox(
                            "Kolom daftar tetangga (ID dipisah ;)", nb_opts,
                            key="cfg_sk_nb")
                params.update(lat_col=lat_col, lon_col=lon_col)

    _, bcol = st.columns([3, 1])
    if bcol.button("Latih & Analisis Model", type="primary",
                   use_container_width=True, key="btn_train_unsup"):
        if setup_error:
            st.warning(setup_error)
        elif not feats:
            st.warning("Pilih minimal satu fitur/atribut.")
        elif len(df) < 10:
            st.warning("Dataset terlalu kecil — minimal 10 baris.")
        else:
            with st.spinner("Melatih model dan menyusun analisis..."):
                try:
                    res = train_and_analyze(df, "Klastering", feats, None, algo,
                                            params, 0.2)
                except Exception as e:
                    st.error(f"Model gagal dilatih: {e}")
                else:
                    ss["results"] = res
                    ss["res_unsupervised"] = res
                    ss["model_name"] = res["model_name"]
                    ss["model_class"] = res["model_class"]
                    st.rerun()

    res_unsup = ss.get("res_unsupervised")
    if res_unsup is not None:
        st.markdown('<p class="section-tag">Hasil &middot; Unsupervised Learning</p>',
                    unsafe_allow_html=True)
        _render_result(res_unsup)
        if st.button("Buka halaman Results →", key="go_results_unsup"):
            ss["redirect"] = "Results"
            st.rerun()


# ---------------------------------------------------------------------------
# Halaman: Results
# ---------------------------------------------------------------------------
def _render_result(res):
    if res.get("kind") == "stdbscan":
        _render_stdbscan(res)
    elif res.get("kind") == "skater":
        _render_skater(res)
    else:
        _render_supervised(res)


def page_results():
    ss = get_state()
    st.markdown(
        '<div class="topbar"><div class="crumb">Workspace / <b>Results</b></div></div>',
        unsafe_allow_html=True)
    st.markdown('<p class="section-tag">05 &middot; Results</p>', unsafe_allow_html=True)
    st.markdown('<h1 class="h1">Results</h1>', unsafe_allow_html=True)
    st.caption("Hasil analisis dan evaluasi model: metrik, tabel, visualisasi, "
               "dan unduhan CSV prediksi atau keanggotaan klaster.")

    sup = ss.get("res_supervised")
    unsup = ss.get("res_unsupervised")
    if sup is None and unsup is None:
        # Kompatibilitas jika sesi lama masih menyimpan 'results'
        legacy = ss.get("results")
        if legacy is not None:
            _render_result(legacy)
            return
        st.warning("Belum ada hasil analisis. Latih model di halaman **Supervised "
                   "Learning** atau **Unsupervised Learning** terlebih dahulu.")
        c1, c2 = st.columns(2)
        if c1.button("Buka Supervised Learning →", key="res_go_sup",
                     use_container_width=True):
            ss["redirect"] = "Supervised Learning"
            st.rerun()
        if c2.button("Buka Unsupervised Learning →", key="res_go_unsup",
                     use_container_width=True):
            ss["redirect"] = "Unsupervised Learning"
            st.rerun()
        return

    if sup is not None and unsup is not None:
        tab_sup, tab_unsup = st.tabs(
            ["Supervised Learning", "Unsupervised Learning"])
        with tab_sup:
            _render_result(sup)
        with tab_unsup:
            _render_result(unsup)
    elif sup is not None:
        st.markdown('<p class="section-tag">Supervised Learning</p>',
                    unsafe_allow_html=True)
        _render_result(sup)
    else:
        st.markdown('<p class="section-tag">Unsupervised Learning</p>',
                    unsafe_allow_html=True)
        _render_result(unsup)


def _render_stdbscan(res):
    st.subheader("Analisis Klasterisasi — ST-DBSCAN")
    st.caption(f"Model: {res['model_class']} · Koordinat: {res['lat_col']}, "
               f"{res['lon_col']} · Waktu: {res['time_col']} · {res['eval_desc']}")
    m = res["metrics"]
    sil = f"{m['Silhouette Score']:.3f}" if "Silhouette Score" in m else "N/A"
    db = f"{m['Davies-Bouldin']:.3f}" if "Davies-Bouldin" in m else "N/A"
    metric_row([
        ("Jumlah Klaster", str(res["n_clusters"]), "Klaster non-noise"),
        ("Titik Noise", f"{res['n_noise']} ({res['noise_pct']:.1f}%)",
         "Titik di luar area padat"),
        ("Silhouette Score", sil, "Dihitung tanpa noise; makin dekat 1 makin baik"),
        ("Davies-Bouldin", db, "Dihitung tanpa noise; makin kecil makin baik"),
    ])
    if not m:
        st.info("Metrik validasi internal membutuhkan minimal 2 klaster non-noise.")

    out = res["out_df"]
    tab_map, tab_time = st.tabs(
        ["Sebaran Spasial (Koordinat)", "Distribusi Temporal (Waktu)"])
    with tab_map:
        fig = px.scatter(
            out, x=res["lon_col"], y=res["lat_col"], color="Cluster_Label",
            hover_data=[res["time_col"]], color_discrete_sequence=CLUSTER_COLORS,
            title="Peta Sebaran Klaster Spasial")
        fig.update_traces(marker=dict(size=8, opacity=0.85,
                                      line=dict(width=1, color="#FFFFFF")))
        fig.update_layout(height=460, plot_bgcolor="#F2E4FB", paper_bgcolor="#F2E4FB",
                          legend=dict(orientation="h", y=1.08, x=0),
                          margin=dict(l=10, r=10, t=50, b=10),
                          xaxis=dict(gridcolor="#E4D3F5", zerolinecolor="#D2B5EC"),
                          yaxis=dict(gridcolor="#E4D3F5", zerolinecolor="#D2B5EC"))
        st.plotly_chart(fig, use_container_width=True)
    with tab_time:
        tdf = out.copy()
        tdf["_parsed_time"] = pd.to_datetime(res["parsed_time"])
        fig_time = px.scatter(
            tdf, x="_parsed_time", y="Cluster_Label", color="Cluster_Label",
            color_discrete_sequence=CLUSTER_COLORS,
            labels={"_parsed_time": res["time_col"]},
            title="Kemunculan Klaster Berdasarkan Waktu")
        fig_time.update_layout(height=430, plot_bgcolor="#F2E4FB",
                               paper_bgcolor="#F2E4FB",
                               legend=dict(orientation="h", y=1.1, x=0),
                               margin=dict(l=10, r=10, t=50, b=10),
                               xaxis=dict(gridcolor="#E4D3F5"),
                               yaxis=dict(gridcolor="#E4D3F5"))
        st.plotly_chart(fig_time, use_container_width=True)

    st.divider()
    st.markdown("**Data Hasil Klasterisasi**")
    csv_buf = io.StringIO()
    out.to_csv(csv_buf, index=False)
    d1, d2 = st.columns([3, 1])
    d2.download_button("Unduh CSV Hasil", csv_buf.getvalue(),
                       "hasil_stdbscan.csv", "text/csv", use_container_width=True,
                       key="dl_stdbscan")
    st.dataframe(out, use_container_width=True, height=320)


def _render_skater(res):
    sk = res["skater"]
    out = res["out_df"]
    met = sk.get("metrics") or {}
    st.subheader("Analisis Klasterisasi — SKATER")
    st.caption(f"Model: {res['model_class']} · Koordinat: {sk['lat']}, {sk['lon']} · "
               f"Atribut: {', '.join(sk['feats'])} · {res['eval_desc']}")
    if sk.get("dropped"):
        st.caption(f"{sk['dropped']} baris dengan missing value dikeluarkan dari analisis.")
    if sk.get("n_bridge"):
        st.warning(f"Graf tetangga sempat terpecah. {sk['n_bridge']} tepi penghubung "
                   "ditambahkan otomatis. Naikkan nilai KNN untuk mengurangi hal ini.")
    if res["n_clusters"] < sk.get("k_req", 0):
        st.warning(f"Hanya terbentuk {res['n_clusters']} dari {sk['k_req']} klaster "
                   "karena batas ukuran minimum klaster.")
    sil = f"{met['Silhouette Score']:.4f}" if "Silhouette Score" in met else "N/A"
    db = f"{met['Davies-Bouldin Index']:.4f}" if "Davies-Bouldin Index" in met else "N/A"
    metric_row([
        ("Jumlah Klaster", str(res["n_clusters"]), "Klaster terbentuk"),
        ("Observasi", f"{res['n_obs']:,}", "Baris dianalisis"),
        ("Silhouette Score", sil, "Makin tinggi makin baik"),
        ("Davies-Bouldin", db, "Makin rendah makin baik"),
    ])
    if met:
        st.caption(f"Calinski-Harabasz: {met['Calinski-Harabasz']:.2f}. SKATER tidak "
                   "punya noise; semua titik masuk klaster.")

    tab_map, tab_k, tab_prof = st.tabs(
        ["Peta Sebaran Klaster", "Memilih Jumlah Klaster (k)", "Profil Klaster"])
    with tab_map:
        show_mst = st.checkbox("Tampilkan graf MST (garis penghubung)", value=False,
                               key="skater_res_show_mst")
        c1, c2 = st.columns(2)
        style_name = c1.selectbox(
            "Gaya peta dasar", ["OpenStreetMap", "Terang (Carto)", "Gelap (Carto)"],
            key="skater_res_style")
        point_size = c2.slider("Ukuran titik", 4, 20, 9, key="skater_res_size")
        fig = skater_map_figure(sk, style_name, point_size, show_mst)
        st.plotly_chart(fig, use_container_width=True)
    with tab_k:
        if sk.get("sil_k") is not None:
            st.write("Silhouette tiap jumlah klaster hasil pemotongan bertahap "
                     "(k terbaik = puncak tertinggi):")
            st.line_chart(sk["sil_k"])
        else:
            st.info("Belum cukup klaster untuk dihitung.")
    with tab_prof:
        st.markdown("**Rata-rata atribut tiap klaster (nilai asli)**")
        st.dataframe(sk["profile"], use_container_width=True)
        long = (sk["profile"].drop(columns="Jumlah").reset_index()
                .melt("Cluster", var_name="Atribut", value_name="Rata-rata"))
        long["Cluster"] = long["Cluster"].astype(str)
        fig_bar = px.bar(long, x="Atribut", y="Rata-rata", color="Cluster",
                         barmode="group", color_discrete_sequence=CLUSTER_COLORS)
        fig_bar.update_layout(height=390, plot_bgcolor="#F2E4FB",
                              paper_bgcolor="#F2E4FB",
                              margin=dict(l=10, r=10, t=20, b=10),
                              xaxis=dict(gridcolor="#E4D3F5"),
                              yaxis=dict(gridcolor="#E4D3F5"))
        st.plotly_chart(fig_bar, use_container_width=True)

    st.divider()
    st.markdown("**Data Hasil Klasterisasi**")
    csv_buf = io.StringIO()
    out.to_csv(csv_buf, index=False)
    d1, d2 = st.columns([3, 1])
    d2.download_button("Unduh CSV Hasil", csv_buf.getvalue(),
                       "hasil_skater.csv", "text/csv", use_container_width=True,
                       key="dl_skater")
    st.dataframe(out, use_container_width=True, height=320)


def _render_supervised(res):
    task = res["task"]
    st.subheader(f"Evaluasi Model — {res['model_name']} ({task})")
    st.caption(f"Model: {res['model_class']} · Target: {res['target']} · "
               f"Fitur: {', '.join(res['features'])} · {res['eval_desc']}")

    m = res["metrics"]
    if task == "Klasifikasi":
        metric_row([
            ("Akurasi", f"{m['Akurasi']*100:.1f}%", "Data uji"),
            ("Presisi (Macro)", f"{m['Presisi (Macro)']:.3f}", "Rata-rata semua kelas"),
            ("Recall (Macro)", f"{m['Recall (Macro)']:.3f}", "Rata-rata semua kelas"),
            ("F1-Score (Macro)", f"{m['F1-Score (Macro)']:.3f}", "Harmonik presisi-recall"),
        ])
        left, right = st.columns([2, 2])
        with left:
            st.markdown("**Confusion Matrix**")
            fig = px.imshow(res["cm"], text_auto=True, aspect="auto",
                            x=res["cm_labels"], y=res["cm_labels"],
                            color_continuous_scale=[[0,"#BA8FCC"],[1,"#BA8FCC"]],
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
                       "hasil_prediksi.csv", "text/csv", use_container_width=True,
                       key="dl_pred")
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
    labels = res.get("importance_labels") or res["features"]
    if len(labels) != len(vals):
        labels = (res["features"] if len(res["features"]) == len(vals)
                  else [f"Fitur {i + 1}" for i in range(len(vals))])
    imp_df = (pd.DataFrame({"Fitur": labels, title: np.asarray(vals)})
              .sort_values(title))
    fig = px.bar(imp_df, x=title, y="Fitur", orientation="h",
                 color_discrete_sequence=[C_MID])
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=20, b=10),
                      plot_bgcolor="#F2E4FB", paper_bgcolor="#F2E4FB",
                      xaxis=dict(gridcolor="#E4D3F5"),
                      yaxis=dict(gridcolor="#E4D3F5"))
    st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ss = get_state()
    # Terapkan navigasi terprogram SEBELUM widget radio dibuat
    if ss.get("redirect"):
        target = ss.pop("redirect")
        if target in NAV_PAGES:
            ss["nav"] = target
    if ss.get("nav") not in NAV_PAGES:
        ss["nav"] = "Home"
    inject_css()
    render_sidebar()
    page = st.session_state.get("nav", "Home")
    if page == "Home":
        page_home()
    elif page == "Upload Data":
        page_upload()
    elif page == "Supervised Learning":
        page_supervised()
    elif page == "Unsupervised Learning":
        page_unsupervised()
    else:
        page_results()
    _gsap_js(page)


if __name__ == "__main__":
    main()
