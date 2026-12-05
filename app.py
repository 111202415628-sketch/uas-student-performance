"""
app.py
======
Aplikasi web interaktif UAS Data Mining / Machine Learning:
Klasifikasi Kelulusan Siswa menggunakan Random Forest dan Decision Tree.

Jalankan setelah model_uas.pkl tersedia:
    streamlit run app.py
"""

from __future__ import annotations

import html
import textwrap
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ---------------------------------------------------------------------------
# Konfigurasi halaman
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
BUNDLE_PATH = BASE_DIR / "model_uas.pkl"
TARGET = "Status_Kelulusan"

st.set_page_config(
    page_title="Klasifikasi Kelulusan Siswa | Random Forest vs Decision Tree",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Palet warna yang dipakai konsisten di seluruh aplikasi.
NAVY = "#0C2B45"
INK = "#172B3A"
MUTED = "#667085"
LINE = "#E4EAF1"
SURFACE = "#FFFFFF"
BACKGROUND = "#F7F9FC"
TEAL = "#0F766E"
TEAL_DARK = "#0B5F58"
GREEN = "#157F5F"
GREEN_DARK = "#0B5E46"
RED = "#B42318"
RED_DARK = "#8F1D14"
AMBER = "#B7791F"
BLUE = "#2563EB"

MODEL_COLORS = {
    "Random Forest": TEAL,
    "Decision Tree": AMBER,
}

GROUP_COLORS = {
    "Demografis": BLUE,
    "Keluarga": "#7C5CBF",
    "Kebiasaan Belajar & Sekolah": TEAL,
}

GROUP_DESCRIPTIONS = {
    "Demografis": (
        "Karakteristik latar belakang siswa, seperti jenis kelamin, usia, "
        "dan wilayah tempat tinggal."
    ),
    "Keluarga": (
        "Pendidikan orang tua, struktur keluarga, dukungan belajar, dan "
        "kualitas hubungan keluarga."
    ),
    "Kebiasaan Belajar & Sekolah": (
        "Kebiasaan belajar, absensi, riwayat kegagalan, dukungan sekolah, "
        "dan rencana pendidikan."
    ),
}

GROUP_INTERPRETATIONS = {
    "Kebiasaan Belajar & Sekolah": (
        "Kelompok ini paling banyak dimanfaatkan model untuk membedakan siswa "
        "yang lulus dan berisiko tidak lulus. Riwayat akademik, kehadiran, dan "
        "cara siswa mengelola waktu belajar tampak lebih informatif daripada "
        "latar belakang demografis."
    ),
    "Keluarga": (
        "Latar belakang keluarga, terutama pendidikan orang tua serta dukungan "
        "belajar di rumah, memberi kontribusi besar pada model. Temuan ini "
        "menunjukkan pentingnya lingkungan belajar keluarga, bukan semata-mata "
        "faktor demografis siswa."
    ),
    "Demografis": (
        "Faktor demografis mendominasi model ini. Namun, jenis kelamin, usia, "
        "dan wilayah tempat tinggal umumnya merupakan karakteristik yang tidak "
        "dapat diubah; implikasi kebijakannya perlu dibaca dengan hati-hati."
    ),
}

MENU_OVERVIEW = "Overview & Dataset"
MENU_COMPARISON = "Perbandingan Algoritma"
MENU_IMPORTANCE = "Faktor Berpengaruh"
MENU_PREDICTION = "Simulasi Prediksi"
MENU_OPTIONS = [
    MENU_OVERVIEW,
    MENU_COMPARISON,
    MENU_IMPORTANCE,
    MENU_PREDICTION,
]

# Pilihan input pada formulir prediksi. Nilai internal mengikuti dataset UCI.
SEX_OPTIONS = {"Perempuan": "F", "Laki-laki": "M"}
ADDRESS_OPTIONS = {"Perkotaan": "U", "Pedesaan": "R"}
FAMSIZE_OPTIONS = {"Kecil (≤ 3 anggota)": "LE3", "Besar (> 3 anggota)": "GT3"}
PSTATUS_OPTIONS = {
    "Tinggal bersama orang tua": "T",
    "Orang tua berpisah / tidak tinggal bersama": "A",
}
YES_NO_OPTIONS = {"Ya": "yes", "Tidak": "no"}

EDUCATION_OPTIONS = {
    "Tidak bersekolah": 0,
    "SD / sederajat": 1,
    "SMP / sederajat": 2,
    "SMA / SMK / sederajat": 3,
    "Perguruan tinggi": 4,
}
FAMREL_OPTIONS = {
    "Sangat buruk": 1,
    "Buruk": 2,
    "Cukup": 3,
    "Baik": 4,
    "Sangat baik": 5,
}
STUDYTIME_OPTIONS = {
    "Kurang dari 2 jam per minggu": 1,
    "2–5 jam per minggu": 2,
    "5–10 jam per minggu": 3,
    "Lebih dari 10 jam per minggu": 4,
}
FAILURES_OPTIONS = {
    "Tidak pernah": 0,
    "1 kali": 1,
    "2 kali": 2,
    "3 kali atau lebih": 3,
}
GOOUT_OPTIONS = {
    "Sangat jarang": 1,
    "Jarang": 2,
    "Cukup sering": 3,
    "Sering": 4,
    "Sangat sering": 5,
}

STUDYTIME_LABELS = {
    1: "Kurang dari 2 jam",
    2: "2–5 jam",
    3: "5–10 jam",
    4: "Lebih dari 10 jam",
}
STUDYTIME_ORDER = list(STUDYTIME_LABELS.values())
EDUCATION_SHORT = {
    0: "Tidak bersekolah",
    1: "SD",
    2: "SMP",
    3: "SMA/SMK",
    4: "Perguruan tinggi",
}

VALUE_LABELS = {
    "sex": {"F": "Perempuan", "M": "Laki-laki"},
    "address": {"U": "Perkotaan", "R": "Pedesaan"},
    "famsize": {"LE3": "Kecil (≤3)", "GT3": "Besar (>3)"},
    "Pstatus": {"T": "Bersama orang tua", "A": "Terpisah"},
    "famsup": {"yes": "Ya", "no": "Tidak"},
    "schoolsup": {"yes": "Ya", "no": "Tidak"},
    "higher": {"yes": "Ya", "no": "Tidak"},
    "internet": {"yes": "Ya", "no": "Tidak"},
    "studytime": STUDYTIME_LABELS,
    "Medu": EDUCATION_SHORT,
    "Fedu": EDUCATION_SHORT,
    "famrel": {
        1: "Sangat buruk",
        2: "Buruk",
        3: "Cukup",
        4: "Baik",
        5: "Sangat baik",
    },
    "goout": {
        1: "Sangat jarang",
        2: "Jarang",
        3: "Cukup sering",
        4: "Sering",
        5: "Sangat sering",
    },
    "failures": {
        0: "Tidak pernah",
        1: "1 kali",
        2: "2 kali",
        3: "3 kali atau lebih",
    },
    TARGET: {0: "Tidak Lulus", 1: "Lulus"},
}

METRIC_ROWS = [
    ("Akurasi", "accuracy"),
    ("Presisi", "precision"),
    ("Recall", "recall"),
    ("F1-Score", "f1_score"),
]

PLOTLY_CONFIG = {
    "displayModeBar": False,
    "responsive": True,
}

CSS = """
<style>
    :root {
        --navy: #0C2B45;
        --ink: #172B3A;
        --muted: #667085;
        --line: #E4EAF1;
        --surface: #FFFFFF;
        --background: #F7F9FC;
        --teal: #0F766E;
        --green: #157F5F;
        --red: #B42318;
    }

    html, body, [class*="css"] {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto,
            "Helvetica Neue", Arial, sans-serif;
    }

    .stApp {
        background: var(--background);
        color: var(--ink);
    }

    /* Toolbar tetap ditampilkan agar tombol buka/tutup sidebar selalu
       bisa diakses. Elemen yang tidak perlu (Deploy, menu, status) disembunyikan. */
    [data-testid="stAppDeployButton"],
    [data-testid="stMainMenuButton"],
    [data-testid="stStatusWidget"],
    [data-testid="stDecoration"],
    #MainMenu,
    footer {
        display: none !important;
    }

    /* Tombol panah untuk membuka sidebar dibuat jelas terlihat. */
    [data-testid="stExpandSidebarButton"] {
        background: #FFFFFF !important;
        border: 1px solid var(--line) !important;
        border-radius: 9px !important;
        color: var(--ink) !important;
        box-shadow: 0 2px 10px rgba(15, 42, 61, 0.10) !important;
        margin: 0.55rem 0 0 0.55rem !important;
    }

    [data-testid="stExpandSidebarButton"]:hover {
        background: #F2F8F6 !important;
        border-color: var(--teal) !important;
        color: var(--teal) !important;
    }

    .block-container {
        max-width: 1320px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    h1, h2, h3, h4 {
        color: var(--ink);
        letter-spacing: -0.02em;
    }

    a {
        color: var(--teal);
    }

    [data-testid="stSidebar"] {
        background: #FFFFFF;
        border-right: 1px solid var(--line);
    }

    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.5rem;
    }

    [data-testid="stCaptionContainer"] p {
        color: var(--muted);
        font-size: 0.82rem;
        line-height: 1.55;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid var(--line);
        border-radius: 12px;
        overflow: hidden;
    }

    [data-testid="stForm"] {
        background: #FFFFFF;
        border: 1px solid var(--line);
        border-radius: 16px;
        padding: 1.35rem 1.45rem 1.5rem;
        box-shadow: 0 8px 24px rgba(15, 42, 61, 0.04);
    }

    div[data-testid="stFormSubmitButton"] button {
        background: var(--teal) !important;
        border-color: var(--teal) !important;
        color: white !important;
        font-weight: 700;
        border-radius: 10px;
        padding: 0.65rem 1rem;
    }

    div[data-testid="stFormSubmitButton"] button:hover {
        background: #0B5F58 !important;
        border-color: #0B5F58 !important;
        color: white !important;
    }

    .sidebar-brand {
        display: flex;
        align-items: center;
        gap: 0.75rem;
        padding: 0.2rem 0 1.1rem;
    }

    .brand-mark {
        width: 42px;
        height: 42px;
        border-radius: 11px;
        background: var(--navy);
        color: #FFFFFF;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 800;
        font-size: 0.8rem;
        letter-spacing: 0.04em;
        flex: 0 0 42px;
    }

    .brand-kicker {
        color: var(--teal);
        font-size: 0.65rem;
        font-weight: 800;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        margin-bottom: 0.15rem;
    }

    .brand-title {
        color: var(--ink);
        font-size: 0.97rem;
        font-weight: 750;
        line-height: 1.2;
    }

    .sidebar-section-label {
        color: #98A2B3;
        font-size: 0.65rem;
        font-weight: 800;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        margin: 0.15rem 0 0.45rem;
    }

    .sidebar-info {
        background: #F8FAFC;
        border: 1px solid var(--line);
        border-radius: 12px;
        padding: 0.85rem 0.9rem;
        margin: 0.45rem 0 0.8rem;
    }

    .sidebar-info-row {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        gap: 0.8rem;
        padding: 0.27rem 0;
        font-size: 0.78rem;
    }

    .sidebar-info-row span {
        color: var(--muted);
    }

    .sidebar-info-row strong {
        color: var(--ink);
        text-align: right;
        font-weight: 700;
    }

    .hero {
        position: relative;
        overflow: hidden;
        padding: 2.2rem 2.35rem 2rem;
        border-radius: 20px;
        background: linear-gradient(135deg, #0A253C 0%, #103A4B 58%, #0E574F 100%);
        color: #FFFFFF;
        box-shadow: 0 14px 36px rgba(12, 43, 69, 0.16);
        margin-bottom: 1.3rem;
    }

    .hero::after {
        content: "";
        position: absolute;
        width: 310px;
        height: 310px;
        right: -95px;
        top: -145px;
        border-radius: 50%;
        border: 1px solid rgba(255, 255, 255, 0.10);
        box-shadow: 0 0 0 54px rgba(255, 255, 255, 0.025);
    }

    .hero-kicker {
        position: relative;
        z-index: 1;
        color: #91D8CC;
        font-size: 0.7rem;
        font-weight: 800;
        letter-spacing: 0.16em;
        text-transform: uppercase;
        margin-bottom: 0.75rem;
    }

    .hero h1 {
        position: relative;
        z-index: 1;
        color: #FFFFFF;
        font-size: clamp(1.55rem, 2.35vw, 2.15rem);
        line-height: 1.25;
        margin: 0;
        max-width: 1030px;
        font-weight: 750;
    }

    .hero-description {
        position: relative;
        z-index: 1;
        color: #C7D8E2;
        font-size: 0.98rem;
        line-height: 1.65;
        max-width: 950px;
        margin: 0.85rem 0 0;
    }

    .hero-tags {
        position: relative;
        z-index: 1;
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin-top: 1.25rem;
    }

    .hero-tag {
        display: inline-flex;
        align-items: center;
        padding: 0.33rem 0.65rem;
        border-radius: 999px;
        background: rgba(255, 255, 255, 0.09);
        border: 1px solid rgba(255, 255, 255, 0.14);
        color: #E9F3F6;
        font-size: 0.72rem;
        font-weight: 600;
    }

    .stats-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.85rem;
        margin: 1rem 0 1.55rem;
    }

    .stat-card {
        background: #FFFFFF;
        border: 1px solid var(--line);
        border-radius: 14px;
        padding: 1rem 1.05rem 0.95rem;
        box-shadow: 0 4px 14px rgba(15, 42, 61, 0.035);
    }

    .stat-label {
        color: var(--muted);
        font-size: 0.7rem;
        font-weight: 750;
        letter-spacing: 0.055em;
        text-transform: uppercase;
        line-height: 1.4;
    }

    .stat-value {
        color: var(--ink);
        font-size: 1.75rem;
        font-weight: 750;
        line-height: 1.15;
        margin: 0.42rem 0 0.15rem;
        letter-spacing: -0.03em;
    }

    .stat-value.success { color: var(--green); }
    .stat-value.danger { color: var(--red); }
    .stat-value.info { color: var(--teal); }

    .stat-help {
        color: var(--muted);
        font-size: 0.74rem;
        line-height: 1.45;
    }

    .section-heading {
        margin: 1.5rem 0 0.85rem;
    }

    .section-kicker {
        color: var(--teal);
        font-size: 0.67rem;
        font-weight: 800;
        letter-spacing: 0.13em;
        text-transform: uppercase;
        margin-bottom: 0.28rem;
    }

    .section-heading h2 {
        margin: 0;
        font-size: 1.35rem;
        line-height: 1.3;
        font-weight: 750;
    }

    .section-heading p {
        color: var(--muted);
        font-size: 0.88rem;
        line-height: 1.6;
        margin: 0.35rem 0 0;
        max-width: 960px;
    }

    .panel {
        height: 100%;
        background: #FFFFFF;
        border: 1px solid var(--line);
        border-radius: 16px;
        padding: 1.25rem 1.3rem;
        box-shadow: 0 5px 18px rgba(15, 42, 61, 0.035);
    }

    .panel-kicker {
        color: var(--teal);
        font-size: 0.65rem;
        font-weight: 800;
        letter-spacing: 0.13em;
        text-transform: uppercase;
        margin-bottom: 0.35rem;
    }

    .panel h3 {
        margin: 0 0 0.55rem;
        font-size: 1.08rem;
        font-weight: 750;
    }

    .panel p {
        color: #475467;
        font-size: 0.85rem;
        line-height: 1.65;
        margin: 0.4rem 0;
    }

    .panel .small-note {
        color: var(--muted);
        font-size: 0.75rem;
        line-height: 1.55;
        margin-top: 0.8rem;
        padding-top: 0.75rem;
        border-top: 1px solid #EEF2F6;
    }

    .dataset-facts {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin: 0.8rem 0;
    }

    .fact-pill {
        background: #F2F7F6;
        color: #245C54;
        border: 1px solid #D7EAE6;
        border-radius: 999px;
        padding: 0.27rem 0.55rem;
        font-size: 0.7rem;
        font-weight: 650;
    }

    .citation {
        color: #475467;
        font-size: 0.79rem;
        line-height: 1.6;
        border-left: 3px solid #D7EAE6;
        padding-left: 0.7rem;
        margin: 0.8rem 0;
    }

    .source-links {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin-top: 0.8rem;
    }

    .source-link {
        display: inline-block;
        border: 1px solid #D5E5E2;
        background: #F7FBFA;
        color: var(--teal) !important;
        border-radius: 8px;
        padding: 0.36rem 0.58rem;
        font-size: 0.73rem;
        font-weight: 700;
        text-decoration: none !important;
    }

    .source-link:hover {
        background: #EDF7F4;
        border-color: #A9D4CB;
    }

    .target-rule {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 0.5rem;
        margin: 0.75rem 0;
    }

    .target-chip {
        border-radius: 10px;
        padding: 0.65rem 0.75rem;
        font-size: 0.75rem;
        line-height: 1.5;
    }

    .target-chip strong {
        display: block;
        font-size: 0.82rem;
        margin-bottom: 0.1rem;
    }

    .target-chip.pass {
        background: #F0F9F5;
        border: 1px solid #CFE9DE;
        color: #145C43;
    }

    .target-chip.fail {
        background: #FFF5F3;
        border: 1px solid #F2D5D0;
        color: #8F2D21;
    }

    .mini-stats {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 0.5rem;
        margin: 0.8rem 0 0.2rem;
    }

    .mini-stat {
        background: #F8FAFC;
        border: 1px solid #EDF1F5;
        border-radius: 9px;
        padding: 0.55rem 0.6rem;
    }

    .mini-stat strong {
        display: block;
        color: var(--ink);
        font-size: 0.92rem;
        line-height: 1.25;
    }

    .mini-stat span {
        color: var(--muted);
        font-size: 0.67rem;
        line-height: 1.3;
    }

    .chip-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.4rem;
        margin: 0.55rem 0 0.2rem;
    }

    .factor-chip {
        border: 1px solid var(--line);
        background: #FAFCFE;
        border-radius: 999px;
        color: #475467;
        font-size: 0.69rem;
        font-weight: 600;
        padding: 0.25rem 0.55rem;
    }

    .chart-card {
        background: #FFFFFF;
        border: 1px solid var(--line);
        border-radius: 16px;
        padding: 1rem 1.05rem 0.7rem;
        box-shadow: 0 5px 18px rgba(15, 42, 61, 0.03);
    }

    .chart-title {
        color: var(--ink);
        font-size: 0.94rem;
        font-weight: 750;
        margin: 0 0 0.1rem;
    }

    .chart-subtitle {
        color: var(--muted);
        font-size: 0.75rem;
        line-height: 1.5;
        margin: 0 0 0.25rem;
    }

    .metric-table-wrap {
        background: #FFFFFF;
        border: 1px solid var(--line);
        border-radius: 14px;
        overflow: hidden;
        box-shadow: 0 5px 18px rgba(15, 42, 61, 0.03);
    }

    .metric-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.82rem;
    }

    .metric-table th {
        background: #F8FAFC;
        color: #475467;
        text-align: left;
        font-size: 0.67rem;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        padding: 0.7rem 0.75rem;
        border-bottom: 1px solid var(--line);
        white-space: nowrap;
    }

    .metric-table td {
        color: #344054;
        padding: 0.7rem 0.75rem;
        border-bottom: 1px solid #F0F3F7;
        white-space: nowrap;
    }

    .metric-table tr:last-child td { border-bottom: none; }
    .metric-table td:first-child { font-weight: 650; color: var(--ink); }
    .metric-table td.best { color: var(--teal); font-weight: 800; background: #F5FBFA; }
    .metric-table td.diff { color: var(--muted); font-size: 0.76rem; }

    .subheading {
        color: var(--ink);
        font-size: 0.92rem;
        font-weight: 750;
        margin: 0.15rem 0 0.5rem;
    }

    .conclusion-box {
        background: linear-gradient(135deg, #F2FAF7 0%, #F8FCFB 100%);
        border: 1px solid #CEE8DF;
        border-left: 5px solid var(--teal);
        border-radius: 14px;
        padding: 1.05rem 1.2rem 0.95rem;
        margin-top: 1.15rem;
    }

    .conclusion-label {
        color: var(--teal);
        font-size: 0.66rem;
        font-weight: 850;
        letter-spacing: 0.13em;
        text-transform: uppercase;
        margin-bottom: 0.34rem;
    }

    .conclusion-box h3 {
        margin: 0 0 0.4rem;
        font-size: 1.04rem;
        font-weight: 750;
    }

    .conclusion-box p {
        color: #475467;
        font-size: 0.84rem;
        line-height: 1.65;
        margin: 0.3rem 0;
    }

    .conclusion-note {
        color: var(--muted) !important;
        font-size: 0.74rem !important;
        border-top: 1px solid #DCEEE7;
        padding-top: 0.55rem;
        margin-top: 0.65rem !important;
    }

    .cm-heading {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.5rem;
        margin: 0.25rem 0 0.35rem;
    }

    .cm-heading strong {
        color: var(--ink);
        font-size: 0.94rem;
    }

    .cm-badge {
        border-radius: 999px;
        background: #F2F7F6;
        border: 1px solid #D7EAE6;
        color: #31695E;
        font-size: 0.68rem;
        font-weight: 700;
        padding: 0.2rem 0.48rem;
    }

    .cm-caption {
        color: var(--muted);
        font-size: 0.72rem;
        line-height: 1.5;
        margin-top: 0.15rem;
    }

    .group-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.8rem;
        margin: 0.45rem 0 1.2rem;
    }

    .group-card {
        background: #FFFFFF;
        border: 1px solid var(--line);
        border-top: 4px solid var(--group-color, #98A2B3);
        border-radius: 14px;
        padding: 1rem 1.05rem 0.9rem;
        box-shadow: 0 4px 14px rgba(15, 42, 61, 0.03);
    }

    .group-card.dominant {
        box-shadow: 0 7px 20px rgba(15, 118, 110, 0.09);
    }

    .group-name {
        color: #475467;
        font-size: 0.73rem;
        font-weight: 750;
        letter-spacing: 0.02em;
        line-height: 1.4;
    }

    .group-value {
        color: var(--ink);
        font-size: 1.65rem;
        font-weight: 750;
        line-height: 1.2;
        margin: 0.3rem 0 0.15rem;
        letter-spacing: -0.03em;
    }

    .group-desc {
        color: var(--muted);
        font-size: 0.71rem;
        line-height: 1.45;
    }

    .dominant-label {
        display: inline-block;
        margin-top: 0.5rem;
        border-radius: 999px;
        background: #EAF6F3;
        color: #24665B;
        font-size: 0.64rem;
        font-weight: 750;
        letter-spacing: 0.03em;
        padding: 0.2rem 0.45rem;
    }

    .insight-card {
        background: #FFFFFF;
        border: 1px solid var(--line);
        border-radius: 16px;
        padding: 1.25rem 1.3rem;
        box-shadow: 0 5px 18px rgba(15, 42, 61, 0.035);
        height: 100%;
    }

    .insight-card h3 {
        margin: 0.15rem 0 0.55rem;
        font-size: 1.08rem;
        line-height: 1.4;
    }

    .insight-card p {
        color: #475467;
        font-size: 0.83rem;
        line-height: 1.65;
        margin: 0.35rem 0;
    }

    .insight-list {
        border-top: 1px solid #EEF2F6;
        border-bottom: 1px solid #EEF2F6;
        margin: 0.8rem 0;
        padding: 0.45rem 0;
    }

    .insight-row {
        display: flex;
        justify-content: space-between;
        gap: 0.75rem;
        padding: 0.32rem 0;
        font-size: 0.78rem;
    }

    .insight-row span { color: var(--muted); }
    .insight-row strong {
        color: var(--ink);
        text-align: right;
        font-weight: 700;
    }

    .insight-subhead {
        color: #98A2B3;
        font-size: 0.63rem;
        font-weight: 800;
        letter-spacing: 0.09em;
        text-transform: uppercase;
        margin: 0.55rem 0 0.15rem;
    }

    .top-feature-row {
        display: grid;
        grid-template-columns: 18px minmax(0, 1fr) auto;
        gap: 0.45rem;
        align-items: center;
        padding: 0.24rem 0;
        font-size: 0.78rem;
    }

    .top-feature-rank {
        width: 18px;
        height: 18px;
        border-radius: 50%;
        background: #F2F8F6;
        color: var(--teal);
        font-size: 0.62rem;
        font-weight: 800;
        display: flex;
        align-items: center;
        justify-content: center;
    }

    .top-feature-name {
        color: var(--ink);
        line-height: 1.35;
    }

    .top-feature-value {
        color: var(--teal);
        font-weight: 750;
        white-space: nowrap;
    }

    .caution-note {
        color: var(--muted) !important;
        font-size: 0.71rem !important;
        line-height: 1.55 !important;
        border-top: 1px solid #EEF2F6;
        padding-top: 0.7rem;
        margin-top: 0.8rem !important;
    }

    .form-intro {
        color: var(--muted);
        font-size: 0.84rem;
        line-height: 1.6;
        margin: 0 0 0.9rem;
    }

    .form-section-label {
        color: var(--teal);
        font-size: 0.67rem;
        font-weight: 800;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        margin: 0.2rem 0 0.35rem;
    }

    .soft-divider {
        border: 0;
        border-top: 1px solid #EEF2F6;
        margin: 0.85rem 0;
    }

    .prediction-card {
        background: #FFFFFF;
        border: 1px solid var(--line);
        border-top: 5px solid #98A2B3;
        border-radius: 16px;
        padding: 1.15rem 1.2rem 1.2rem;
        box-shadow: 0 8px 24px rgba(15, 42, 61, 0.055);
        min-height: 205px;
    }

    .prediction-card.pass {
        border-top-color: var(--green);
        background: linear-gradient(180deg, #FBFFFD 0%, #FFFFFF 55%);
    }

    .prediction-card.fail {
        border-top-color: var(--red);
        background: linear-gradient(180deg, #FFFAF9 0%, #FFFFFF 55%);
    }

    .prediction-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 0.6rem;
    }

    .prediction-model {
        color: var(--ink);
        font-size: 0.78rem;
        font-weight: 800;
        letter-spacing: 0.04em;
        text-transform: uppercase;
    }

    .prediction-badge {
        border-radius: 999px;
        font-size: 0.67rem;
        font-weight: 800;
        padding: 0.25rem 0.55rem;
        border: 1px solid transparent;
    }

    .prediction-card.pass .prediction-badge {
        background: #EAF7F1;
        border-color: #CBEADB;
        color: #126347;
    }

    .prediction-card.fail .prediction-badge {
        background: #FFF0ED;
        border-color: #F4D1CA;
        color: #9A2C20;
    }

    .prediction-main {
        display: flex;
        align-items: baseline;
        gap: 0.5rem;
        flex-wrap: wrap;
        margin: 0.8rem 0 0.55rem;
    }

    .prediction-prob {
        color: var(--ink);
        font-size: 2.05rem;
        line-height: 1;
        font-weight: 800;
        letter-spacing: -0.04em;
    }

    .prediction-card.pass .prediction-prob { color: var(--green-dark, #0B5E46); }
    .prediction-card.fail .prediction-prob { color: #8F1D14; }

    .prediction-label {
        color: var(--muted);
        font-size: 0.74rem;
        line-height: 1.35;
    }

    .prob-track {
        display: flex;
        height: 9px;
        overflow: hidden;
        background: #EDF1F5;
        border-radius: 999px;
        margin: 0.9rem 0 0.45rem;
    }

    .prob-pass { background: var(--green); }
    .prob-fail { background: #D6453A; }

    .prob-legend {
        display: flex;
        justify-content: space-between;
        gap: 0.7rem;
        color: var(--muted);
        font-size: 0.69rem;
        line-height: 1.45;
    }

    .prob-legend b { color: var(--ink); }

    .notice {
        border: 1px solid var(--line);
        border-radius: 12px;
        padding: 0.75rem 0.85rem;
        font-size: 0.8rem;
        line-height: 1.55;
        margin-top: 0.95rem;
    }

    .notice.success {
        background: #F2FAF7;
        border-color: #CCE8DE;
        color: #285F52;
    }

    .notice.warning {
        background: #FFFAF0;
        border-color: #F1E1BE;
        color: #7A5414;
    }

    .result-note {
        color: var(--muted);
        font-size: 0.73rem;
        line-height: 1.55;
        margin-top: 0.8rem;
    }

    .app-footer {
        display: flex;
        justify-content: space-between;
        gap: 1rem;
        flex-wrap: wrap;
        border-top: 1px solid var(--line);
        margin-top: 2rem;
        padding-top: 0.9rem;
        color: #98A2B3;
        font-size: 0.71rem;
        line-height: 1.5;
    }

    @media (max-width: 1100px) {
        .stats-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }

    @media (max-width: 900px) {
        .block-container { padding-left: 1rem; padding-right: 1rem; }
        .hero { padding: 1.6rem 1.35rem; border-radius: 16px; }
        .group-grid { grid-template-columns: 1fr; }
        .target-rule { grid-template-columns: 1fr; }
        .prediction-card { min-height: auto; }
    }

    @media (max-width: 640px) {
        .stats-grid { grid-template-columns: 1fr; }
        .mini-stats { grid-template-columns: 1fr; }
        .metric-table { font-size: 0.75rem; }
        .metric-table th, .metric-table td { padding: 0.55rem 0.5rem; }
    }
</style>
"""

st.markdown(CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Helper umum
# ---------------------------------------------------------------------------
def show_html(markup: str) -> None:
    """Render HTML yang dirapikan agar tidak dianggap blok kode Markdown."""
    st.markdown(textwrap.dedent(markup).strip(), unsafe_allow_html=True)


def format_pct(value: float, digits: int = 1) -> str:
    return f"{value * 100:.{digits}f}%"


def format_indonesian_date(value: str) -> str:
    try:
        parsed = datetime.fromisoformat(value)
        months = [
            "Januari", "Februari", "Maret", "April", "Mei", "Juni",
            "Juli", "Agustus", "September", "Oktober", "November", "Desember",
        ]
        return f"{parsed.day} {months[parsed.month - 1]} {parsed.year}"
    except (TypeError, ValueError):
        return "-"


def best_model_by_accuracy(metrics: dict[str, dict[str, Any]]) -> str:
    return max(metrics, key=lambda model_name: metrics[model_name]["accuracy"])


def validate_bundle(bundle: Any) -> dict[str, Any]:
    required_keys = {
        "dataset",
        "training",
        "models",
        "metrics",
        "feature_importance",
        "group_importance",
        "clean_data",
    }
    if not isinstance(bundle, dict):
        raise TypeError("Isi file model_uas.pkl bukan dictionary bundle.")
    missing = required_keys.difference(bundle.keys())
    if missing:
        raise KeyError("Bundle tidak lengkap. Kunci hilang: " + ", ".join(sorted(missing)))
    return bundle


@st.cache_resource(show_spinner=False)
def load_bundle(bundle_path: str) -> dict[str, Any]:
    return validate_bundle(joblib.load(bundle_path))


def apply_figure_style(fig: go.Figure, height: int = 340) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=14, t=16, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family='-apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif',
            color="#344054",
            size=12,
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            x=0,
            xanchor="left",
            font=dict(size=11),
            bgcolor="rgba(0,0,0,0)",
        ),
        hoverlabel=dict(
            bgcolor=NAVY,
            bordercolor=NAVY,
            font=dict(color="#FFFFFF", size=12),
        ),
    )
    fig.update_xaxes(
        showline=True,
        linecolor="#DDE5EC",
        tickcolor="#DDE5EC",
        ticks="outside",
        tickfont=dict(color="#667085", size=11),
        title_font=dict(color="#667085", size=11),
        automargin=True,
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="#EDF2F6",
        zeroline=False,
        tickfont=dict(color="#667085", size=11),
        title_font=dict(color="#667085", size=11),
        automargin=True,
    )
    return fig


def render_hero(
    kicker: str,
    title: str,
    description: str,
    tags: list[str] | None = None,
) -> None:
    tags_html = ""
    if tags:
        tags_html = '<div class="hero-tags">' + "".join(
            f'<span class="hero-tag">{html.escape(tag)}</span>' for tag in tags
        ) + "</div>"

    show_html(
        f"""
        <div class="hero">
            <div class="hero-kicker">{html.escape(kicker)}</div>
            <h1>{html.escape(title)}</h1>
            <p class="hero-description">{html.escape(description)}</p>
            {tags_html}
        </div>
        """
    )


def render_section(kicker: str, title: str, description: str = "") -> None:
    description_html = f"<p>{html.escape(description)}</p>" if description else ""
    show_html(
        f"""
        <div class="section-heading">
            <div class="section-kicker">{html.escape(kicker)}</div>
            <h2>{html.escape(title)}</h2>
            {description_html}
        </div>
        """
    )


def render_sidebar_brand() -> None:
    st.sidebar.markdown(
        textwrap.dedent(
            """
            <div class="sidebar-brand">
                <div class="brand-mark">DM</div>
                <div>
                    <div class="brand-kicker">UAS · Data Mining</div>
                    <div class="brand-title">Student Performance</div>
                </div>
            </div>
            """
        ).strip(),
        unsafe_allow_html=True,
    )


def render_sidebar(bundle: dict[str, Any]) -> str:
    render_sidebar_brand()
    st.sidebar.markdown(
        '<div class="sidebar-section-label">Navigasi</div>',
        unsafe_allow_html=True,
    )
    menu = st.sidebar.radio(
        "Navigasi",
        MENU_OPTIONS,
        label_visibility="collapsed",
        key="main_navigation",
    )

    dataset = bundle["dataset"]
    winner = best_model_by_accuracy(bundle["metrics"])
    trained_date = format_indonesian_date(bundle.get("trained_at", ""))

    st.sidebar.markdown(
        textwrap.dedent(
            f"""
            <div class="sidebar-section-label" style="margin-top:0.9rem;">Ringkasan</div>
            <div class="sidebar-info">
                <div class="sidebar-info-row"><span>Total data</span><strong>{dataset['n_samples']} siswa</strong></div>
                <div class="sidebar-info-row"><span>Fitur prediktor</span><strong>{dataset['n_features']} fitur</strong></div>
                <div class="sidebar-info-row"><span>Model terbaik</span><strong>{html.escape(winner)}</strong></div>
                <div class="sidebar-info-row"><span>Akurasi uji</span><strong>{format_pct(bundle['metrics'][winner]['accuracy'])}</strong></div>
            </div>
            """
        ).strip(),
        unsafe_allow_html=True,
    )

    st.sidebar.markdown('<hr class="soft-divider">', unsafe_allow_html=True)
    st.sidebar.caption("Random Forest vs Decision Tree")
    st.sidebar.caption("Sumber data: UCI Machine Learning Repository")
    if trained_date != "-":
        st.sidebar.caption(f"Model dilatih pada {trained_date}")
    st.sidebar.caption(
        "Tips: bila menu ini tertutup, klik ikon panah di kiri atas halaman."
    )
    return menu


def render_footer() -> None:
    show_html(
        """
        <div class="app-footer">
            <span>UAS Data Mining / Machine Learning · Student Performance (UCI)</span>
            <span>Hasil simulasi bersifat edukatif dan bukan keputusan akademik resmi.</span>
        </div>
        """
    )


def render_stat_cards(bundle: dict[str, Any]) -> None:
    dataset = bundle["dataset"]
    class_counts = dataset["class_counts"]
    class_pct = dataset["class_percentages"]
    pass_count = int(class_counts.get(1, 0))
    fail_count = int(class_counts.get(0, 0))
    pass_pct = float(class_pct.get(1, 0.0))
    fail_pct = float(class_pct.get(0, 0.0))

    show_html(
        f"""
        <div class="stats-grid">
            <div class="stat-card">
                <div class="stat-label">Total Data Siswa</div>
                <div class="stat-value info">{dataset['n_samples']}</div>
                <div class="stat-help">Siswa pada dataset student-mat</div>
            </div>
            <div class="stat-card">
                <div class="stat-label">Fitur Digunakan</div>
                <div class="stat-value info">{dataset['n_features']}</div>
                <div class="stat-help">Tanpa G1, G2, dan G3</div>
            </div>
            <div class="stat-card">
                <div class="stat-label">Siswa Lulus</div>
                <div class="stat-value success">{format_pct(pass_pct)}</div>
                <div class="stat-help">{pass_count} siswa · G3 ≥ 10</div>
            </div>
            <div class="stat-card">
                <div class="stat-label">Berisiko Tidak Lulus</div>
                <div class="stat-value danger">{format_pct(fail_pct)}</div>
                <div class="stat-help">{fail_count} siswa · G3 &lt; 10</div>
            </div>
        </div>
        """
    )


def build_graduation_figure(clean_data: pd.DataFrame) -> go.Figure:
    counts = clean_data[TARGET].value_counts()
    fail_count = int(counts.get(0, 0))
    pass_count = int(counts.get(1, 0))
    total = max(fail_count + pass_count, 1)
    y_max = max(fail_count, pass_count)

    fig = go.Figure(
        go.Bar(
            x=["Tidak Lulus", "Lulus"],
            y=[fail_count, pass_count],
            marker=dict(color=[RED, GREEN], line=dict(width=0)),
            text=[
                f"{fail_count} siswa<br>{fail_count / total:.1%}",
                f"{pass_count} siswa<br>{pass_count / total:.1%}",
            ],
            textposition="outside",
            textfont=dict(size=12, color=INK),
            cliponaxis=False,
            width=[0.5, 0.5],
            customdata=[fail_count / total, pass_count / total],
            hovertemplate=(
                "<b>%{x}</b><br>%{y} siswa"
                "<br>Proporsi: %{customdata:.1%}<extra></extra>"
            ),
        )
    )
    tick_step = 50 if y_max >= 200 else (25 if y_max >= 100 else 10)
    fig.update_layout(bargap=0.45, showlegend=False)
    fig.update_xaxes(title=None, showgrid=False)
    fig.update_yaxes(
        title="Jumlah siswa",
        range=[0, y_max * 1.24],
        dtick=tick_step,
    )
    return apply_figure_style(fig, height=350)


def build_studytime_figure(clean_data: pd.DataFrame) -> go.Figure:
    working = clean_data[[TARGET, "studytime"]].copy()
    working["Waktu belajar"] = working["studytime"].map(STUDYTIME_LABELS)
    working["Waktu belajar"] = pd.Categorical(
        working["Waktu belajar"], categories=STUDYTIME_ORDER, ordered=True
    )

    counts = pd.crosstab(working["Waktu belajar"], working[TARGET])
    counts = counts.reindex(STUDYTIME_ORDER, fill_value=0)
    for label in (0, 1):
        if label not in counts.columns:
            counts[label] = 0

    totals = counts.sum(axis=1).replace(0, 1)
    percentages = counts.div(totals, axis=0) * 100

    fig = go.Figure()
    for target_value, name, color in [
        (0, "Tidak Lulus", RED),
        (1, "Lulus", GREEN),
    ]:
        fig.add_trace(
            go.Bar(
                x=STUDYTIME_ORDER,
                y=percentages[target_value].tolist(),
                name=name,
                marker=dict(color=color, line=dict(width=0)),
                text=[f"{value:.0f}%" for value in percentages[target_value]],
                textposition="outside",
                textfont=dict(size=10, color="#475467"),
                cliponaxis=False,
                customdata=counts[target_value].tolist(),
                hovertemplate=(
                    f"<b>{name}</b><br>Waktu belajar: %{{x}}"
                    "<br>Proporsi: %{y:.1f}%<br>Jumlah: %{customdata} siswa"
                    "<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        barmode="group",
        bargap=0.3,
        bargroupgap=0.08,
        legend=dict(title=None),
    )
    fig.update_xaxes(title="Waktu belajar mingguan", showgrid=False)
    fig.update_yaxes(
        title="Proporsi dalam kelompok",
        range=[0, 112],
        ticksuffix="%",
        tickvals=[0, 25, 50, 75, 100],
        ticktext=["0%", "25%", "50%", "75%", "100%"],
    )
    return apply_figure_style(fig, height=350)


def render_dataset_table(bundle: dict[str, Any]) -> None:
    clean_data = bundle["clean_data"]
    labels = bundle["dataset"]["feature_labels"]

    preview = clean_data.copy()
    for column, mapping in VALUE_LABELS.items():
        if column in preview.columns:
            preview[column] = preview[column].map(mapping).fillna(preview[column])

    preview = preview.rename(
        columns={
            **labels,
            "G3": "Nilai Akhir (G3)",
            TARGET: "Status Kelulusan",
        }
    )
    preview.insert(0, "No.", range(1, len(preview) + 1))

    st.dataframe(
        preview.head(15),
        hide_index=True,
        height=390,
        width="stretch",
    )
    st.caption(
        "Menampilkan 15 baris pertama. Nilai kategorikal ditampilkan dalam label "
        "Indonesia agar mudah dibaca; G1 dan G2 tidak ditampilkan karena tidak "
        "digunakan sebagai fitur prediktor."
    )


# ---------------------------------------------------------------------------
# Menu 1: Overview & Dataset
# ---------------------------------------------------------------------------
def render_overview(bundle: dict[str, Any]) -> None:
    dataset = bundle["dataset"]
    training = bundle["training"]
    feature_groups = dataset["feature_groups"]
    group_counts: dict[str, int] = {}
    for group in dataset["group_order"]:
        group_counts[group] = sum(
            1 for feature, feature_group in feature_groups.items() if feature_group == group
        )

    citation = html.escape(dataset["citation"])
    source_label = dataset["source"]
    if len(source_label) > 110:
        source_label = source_label[:107] + "..."
    source_label = html.escape(source_label)

    chip_html = "".join(
        f'<span class="factor-chip">{html.escape(group)} · {count}</span>'
        for group, count in group_counts.items()
    )

    render_hero(
        kicker="UAS Data Mining / Machine Learning",
        title=(
            "Klasifikasi Kelulusan Siswa Berdasarkan Faktor Demografis, Keluarga, "
            "dan Kebiasaan Belajar Menggunakan Random Forest"
        ),
        description=(
            "Perbandingan dengan algoritma Decision Tree pada dataset Student "
            "Performance. Model memprediksi status kelulusan tanpa menggunakan "
            "nilai ujian sebelumnya (G1, G2, dan G3)."
        ),
        tags=[
            "UCI ML Repository",
            f"{dataset['n_samples']} siswa",
            f"{dataset['n_features']} fitur prediktor",
            "Random Forest vs Decision Tree",
        ],
    )

    render_stat_cards(bundle)

    render_section(
        "Latar penelitian",
        "Sumber Data & Protokol",
        "Dataset, definisi target, dan alur pemodelan yang digunakan pada penelitian.",
    )

    left, right = st.columns([1.02, 1.18], gap="large")
    with left:
        show_html(
            f"""
            <div class="panel">
                <div class="panel-kicker">Referensi dataset resmi</div>
                <h3>Student Performance · student-mat.csv</h3>
                <p>
                    Data hasil survei siswa sekolah menengah di Portugal yang
                    dipublikasikan pada UCI Machine Learning Repository. Penelitian
                    ini menggunakan subset mata pelajaran matematika.
                </p>
                <div class="dataset-facts">
                    <span class="fact-pill">{dataset['n_samples']} siswa</span>
                    <span class="fact-pill">33 atribut asli</span>
                    <span class="fact-pill">{dataset['n_features']} fitur model</span>
                    <span class="fact-pill">Tanpa missing value</span>
                </div>
                <p class="citation">{citation}</p>
                <div class="source-links">
                    <a class="source-link" href="{html.escape(dataset['uci_url'])}"
                       target="_blank" rel="noopener">Halaman UCI ↗</a>
                    <a class="source-link" href="{html.escape(dataset['doi'])}"
                       target="_blank" rel="noopener">DOI dataset ↗</a>
                </div>
                <p class="small-note">
                    Dimuat melalui: {source_label}.
                    Dataset asli memiliki 33 atribut; hanya 16 atribut yang dipilih
                    sesuai fokus penelitian.
                </p>
            </div>
            """
        )

    with right:
        show_html(
            f"""
            <div class="panel">
                <div class="panel-kicker">Desain penelitian</div>
                <h3>Target biner & fitur prediktor</h3>
                <div class="target-rule">
                    <div class="target-chip pass">
                        <strong>Lulus (1)</strong>
                        Nilai akhir G3 ≥ 10
                    </div>
                    <div class="target-chip fail">
                        <strong>Tidak Lulus (0)</strong>
                        Nilai akhir G3 &lt; 10
                    </div>
                </div>
                <p>
                    <strong>Fitur (16):</strong> faktor demografis, keluarga, serta
                    kebiasaan belajar dan sekolah. Nilai G1, G2, dan G3 tidak
                    dimasukkan ke dalam X.
                </p>
                <div class="chip-row">{chip_html}</div>
                <div class="mini-stats">
                    <div class="mini-stat">
                        <strong>80 : 20</strong>
                        <span>{training['train_samples']} train · {training['test_samples']} test</span>
                    </div>
                    <div class="mini-stat">
                        <strong>5-fold CV</strong>
                        <span>Stratified cross-validation</span>
                    </div>
                    <div class="mini-stat">
                        <strong>2 model</strong>
                        <span>Random Forest & Decision Tree</span>
                    </div>
                </div>
                <p class="small-note">
                    Preprocessing memakai <em>OneHotEncoder</em> untuk fitur
                    kategorikal di dalam Pipeline. Fitur numerik/ordinal diteruskan
                    langsung karena model berbasis pohon tidak memerlukan scaling.
                </p>
            </div>
            """
        )

    render_section(
        "Eksplorasi data",
        "Gambaran Kelulusan dan Kebiasaan Belajar",
        "Dua visualisasi awal untuk membaca distribusi target dan pola waktu belajar.",
    )

    chart_left, chart_right = st.columns(2, gap="large")
    with chart_left:
        with st.container(border=True):
            st.markdown(
                '<div class="chart-title">Distribusi Status Kelulusan</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="chart-subtitle">Proporsi siswa berdasarkan ambang G3 ≥ 10.</div>',
                unsafe_allow_html=True,
            )
            fig_distribution = build_graduation_figure(bundle["clean_data"])
            st.plotly_chart(
                fig_distribution,
                width="stretch",
                config=PLOTLY_CONFIG,
                theme=None,
            )
            st.caption(
                "Target sedikit tidak seimbang (mayoritas Lulus). Oleh karena itu, "
                "evaluasi tidak hanya melihat akurasi tetapi juga precision, recall, "
                "F1-score, dan confusion matrix."
            )

    with chart_right:
        with st.container(border=True):
            st.markdown(
                '<div class="chart-title">Waktu Belajar vs Kelulusan</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="chart-subtitle">Proporsi Lulus dan Tidak Lulus pada setiap kelompok waktu belajar.</div>',
                unsafe_allow_html=True,
            )
            fig_studytime = build_studytime_figure(bundle["clean_data"])
            st.plotly_chart(
                fig_studytime,
                width="stretch",
                config=PLOTLY_CONFIG,
                theme=None,
            )
            st.caption(
                "Persentase dihitung di dalam masing-masing kelompok waktu belajar, "
                "bukan terhadap seluruh sampel."
            )

    render_section(
        "Cuplikan data",
        "Tabel Data yang Digunakan",
        "Menampilkan 15 baris pertama dari data bersih dengan label yang mudah dibaca.",
    )
    with st.container(border=True):
        render_dataset_table(bundle)


# ---------------------------------------------------------------------------
# Menu 2: Perbandingan Algoritma
# ---------------------------------------------------------------------------
def build_metrics_table_html(bundle: dict[str, Any]) -> str:
    metrics = bundle["metrics"]
    rf = metrics["Random Forest"]
    dt = metrics["Decision Tree"]

    rows_html = ""
    for label, key in METRIC_ROWS:
        rf_value = float(rf[key])
        dt_value = float(dt[key])
        best_value = max(rf_value, dt_value)
        rf_class = "best" if rf_value == best_value else ""
        dt_class = "best" if dt_value == best_value else ""
        rows_html += (
            "<tr>"
            f"<td>{label}</td>"
            f'<td class="{rf_class}">{rf_value:.1%}</td>'
            f'<td class="{dt_class}">{dt_value:.1%}</td>'
            "</tr>"
        )

    return textwrap.dedent(
        f"""
        <div class="metric-table-wrap">
            <table class="metric-table">
                <thead>
                    <tr>
                        <th>Metrik</th>
                        <th>Random Forest</th>
                        <th>Decision Tree</th>
                    </tr>
                </thead>
                <tbody>{rows_html}</tbody>
            </table>
        </div>
        """
    ).strip()


def build_metric_comparison_figure(bundle: dict[str, Any]) -> go.Figure:
    metrics = bundle["metrics"]
    labels = [label for label, _ in METRIC_ROWS]
    fig = go.Figure()

    for model_name in ["Random Forest", "Decision Tree"]:
        values = [metrics[model_name][key] for _, key in METRIC_ROWS]
        fig.add_trace(
            go.Bar(
                x=labels,
                y=values,
                name=model_name,
                marker=dict(color=MODEL_COLORS[model_name], line=dict(width=0)),
                text=[f"{value:.1%}" for value in values],
                textposition="outside",
                textfont=dict(size=11, color="#344054"),
                cliponaxis=False,
                hovertemplate=(
                    f"<b>{model_name}</b><br>%{{x}}: %{{y:.1%}}<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        barmode="group",
        bargap=0.3,
        bargroupgap=0.08,
        legend=dict(title=None),
    )
    fig.update_xaxes(title=None, showgrid=False)
    fig.update_yaxes(
        title="Skor evaluasi",
        range=[0, 1.16],
        tickvals=[0, 0.25, 0.5, 0.75, 1.0],
        ticktext=["0%", "25%", "50%", "75%", "100%"],
    )
    return apply_figure_style(fig, height=360)


def build_confusion_figure(
    confusion_matrix: list[list[int]],
    accent_color: str,
    light_color: str,
) -> go.Figure:
    text_values = [[str(value) for value in row] for row in confusion_matrix]
    fig = go.Figure(
        go.Heatmap(
            z=confusion_matrix,
            x=["Tidak Lulus", "Lulus"],
            y=["Tidak Lulus", "Lulus"],
            text=text_values,
            texttemplate="%{text}",
            textfont=dict(size=23, color=INK),
            colorscale=[[0, light_color], [1, accent_color]],
            showscale=False,
            xgap=5,
            ygap=5,
            hovertemplate=(
                "Aktual: %{y}<br>Prediksi: %{x}<br>Jumlah: %{z}"
                "<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        height=320,
        margin=dict(l=12, r=12, t=24, b=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family='-apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif',
            color="#475467",
            size=12,
        ),
    )
    fig.update_xaxes(
        title="Prediksi",
        showgrid=False,
        showline=False,
        automargin=True,
        tickfont=dict(size=11, color="#475467"),
        title_font=dict(size=11, color=MUTED),
        title_standoff=10,
    )
    fig.update_yaxes(
        title="Aktual",
        autorange="reversed",
        showgrid=False,
        showline=False,
        automargin=True,
        tickfont=dict(size=11, color="#475467"),
        title_font=dict(size=11, color=MUTED),
        title_standoff=10,
    )
    return fig


def render_comparison(bundle: dict[str, Any]) -> None:
    metrics = bundle["metrics"]
    rf = metrics["Random Forest"]
    dt = metrics["Decision Tree"]
    test_count = int(bundle["training"]["test_samples"])

    rf_accuracy = float(rf["accuracy"])
    dt_accuracy = float(dt["accuracy"])
    accuracy_gap = abs(rf_accuracy - dt_accuracy) * 100
    winner = best_model_by_accuracy(metrics)
    f1_winner = max(metrics, key=lambda name: metrics[name]["f1_score"])
    f1_gap = abs(float(rf["f1_score"]) - float(dt["f1_score"])) * 100

    true_values = rf.get("y_true", [])
    if true_values:
        majority_baseline = max(sum(true_values), len(true_values) - sum(true_values)) / len(true_values)
    else:
        majority_baseline = max(
            bundle["dataset"]["class_percentages"].get(0, 0),
            bundle["dataset"]["class_percentages"].get(1, 0),
        )

    if abs(rf_accuracy - dt_accuracy) < 1e-12:
        conclusion_title = "Kedua algoritma memiliki akurasi yang sama"
        conclusion_text = (
            f"Random Forest dan Decision Tree sama-sama memperoleh akurasi "
            f"{rf_accuracy:.1%} pada data uji."
        )
    else:
        conclusion_title = (
            f"{winner} memiliki akurasi lebih tinggi"
        )
        conclusion_text = (
            f"{winner} mencapai akurasi <strong>{max(rf_accuracy, dt_accuracy):.1%}</strong>, "
            f"sedangkan { 'Decision Tree' if winner == 'Random Forest' else 'Random Forest' } "
            f"memperoleh <strong>{min(rf_accuracy, dt_accuracy):.1%}</strong>. "
            f"Selisih performa akurasi sebesar <strong>{accuracy_gap:.1f} poin "
            f"persentase</strong> pada {test_count} data uji."
        )

    if abs(float(rf["f1_score"]) - float(dt["f1_score"])) < 1e-12:
        f1_sentence = (
            f"Kedua model juga memiliki F1-score yang sama "
            f"({float(rf['f1_score']):.1%})."
        )
    elif f1_winner == winner:
        f1_sentence = (
            f"Keunggulan {winner} konsisten pada F1-score: "
            f"{float(metrics[f1_winner]['f1_score']):.1%} berbanding "
            f"{float(metrics['Decision Tree' if f1_winner == 'Random Forest' else 'Random Forest']['f1_score']):.1%} "
            f"(selisih {f1_gap:.1f} pp)."
        )
    else:
        f1_sentence = (
            f"Meskipun demikian, F1-score tertinggi dimiliki oleh {f1_winner} "
            f"({float(metrics[f1_winner]['f1_score']):.1%}), sehingga pilihan model "
            "dapat disesuaikan dengan tujuan evaluasi."
        )

    render_hero(
        kicker="Evaluasi model",
        title="Random Forest vs Decision Tree",
        description=(
            "Perbandingan performa kedua algoritma pada 20% data uji yang tidak "
            "digunakan saat pelatihan maupun pemilihan hyperparameter."
        ),
        tags=["80:20 train-test split", "5-fold cross-validation", "Kelas positif: Lulus"],
    )

    render_section(
        "Metrik utama",
        "Perbandingan Performa",
        "Presisi, recall, dan F1-score dihitung untuk kelas positif Lulus.",
    )

    table_col, chart_col = st.columns([0.92, 1.35], gap="large")
    with table_col:
        st.markdown('<div class="subheading">Tabel metrik evaluasi</div>', unsafe_allow_html=True)
        st.markdown(build_metrics_table_html(bundle), unsafe_allow_html=True)
        st.caption(
            f"Dievaluasi pada {test_count} siswa. Angka terbaik per metrik disorot "
            "dengan warna hijau; selisih akurasi dibahas pada kesimpulan di bawah."
        )

    with chart_col:
        st.markdown('<div class="subheading">Grafik batang berdampingan</div>', unsafe_allow_html=True)
        fig_metrics = build_metric_comparison_figure(bundle)
        st.plotly_chart(
            fig_metrics,
            width="stretch",
            config=PLOTLY_CONFIG,
            theme=None,
        )
        st.caption(
            f"Baseline akurasi bila selalu memprediksi kelas mayoritas: "
            f"{majority_baseline:.1%}. Angka ini menjadi pembanding agar akurasi "
            "tidak dibaca secara terpisah."
        )

    render_section(
        "Matriks kesalahan",
        "Confusion Matrix",
        "Baris menunjukkan kondisi aktual; kolom menunjukkan hasil prediksi model.",
    )

    cm_left, cm_right = st.columns(2, gap="large")
    for column, model_name, accent, light in [
        (cm_left, "Random Forest", "#9FD4C5", "#F2F8F6"),
        (cm_right, "Decision Tree", "#F0CE8F", "#FFF9EF"),
    ]:
        result = metrics[model_name]
        cm = result["confusion_matrix"]
        tn, fp = int(cm[0][0]), int(cm[0][1])
        fn, tp = int(cm[1][0]), int(cm[1][1])

        with column:
            with st.container(border=True):
                show_html(
                    f"""
                    <div class="cm-heading">
                        <strong>{model_name}</strong>
                        <span class="cm-badge">Akurasi {result['accuracy']:.1%}</span>
                    </div>
                    """
                )
                st.plotly_chart(
                    build_confusion_figure(cm, accent_color=accent, light_color=light),
                    width="stretch",
                    config=PLOTLY_CONFIG,
                    theme=None,
                )
                st.caption(
                    "Baris = aktual, kolom = prediksi. "
                    f"TN={tn} · FP={fp} · FN={fn} · TP={tp}."
                )

    show_html(
        f"""
        <div class="conclusion-box">
            <div class="conclusion-label">Kesimpulan otomatis</div>
            <h3>{html.escape(conclusion_title)}</h3>
            <p>{conclusion_text}</p>
            <p>{html.escape(f1_sentence)}</p>
            <p class="conclusion-note">
                Catatan akademik: perbandingan ini didasarkan pada satu pembagian
                data uji (random_state = 42) dan belum diuji signifikansi
                statistik. Confusion matrix perlu dibaca untuk melihat jenis
                kesalahan yang lebih dominan, bukan hanya nilai akurasi.
            </p>
        </div>
        """
    )


# ---------------------------------------------------------------------------
# Menu 3: Analisis Faktor Berpengaruh
# ---------------------------------------------------------------------------
def build_importance_figure(bundle: dict[str, Any]) -> go.Figure:
    dataset = bundle["dataset"]
    feature_df = bundle["feature_importance"].copy()
    plot_df = feature_df.sort_values("importance_pct", ascending=True).copy()
    plot_df["pct_label"] = plot_df["importance_pct"].map(lambda value: f"{value:.1f}%")

    figure = px.bar(
        plot_df,
        x="importance_pct",
        y="label",
        orientation="h",
        color="group",
        color_discrete_map=GROUP_COLORS,
        category_orders={"group": dataset["group_order"]},
        labels={
            "importance_pct": "Kontribusi relatif (%)",
            "label": "",
            "group": "Kelompok faktor",
        },
        text="pct_label",
        custom_data=["feature", "rank"],
    )
    figure.update_traces(
        textposition="outside",
        cliponaxis=False,
        textfont=dict(size=11, color="#475467"),
        hovertemplate=(
            "<b>%{y}</b><br>Kontribusi: %{x:.2f}%"
            "<br>Peringkat: %{customdata[1]}<extra></extra>"
        ),
    )
    figure.update_layout(
        legend=dict(title=None, orientation="h", yanchor="bottom", y=1.02),
        bargap=0.3,
    )
    figure.update_xaxes(
        title="Kontribusi relatif (%)",
        range=[0, max(plot_df["importance_pct"].max() * 1.25, 1.0)],
        ticksuffix="%",
        showgrid=True,
        gridcolor="#EDF2F6",
        showline=False,
    )
    figure.update_yaxes(
        title=None,
        showgrid=False,
        categoryorder="array",
        categoryarray=plot_df["label"].tolist(),
    )
    return apply_figure_style(figure, height=560)


def render_importance(bundle: dict[str, Any]) -> None:
    dataset = bundle["dataset"]
    feature_df = bundle["feature_importance"].copy()
    group_df = bundle["group_importance"].copy()

    group_order = [
        group
        for group in dataset["group_order"]
        if group in group_df["group"].tolist()
    ]
    group_lookup = group_df.set_index("group").to_dict("index")
    dominant_group = max(
        group_order,
        key=lambda group: group_lookup[group]["importance"],
    )
    sorted_groups = sorted(
        group_order,
        key=lambda group: group_lookup[group]["importance"],
        reverse=True,
    )
    second_group = sorted_groups[1] if len(sorted_groups) > 1 else None
    dominant_pct = float(group_lookup[dominant_group]["importance_pct"])
    top_features = feature_df.head(3)
    top_rows_html = "".join(
        '<div class="top-feature-row">'
        f'<span class="top-feature-rank">{int(row["rank"])}</span>'
        f'<span class="top-feature-name">{html.escape(row["label"])}</span>'
        f'<span class="top-feature-value">{row["importance_pct"]:.1f}%</span>'
        "</div>"
        for _, row in top_features.iterrows()
    )

    render_hero(
        kicker="Interpretasi model",
        title="Faktor yang Paling Berpengaruh",
        description=(
            "Peringkat fitur berdasarkan impurity-based feature importance "
            "dari model Random Forest. Kategori fitur disusun ulang setelah "
            "one-hot encoding agar mudah ditafsirkan."
        ),
        tags=["Random Forest", "16 fitur prediktor", "Kelompok faktor"],
    )

    render_section(
        "Kontribusi kelompok",
        "Faktor Dominan dalam Model",
        "Total kontribusi setiap kelompok diperoleh dari penjumlahan importance fitur anggotanya.",
    )

    group_cards_html = ""
    for group in sorted_groups:
        info = group_lookup[group]
        count = sum(
            1
            for feature, feature_group in dataset["feature_groups"].items()
            if feature_group == group
        )
        is_dominant = group == dominant_group
        dominant_badge = (
            '<div class="dominant-label">Paling dominan</div>' if is_dominant else ""
        )
        group_cards_html += (
            f'<div class="group-card {"dominant" if is_dominant else ""}" '
            f'style="--group-color: {GROUP_COLORS[group]};">'
            f'<div class="group-name">{html.escape(group)}</div>'
            f'<div class="group-value">{info["importance_pct"]:.1f}%</div>'
            f'<div class="group-desc">{count} fitur · {html.escape(GROUP_DESCRIPTIONS[group])}</div>'
            f"{dominant_badge}</div>"
        )
    show_html(f'<div class="group-grid">{group_cards_html}</div>')

    chart_col, insight_col = st.columns([1.42, 0.94], gap="large")

    with chart_col:
        with st.container(border=True):
            st.markdown(
                '<div class="chart-title">Peringkat Fitur Random Forest</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="chart-subtitle">Semakin panjang batang, semakin besar kontribusi fitur dalam membantu model memisahkan kelas.</div>',
                unsafe_allow_html=True,
            )
            st.plotly_chart(
                build_importance_figure(bundle),
                width="stretch",
                config=PLOTLY_CONFIG,
                theme=None,
            )
            st.caption(
                "Nilai telah dinormalisasi hingga total 100%. Kategori dari satu "
                "fitur kategorikal dijumlahkan kembali menjadi satu fitur asli."
            )

    with insight_col:
        gap_sentence = ""
        if second_group is not None:
            gap_groups = dominant_pct - float(group_lookup[second_group]["importance_pct"])
            gap_sentence = (
                f"Kelompok kedua, {html.escape(second_group)}, menyumbang "
                f"{float(group_lookup[second_group]['importance_pct']):.1f}% "
                f"(selisih {gap_groups:.1f} poin persentase)."
            )

        show_html(
            f"""
            <div class="insight-card">
                <div class="panel-kicker">Interpretasi akademik</div>
                <h3>Kelompok {html.escape(dominant_group)} mendominasi model</h3>
                <p>
                    Kelompok ini menyumbang <strong>{dominant_pct:.1f}%</strong>
                    dari total feature importance. {gap_sentence}
                </p>
                <div class="insight-list">
                    <div class="insight-row">
                        <span>Kelompok dominan</span>
                        <strong>{html.escape(dominant_group)}</strong>
                    </div>
                    <div class="insight-subhead">Tiga fitur teratas</div>
                    {top_rows_html}
                </div>
                <p>{html.escape(GROUP_INTERPRETATIONS[dominant_group])}</p>
                <p class="caution-note">
                    Feature importance menjelaskan seberapa besar suatu fitur
                    membantu pemisahan kelas <em>di dalam model ini</em>. Nilai ini
                    tidak menunjukkan arah pengaruh maupun hubungan kausal. Untuk
                    klaim kausal atau kebijakan, diperlukan analisis lanjutan.
                </p>
            </div>
            """
        )


# ---------------------------------------------------------------------------
# Menu 4: Simulasi Prediksi
# ---------------------------------------------------------------------------
def pipeline_probability_lulus(
    pipeline: Any, input_frame: pd.DataFrame
) -> tuple[int, float]:
    prediction = int(pipeline.predict(input_frame)[0])
    probabilities = pipeline.predict_proba(input_frame)[0]
    classes = list(pipeline.classes_)

    if 1 not in classes:
        raise ValueError("Kelas Lulus tidak tersedia pada model.")
    probability_lulus = float(probabilities[classes.index(1)])
    return prediction, probability_lulus


def prediction_card_html(
    model_name: str, prediction: int, probability_lulus: float
) -> str:
    is_pass = prediction == 1
    status_label = "Lulus" if is_pass else "Berisiko Tidak Lulus"
    card_class = "pass" if is_pass else "fail"
    confidence = probability_lulus if is_pass else (1.0 - probability_lulus)
    probability_fail = 1.0 - probability_lulus

    return textwrap.dedent(
        f"""
        <div class="prediction-card {card_class}">
            <div class="prediction-top">
                <span class="prediction-model">{html.escape(model_name)}</span>
                <span class="prediction-badge">{status_label}</span>
            </div>
            <div class="prediction-main">
                <span class="prediction-prob">{confidence:.1%}</span>
                <span class="prediction-label">tingkat keyakinan<br>prediksi model</span>
            </div>
            <div class="prob-track" role="img" aria-label="Probabilitas Lulus {probability_lulus:.1%} dan Tidak Lulus {probability_fail:.1%}">
                <div class="prob-pass" style="width:{probability_lulus * 100:.2f}%"></div>
                <div class="prob-fail" style="width:{probability_fail * 100:.2f}%"></div>
            </div>
            <div class="prob-legend">
                <span>Peluang lulus <b>{probability_lulus:.1%}</b></span>
                <span>Peluang tidak lulus <b>{probability_fail:.1%}</b></span>
            </div>
        </div>
        """
    ).strip()


def render_prediction(bundle: dict[str, Any]) -> None:
    dataset = bundle["dataset"]
    range_info = dataset["range_info"]
    age_min = int(range_info.get("age_min", 15))
    age_max = int(range_info.get("age_max", 22))
    absences_max = max(1, int(range_info.get("absences_max", 75)))
    default_age = min(max(17, age_min), age_max)

    render_hero(
        kicker="Demo interaktif",
        title="Simulasi Prediksi Kelulusan",
        description=(
            "Masukkan profil siswa untuk melihat prediksi Random Forest dan "
            "Decision Tree. Semua input menggunakan label yang mudah dipahami, "
            "bukan kode mentah dataset."
        ),
        tags=["Tanpa data nilai ujian", "Dua model", "Probabilitas prediksi"],
    )

    st.markdown(
        '<p class="form-intro">Lengkapi profil di bawah ini, lalu tekan '
        "<strong>Prediksi Kelulusan</strong> untuk membandingkan hasil kedua model. "
        "Nilai probabilitas menunjukkan tingkat keyakinan model terhadap kelas "
        "yang diprediksi.</p>",
        unsafe_allow_html=True,
    )

    with st.form("student_prediction_form"):
        st.markdown(
            '<div class="form-section-label">Faktor Demografis</div>',
            unsafe_allow_html=True,
        )
        demo_col1, demo_col2, demo_col3 = st.columns(3, gap="medium")
        sex_label = demo_col1.selectbox(
            "Jenis Kelamin",
            options=list(SEX_OPTIONS.keys()),
            index=0,
        )
        age = demo_col2.slider(
            "Usia (tahun)",
            min_value=age_min,
            max_value=age_max,
            value=default_age,
            step=1,
        )
        address_label = demo_col3.selectbox(
            "Alamat Tempat Tinggal",
            options=list(ADDRESS_OPTIONS.keys()),
            index=0,
        )

        st.markdown('<hr class="soft-divider">', unsafe_allow_html=True)
        st.markdown(
            '<div class="form-section-label">Faktor Keluarga</div>',
            unsafe_allow_html=True,
        )

        fam_col1, fam_col2, fam_col3 = st.columns(3, gap="medium")
        famsize_label = fam_col1.selectbox(
            "Ukuran Keluarga",
            options=list(FAMSIZE_OPTIONS.keys()),
            index=1,
        )
        pstatus_label = fam_col2.selectbox(
            "Status Orang Tua",
            options=list(PSTATUS_OPTIONS.keys()),
            index=0,
        )
        famrel_label = fam_col3.selectbox(
            "Kualitas Hubungan Keluarga",
            options=list(FAMREL_OPTIONS.keys()),
            index=3,
        )

        fam_col4, fam_col5, fam_col6 = st.columns(3, gap="medium")
        medu_label = fam_col4.selectbox(
            "Pendidikan Ibu",
            options=list(EDUCATION_OPTIONS.keys()),
            index=3,
        )
        fedu_label = fam_col5.selectbox(
            "Pendidikan Ayah",
            options=list(EDUCATION_OPTIONS.keys()),
            index=3,
        )
        famsup_label = fam_col6.selectbox(
            "Dukungan Belajar Keluarga",
            options=list(YES_NO_OPTIONS.keys()),
            index=0,
        )

        st.markdown('<hr class="soft-divider">', unsafe_allow_html=True)
        st.markdown(
            '<div class="form-section-label">Kebiasaan Belajar & Sekolah</div>',
            unsafe_allow_html=True,
        )

        habit_col1, habit_col2, habit_col3, habit_col4 = st.columns(4, gap="medium")
        studytime_label = habit_col1.selectbox(
            "Waktu Belajar Mingguan",
            options=list(STUDYTIME_OPTIONS.keys()),
            index=1,
        )
        failures_label = habit_col2.selectbox(
            "Riwayat Kegagalan Kelas",
            options=list(FAILURES_OPTIONS.keys()),
            index=0,
            help="Jumlah kelas/mata pelajaran yang pernah tidak lulus sebelumnya.",
        )
        goout_label = habit_col3.selectbox(
            "Frekuensi Keluar Bermain",
            options=list(GOOUT_OPTIONS.keys()),
            index=2,
        )
        absences = habit_col4.slider(
            "Ketidakhadiran (hari)",
            min_value=0,
            max_value=absences_max,
            value=min(4, absences_max),
            step=1,
            help="Akumulasi jumlah hari tidak hadir selama periode belajar.",
        )

        habit_col5, habit_col6, habit_col7 = st.columns(3, gap="medium")
        schoolsup_label = habit_col5.selectbox(
            "Dukungan Tambahan Sekolah",
            options=list(YES_NO_OPTIONS.keys()),
            index=1,
        )
        higher_label = habit_col6.selectbox(
            "Niat Lanjut Kuliah",
            options=list(YES_NO_OPTIONS.keys()),
            index=0,
        )
        internet_label = habit_col7.selectbox(
            "Akses Internet di Rumah",
            options=list(YES_NO_OPTIONS.keys()),
            index=0,
        )

        submitted = st.form_submit_button(
            "Prediksi Kelulusan",
            type="primary",
            width="stretch",
        )

    if not submitted:
        return

    student_input = {
        "sex": SEX_OPTIONS[sex_label],
        "age": int(age),
        "address": ADDRESS_OPTIONS[address_label],
        "famsize": FAMSIZE_OPTIONS[famsize_label],
        "Pstatus": PSTATUS_OPTIONS[pstatus_label],
        "Medu": EDUCATION_OPTIONS[medu_label],
        "Fedu": EDUCATION_OPTIONS[fedu_label],
        "famsup": YES_NO_OPTIONS[famsup_label],
        "famrel": FAMREL_OPTIONS[famrel_label],
        "studytime": STUDYTIME_OPTIONS[studytime_label],
        "failures": FAILURES_OPTIONS[failures_label],
        "schoolsup": YES_NO_OPTIONS[schoolsup_label],
        "higher": YES_NO_OPTIONS[higher_label],
        "internet": YES_NO_OPTIONS[internet_label],
        "goout": GOOUT_OPTIONS[goout_label],
        "absences": int(absences),
    }
    input_frame = pd.DataFrame(
        [student_input],
        columns=dataset["features"],
    )

    results: dict[str, dict[str, Any]] = {}
    for model_name in ["Random Forest", "Decision Tree"]:
        prediction, probability_lulus = pipeline_probability_lulus(
            bundle["models"][model_name], input_frame
        )
        results[model_name] = {
            "prediction": prediction,
            "probability_lulus": probability_lulus,
        }

    render_section(
        "Hasil simulasi",
        "Hasil Prediksi Kedua Model",
        "Status hijau berarti Lulus; status merah berarti berisiko Tidak Lulus.",
    )

    result_left, result_right = st.columns(2, gap="large")
    for column, model_name in [
        (result_left, "Random Forest"),
        (result_right, "Decision Tree"),
    ]:
        with column:
            show_html(
                prediction_card_html(
                    model_name=model_name,
                    prediction=results[model_name]["prediction"],
                    probability_lulus=results[model_name]["probability_lulus"],
                )
            )

    rf_pred = results["Random Forest"]["prediction"]
    dt_pred = results["Decision Tree"]["prediction"]

    if rf_pred == dt_pred:
        if rf_pred == 1:
            message = (
                "<strong>Kedua model sepakat: siswa diprediksi LULUS.</strong> "
                "Hasil ini didukung oleh probabilitas Lulus kedua model di atas."
            )
        else:
            message = (
                "<strong>Kedua model sepakat: siswa berisiko TIDAK LULUS.</strong> "
                "Diperlukan perhatian dan dukungan belajar tambahan."
            )
        show_html(f'<div class="notice success">{message}</div>')
    else:
        show_html(
            """
            <div class="notice warning">
                <strong>Kedua model memberikan hasil berbeda.</strong>
                Bandingkan probabilitas Lulus dan Tidak Lulus pada masing-masing
                kartu. Perbedaan ini lazim terjadi karena Random Forest dan
                Decision Tree menggunakan cara pemisahan data yang berbeda.
            </div>
            """
        )

    show_html(
        f"""
        <p class="result-note">
            Ambang keputusan yang digunakan adalah probabilitas 0,50. Hasil simulasi
            menggunakan {dataset['n_features']} fitur demografis, keluarga, dan
            kebiasaan belajar; nilai G1, G2, dan G3 tidak menjadi input. Prediksi
            bersifat edukatif dan tidak menggantikan asesmen guru atau sekolah.
        </p>
        """
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def render_model_missing_screen(error_detail: str = "") -> None:
    render_sidebar_brand()
    render_hero(
        kicker="Model belum tersedia",
        title="File model_uas.pkl tidak ditemukan",
        description=(
            "Aplikasi memerlukan bundle model yang dihasilkan oleh train_model.py. "
            "Jalankan proses pelatihan terlebih dahulu, lalu muat ulang halaman ini."
        ),
    )
    st.error("Jalankan `python train_model.py` di folder yang sama dengan app.py.")
    st.code("python train_model.py\nstreamlit run app.py", language="bash")
    if error_detail:
        st.code(error_detail, language="text")
    st.info(
        "Pastikan file student-mat.csv dan model_uas.pkl berada di folder proyek "
        "yang sama dengan app.py."
    )


def main() -> None:
    if not BUNDLE_PATH.exists():
        render_model_missing_screen()
        return

    try:
        bundle = load_bundle(str(BUNDLE_PATH))
    except Exception as exc:  # noqa: BLE001
        render_model_missing_screen(f"{type(exc).__name__}: {exc}")
        return

    selected_menu = render_sidebar(bundle)

    if selected_menu == MENU_OVERVIEW:
        render_overview(bundle)
    elif selected_menu == MENU_COMPARISON:
        render_comparison(bundle)
    elif selected_menu == MENU_IMPORTANCE:
        render_importance(bundle)
    elif selected_menu == MENU_PREDICTION:
        render_prediction(bundle)

    render_footer()


if __name__ == "__main__":
    main()




