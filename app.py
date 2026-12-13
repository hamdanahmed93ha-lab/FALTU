import hashlib
import os
import sqlite3
from datetime import date, timedelta
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shap
import streamlit as st
import streamlit.components.v1 as components
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor
from erp_operations import enroll_new_student, bulk_update_subject_csv, update_entity_name
from ai_student_mentor import analyze_student_holistically, answer_copilot_question
from notes_operations import (
    create_subject_note,
    delete_subject_note,
    get_student_notes,
    get_teacher_notes,
    update_subject_note,
)
from exam_practice import build_offline_practice_quiz
from paths_config import get_app_base_dir

BASE_DIR = get_app_base_dir()
DB_NAME = os.path.join(BASE_DIR, "akatsuki.db")
BUNDLE_PATH = os.path.join(BASE_DIR, "spas_ml_bundle.pkl")

MODELS_DIR = os.path.join(BASE_DIR, "models")
FAST_LOCAL_DIR = os.path.join(MODELS_DIR, "fast_copilot")
TRAINED_LOCAL_DIR = os.path.join(BASE_DIR, "trained_akatsuki_copilot")
DEFAULT_FAST_DIR = FAST_LOCAL_DIR if os.path.isdir(FAST_LOCAL_DIR) and os.listdir(FAST_LOCAL_DIR) else TRAINED_LOCAL_DIR

st.set_page_config(
    page_title="F-A-L-T-U | Fakirchand and Lakirchand Trust University ERP",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CUSTOM SAAS CSS STYLING ---
st.markdown("""
<style>
    /* Hide Streamlit default Deploy bar for a clean full-screen SaaS look */
    #MainMenu {visibility: hidden;}
    header {background: transparent !important;}
    .stDeployButton {display: none !important;}

    .stApp {
        background: radial-gradient(circle at top right, #1E1B4B 0%, #0B1120 45%, #090D16 100%);
    }

    /* Centered University Login Branding */
    .univ-brand-box {
        text-align: center;
        padding: 28px 24px 22px 24px;
        background: linear-gradient(145deg, rgba(99, 102, 241, 0.22), rgba(16, 185, 129, 0.14));
        border: 1px solid rgba(129, 140, 248, 0.4);
        border-radius: 20px;
        margin-bottom: 22px;
        box-shadow: 0 12px 35px rgba(0, 0, 0, 0.45);
        backdrop-filter: blur(12px);
    }
    .univ-crest {
        font-size: 42px;
        margin-bottom: 6px;
        display: block;
    }
    .univ-acronym {
        font-size: 48px;
        font-weight: 900;
        letter-spacing: 0.14em;
        background: linear-gradient(90deg, #C7D2FE 0%, #818CF8 50%, #34D399 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        line-height: 1.1;
        margin: 0;
        text-align: center;
    }
    .univ-fullname {
        color: #CBD5E1;
        font-size: 15px;
        font-weight: 500;
        letter-spacing: 0.04em;
        margin-top: 8px;
        text-align: center;
    }
    .univ-divider {
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(148, 163, 184, 0.35), transparent);
        margin: 14px auto 0 auto;
        width: 75%;
    }

    /* Glassmorphic Form Container */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(15, 23, 42, 0.78);
        border: 1px solid rgba(148, 163, 184, 0.22) !important;
        border-radius: 20px !important;
        padding: 26px 28px !important;
        box-shadow: 0 20px 50px rgba(0, 0, 0, 0.55);
        backdrop-filter: blur(14px);
    }

    /* Dashboard Hero Banner */
    .hero-banner {
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.22) 0%, rgba(16, 185, 129, 0.14) 100%);
        border: 1px solid rgba(99, 102, 241, 0.35);
        border-radius: 16px;
        padding: 20px 26px;
        margin-bottom: 18px;
        backdrop-filter: blur(10px);
    }
    .hero-title {
        font-size: 26px;
        font-weight: 800;
        background: linear-gradient(90deg, #A5B4FC, #34D399);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
    }
    .hero-sub {
        color: #94A3B8;
        font-size: 13.5px;
        margin-top: 4px;
    }

    /* KPI Cards */
    .kpi-card {
        background: rgba(17, 24, 39, 0.78);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-left: 4px solid #6366F1;
        border-radius: 12px;
        padding: 15px 18px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.25);
    }
    .kpi-card.green { border-left-color: #10B981; }
    .kpi-card.amber { border-left-color: #F59E0B; }
    .kpi-card.red   { border-left-color: #EF4444; }
    .kpi-label {
        color: #94A3B8;
        font-size: 11.5px;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        font-weight: 600;
    }
    .kpi-value {
        color: #F8FAFC;
        font-size: 24px;
        font-weight: 800;
        margin: 4px 0;
    }
    .kpi-delta {
        color: #34D399;
        font-size: 12px;
    }
    .podium-card {
        background: linear-gradient(180deg, rgba(30, 41, 59, 0.85), rgba(15, 23, 42, 0.95));
        border: 1px solid rgba(250, 204, 21, 0.35);
        border-radius: 14px;
        padding: 16px;
        text-align: center;
    }

    /* --- MOBILE RESPONSIVE ADAPTATIONS (<= 768px) — LAPTOP UNCHANGED --- */
    @media (max-width: 768px) {
        .block-container {
            padding-left: 0.65rem !important;
            padding-right: 0.65rem !important;
            padding-top: 0.75rem !important;
            max-width: 100vw !important;
            overflow-x: hidden !important;
        }
        /* Hide Plotly hover modebar so it never overlaps chart titles on mobile */
        .modebar-container {
            display: none !important;
        }
        /* Scale headings proportionally for phone screens */
        h1 { font-size: 1.55rem !important; }
        h2 { font-size: 1.28rem !important; line-height: 1.3 !important; }
        h3 { font-size: 1.1rem !important; line-height: 1.35 !important; }

        /* Stack multi-column KPIs, charts & forms cleanly on phone screens */
        div[data-testid="stHorizontalBlock"] {
            flex-direction: column !important;
            gap: 0.6rem !important;
        }
        div[data-testid="stHorizontalBlock"] > div[data-testid="column"] {
            width: 100% !important;
            flex: 1 1 100% !important;
            min-width: 100% !important;
        }
        /* Compact login & hero banners for mobile viewport */
        .univ-brand-box {
            padding: 16px 12px 14px 12px !important;
            border-radius: 16px !important;
            margin-bottom: 12px !important;
        }
        .univ-acronym {
            font-size: 30px !important;
            letter-spacing: 0.1em !important;
        }
        .univ-fullname {
            font-size: 12px !important;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            padding: 14px 12px !important;
            border-radius: 16px !important;
        }
        .hero-banner {
            padding: 12px 14px !important;
            border-radius: 12px !important;
            margin-bottom: 12px !important;
        }
        .hero-title {
            font-size: 18px !important;
            line-height: 1.3 !important;
        }
        .hero-sub {
            font-size: 11.5px !important;
        }
        .kpi-card {
            padding: 11px 13px !important;
        }
        .kpi-value {
            font-size: 19px !important;
        }
        /* Finger-friendly buttons & inputs */
        .stButton > button, div[data-testid="stFormSubmitButton"] > button, .stDownloadButton > button {
            min-height: 44px !important;
            font-size: 14px !important;
            padding: 8px 12px !important;
        }
        /* Smooth horizontal touch scrolling for wide tables & tab bars */
        div[data-testid="stDataFrame"] {
            width: 100% !important;
            overflow-x: auto !important;
            -webkit-overflow-scrolling: touch !important;
        }
        div[data-baseweb="tab-list"] {
            overflow-x: auto !important;
            flex-wrap: nowrap !important;
            gap: 4px !important;
        }
        div[data-baseweb="tab-list"] button {
            font-size: 12.5px !important;
            padding: 6px 10px !important;
            white-space: nowrap !important;
        }
    }
</style>
""", unsafe_allow_html=True)


def render_hero(title, subtitle=""):
    sub_html = f'<div class="hero-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(f"""
    <div class="hero-banner">
        <div class="hero-title">{title}</div>
        {sub_html}
    </div>
    """, unsafe_allow_html=True)


def render_kpi(label, value, delta="", accent=""):
    st.markdown(f"""
    <div class="kpi-card {accent}">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-delta">{delta}</div>
    </div>
    """, unsafe_allow_html=True)


def render_front_page(depts_df, teachers_df, students_df):
    st.markdown("""
    <style>
        section[data-testid="stSidebar"] {
            display: none !important;
        }
        .stApp {
            background:
                radial-gradient(circle at 50% 34%, rgba(0, 212, 255, 0.16) 0%, rgba(3, 10, 20, 0.96) 52%, #02060D 100%) !important;
            overflow-x: hidden;
        }
        .block-container {
            padding-top: 1.0rem !important;
            padding-bottom: 1.5rem !important;
            max-width: 660px !important;
        }
        .neon-main-title {
            font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
            font-size: clamp(32px, 5.2vw, 46px);
            font-weight: 800;
            line-height: 1.15;
            letter-spacing: -0.01em;
            color: #F8FAFC;
            margin: 4px auto 0 auto;
            text-align: center;
            text-shadow: 0 2px 18px rgba(0, 0, 0, 0.75);
        }
        .neon-accent-cyan {
            color: #18E6FF;
            text-shadow: 0 0 18px rgba(24, 230, 255, 0.45);
        }
        .neon-sub-line {
            font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
            font-size: clamp(28px, 4.6vw, 40px);
            font-weight: 700;
            line-height: 1.2;
            color: #F1F5F9;
            margin: 2px auto 14px auto;
            text-align: center;
        }
        .neon-pillars {
            display: flex;
            justify-content: center;
            align-items: center;
            gap: 14px;
            font-size: 16px;
            font-weight: 500;
            color: #E2E8F0;
            letter-spacing: 0.02em;
            margin-bottom: 20px;
        }
        .neon-dot {
            color: #18E6FF;
            font-size: 18px;
            text-shadow: 0 0 10px rgba(24, 230, 255, 0.8);
        }
        .neon-wave-footer {
            width: 100%;
            height: 92px;
            margin-top: 14px;
            border-radius: 0 0 22px 22px;
            overflow: hidden;
            background: radial-gradient(ellipse at 50% 100%, rgba(24, 230, 255, 0.22), transparent 72%);
        }
        div[data-testid="stButton"] > button[kind="primary"] {
            background: linear-gradient(90deg, #067A9E 0%, #0EC5E8 50%, #0888AD 100%) !important;
            color: #FFFFFF !important;
            font-size: 20px !important;
            font-weight: 700 !important;
            letter-spacing: 0.02em !important;
            padding: 14px 32px !important;
            border-radius: 999px !important;
            border: 2px solid #5CEEFF !important;
            box-shadow:
                0 0 22px rgba(24, 230, 255, 0.55),
                0 0 44px rgba(14, 197, 232, 0.25),
                inset 0 1px 10px rgba(255, 255, 255, 0.45) !important;
        }
        div[data-testid="stButton"] > button[kind="secondary"],
        div[data-testid="stDownloadButton"] > button {
            background: rgba(6, 30, 52, 0.82) !important;
            color: #67E8F9 !important;
            font-size: 15px !important;
            font-weight: 600 !important;
            padding: 11px 22px !important;
            border-radius: 999px !important;
            border: 1.5px solid rgba(56, 189, 248, 0.55) !important;
            box-shadow: 0 0 16px rgba(14, 165, 233, 0.22) !important;
        }
        @media (max-width: 768px) {
            .block-container {
                padding-left: 0.75rem !important;
                padding-right: 0.75rem !important;
            }
            .neon-pillars {
                font-size: 14px !important;
                gap: 10px !important;
            }
            div[data-testid="stButton"] > button[kind="primary"] {
                font-size: 17px !important;
                padding: 12px 24px !important;
            }
        }
    </style>
    """, unsafe_allow_html=True)

    neon_hud_html = """
    <!DOCTYPE html>
    <html>
    <head>
        <style>
            body {
                margin: 0;
                background: transparent;
                display: flex;
                justify-content: center;
                align-items: center;
                overflow: hidden;
                font-family: 'Segoe UI', system-ui, sans-serif;
            }
            .hud-box {
                width: 100%;
                max-width: 520px;
                padding: 14px 18px 4px 18px;
                border-radius: 24px 24px 0 0;
                border: 1.5px solid rgba(34, 211, 238, 0.45);
                border-bottom: none;
                background: linear-gradient(180deg, rgba(4, 15, 29, 0.72) 0%, rgba(3, 10, 22, 0.88) 100%);
                box-shadow: inset 0 0 36px rgba(6, 182, 212, 0.08);
                box-sizing: border-box;
            }
            .top-cap {
                display: flex;
                justify-content: flex-end;
            }
            svg {
                width: 100%;
                max-width: 430px;
                height: auto;
                display: block;
                margin: 0 auto;
                filter: drop-shadow(0 0 18px rgba(34, 211, 238, 0.28));
            }
        </style>
    </head>
    <body>
        <div class="hud-box">
            <div class="top-cap">
                <svg style="width:28px; height:28px; max-width:28px; filter:none;" viewBox="0 0 24 24" fill="none">
                    <path d="M12 4L2 9L12 14L22 9L12 4Z" fill="#1E3A5F" stroke="#38BDF8" stroke-width="1.3" stroke-linejoin="round"/>
                    <path d="M6 11.5V16.5C6 18.2 8.7 19.5 12 19.5C15.3 19.5 18 18.2 18 16.5V11.5" stroke="#38BDF8" stroke-width="1.3" stroke-linecap="round"/>
                    <path d="M21 9.5V15" stroke="#38BDF8" stroke-width="1.3" stroke-linecap="round"/>
                </svg>
            </div>
            <svg viewBox="0 0 440 295" fill="none" xmlns="http://www.w3.org/2000/svg">
                <defs>
                    <radialGradient id="pedestalGlow" cx="50%" cy="50%" r="50%">
                        <stop offset="0%" stop-color="#38F8FF" stop-opacity="0.9"/>
                        <stop offset="45%" stop-color="#06B6D4" stop-opacity="0.35"/>
                        <stop offset="100%" stop-color="#06B6D4" stop-opacity="0"/>
                    </radialGradient>
                    <linearGradient id="capTop" x1="0%" y1="0%" x2="100%" y2="100%">
                        <stop offset="0%" stop-color="#38F8FF"/>
                        <stop offset="55%" stop-color="#0EA5E9"/>
                        <stop offset="100%" stop-color="#0369A1"/>
                    </linearGradient>
                    <linearGradient id="glassCard" x1="0%" y1="0%" x2="100%" y2="100%">
                        <stop offset="0%" stop-color="#0E3A5D" stop-opacity="0.72"/>
                        <stop offset="100%" stop-color="#051729" stop-opacity="0.82"/>
                    </linearGradient>
                    <linearGradient id="barGrad" x1="0%" y1="100%" x2="0%" y2="0%">
                        <stop offset="0%" stop-color="#0284C7"/>
                        <stop offset="100%" stop-color="#38F8FF"/>
                    </linearGradient>
                </defs>
                <circle cx="220" cy="140" r="118" stroke="#164E63" stroke-width="1.2" stroke-dasharray="14 8 4 8"/>
                <circle cx="220" cy="140" r="106" stroke="#22D3EE" stroke-opacity="0.35" stroke-width="1.5"/>
                <path d="M155 46 A112 112 0 0 1 285 46" stroke="#38F8FF" stroke-width="3" stroke-linecap="round"/>
                <path d="M185 36 L205 33" stroke="#67E8F9" stroke-width="4" stroke-linecap="round"/>
                <circle cx="326" cy="106" r="3" fill="#38F8FF"/>
                <circle cx="114" cy="106" r="2.5" fill="#38F8FF"/>

                <ellipse cx="220" cy="240" rx="115" ry="24" fill="url(#pedestalGlow)"/>
                <ellipse cx="220" cy="238" rx="68" ry="11" stroke="#38F8FF" stroke-opacity="0.65" stroke-width="1.4"/>
                <ellipse cx="220" cy="238" rx="34" ry="6" fill="#67E8F9" fill-opacity="0.45"/>

                <g transform="translate(46, 124) skewY(-7)">
                    <rect x="0" y="0" width="122" height="86" rx="10" fill="url(#glassCard)" stroke="#38F8FF" stroke-width="1.6"/>
                    <circle cx="31" cy="28" r="11" stroke="#67E8F9" stroke-width="1.6" fill="#082F49"/>
                    <path d="M15 49 C15 41, 47 41, 47 49" stroke="#67E8F9" stroke-width="1.6" stroke-linecap="round" fill="none"/>
                    <line x1="54" y1="21" x2="104" y2="21" stroke="#7DD3FC" stroke-width="3.2" stroke-linecap="round"/>
                    <line x1="54" y1="32" x2="94" y2="32" stroke="#38BDF8" stroke-width="2.4" stroke-linecap="round"/>
                    <line x1="54" y1="42" x2="84" y2="42" stroke="#0284C7" stroke-width="2.2" stroke-linecap="round"/>
                    <line x1="16" y1="62" x2="104" y2="62" stroke="#38BDF8" stroke-width="2.6" stroke-linecap="round"/>
                    <line x1="16" y1="72" x2="76" y2="72" stroke="#0369A1" stroke-width="2.2" stroke-linecap="round"/>
                </g>

                <g transform="translate(272, 124) skewY(7)">
                    <rect x="0" y="0" width="122" height="86" rx="10" fill="url(#glassCard)" stroke="#38F8FF" stroke-width="1.6"/>
                    <rect x="16" y="54" width="10" height="16" rx="2" fill="url(#barGrad)"/>
                    <rect x="32" y="47" width="10" height="23" rx="2" fill="url(#barGrad)"/>
                    <rect x="48" y="39" width="10" height="31" rx="2" fill="url(#barGrad)"/>
                    <rect x="64" y="31" width="10" height="39" rx="2" fill="url(#barGrad)"/>
                    <rect x="80" y="23" width="10" height="47" rx="2" fill="url(#barGrad)"/>
                    <rect x="96" y="15" width="10" height="55" rx="2" fill="url(#barGrad)"/>
                    <path d="M18 46 Q56 36 102 10" stroke="#A5F3FC" stroke-width="2" fill="none"/>
                    <polyline points="95,9 103,9 102,17" stroke="#A5F3FC" stroke-width="2" fill="none" stroke-linecap="round"/>
                </g>

                <g transform="translate(220, 116)">
                    <polygon points="0,-46 66,-18 0,10 -66,-18" fill="url(#capTop)" stroke="#A5F3FC" stroke-width="1.8" stroke-linejoin="round"/>
                    <path d="M-36,-4 L-36,22 C-36,32 36,32 36,22 L36,-4 L0,12 Z" fill="#072942" stroke="#38F8FF" stroke-width="1.6"/>
                    <path d="M-36,12 C-18,22 18,22 36,12" stroke="#38BDF8" stroke-opacity="0.55" stroke-width="1.2" fill="none"/>
                    <path d="M54,-22 L54,18" stroke="#67E8F9" stroke-width="2.2" stroke-linecap="round"/>
                    <circle cx="54" cy="21" r="4" fill="#38F8FF"/>
                    <path d="M51,24 L49,34 M54,25 L54,35 M57,24 L59,34" stroke="#38F8FF" stroke-width="1.8" stroke-linecap="round"/>
                </g>
            </svg>
        </div>
    </body>
    </html>
    """
    components.html(neon_hud_html, height=345, scrolling=False)

    st.markdown("""
        <div class="neon-main-title">
            Student <span class="neon-accent-cyan">Performance</span>
        </div>
        <div class="neon-sub-line">
            Analysis System
        </div>
        <div class="neon-pillars">
            <span>F</span>
            <span class="neon-dot">•</span>
            <span>A</span>
            <span class="neon-dot">•</span>
            <span>L</span>
            <span class="neon-dot">•</span>
            <span>T</span>
            <span class="neon-dot">•</span>
            <span>U</span>
        </div>
    """, unsafe_allow_html=True)

    _, btn_col, _ = st.columns([1.05, 1.9, 1.05])
    with btn_col:
        if st.button("Get Started  →", width="stretch", type="primary", key="neon_get_started_btn"):
            st.session_state.show_landing = False
            st.rerun()

        st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
        pkg_path = os.path.join(BASE_DIR, "FALTU_ERP_Portable.zip")
        if os.path.exists(pkg_path):
            with open(pkg_path, "rb") as fp:
                st.download_button(
                    "⬇️ Download App (Offline Bundle)",
                    data=fp.read(),
                    file_name="FALTU_ERP_Portable.zip",
                    mime="application/zip",
                    width="stretch",
                    key="neon_download_app_btn",
                )
        else:
            if st.button("📲 Download / Install App", width="stretch", key="neon_install_app_btn"):
                st.info(
                    "**Install on Mobile (Android / iOS):** Tap your browser menu (**⋮** in Chrome or **Share** in Safari) → **Add to Home screen / Install App**.\n\n"
                    "**Download Windows App (.exe):** Run `Compress-Archive` in your project folder to generate `FALTU_ERP_Portable.zip` for 1-click `.exe` downloads here."
                )

    st.markdown("""
        <div class="neon-wave-footer">
            <svg width="100%" height="92" viewBox="0 0 600 92" preserveAspectRatio="none" xmlns="http://www.w3.org/2000/svg">
                <defs>
                    <pattern id="waveDots" width="10" height="10" patternUnits="userSpaceOnUse">
                        <circle cx="2" cy="2" r="1.2" fill="#38BDF8" fill-opacity="0.55"/>
                    </pattern>
                    <linearGradient id="waveFade" x1="0%" y1="0%" x2="0%" y2="100%">
                        <stop offset="0%" stop-color="#000000" stop-opacity="0"/>
                        <stop offset="45%" stop-color="#000000" stop-opacity="0.7"/>
                        <stop offset="100%" stop-color="#000000" stop-opacity="1"/>
                    </linearGradient>
                    <mask id="waveMask">
                        <rect width="600" height="92" fill="url(#waveFade)"/>
                    </mask>
                </defs>
                <g mask="url(#waveMask)">
                    <path d="M0,48 C150,12 450,84 600,36 L600,92 L0,92 Z" fill="url(#waveDots)"/>
                    <path d="M0,56 C160,24 440,88 600,46" stroke="#22D3EE" stroke-opacity="0.45" stroke-width="1.4" fill="none"/>
                    <path d="M0,68 C170,40 430,92 600,58" stroke="#0EA5E9" stroke-opacity="0.35" stroke-width="1.2" fill="none"/>
                </g>
            </svg>
        </div>
    """, unsafe_allow_html=True)


def style_plotly(fig):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17,24,39,0.45)",
        font=dict(color="#E2E8F0", size=12),
        title=dict(font=dict(size=15), x=0.01, y=0.97),
        margin=dict(t=56, b=28, l=12, r=12),
        autosize=True,
    )
    fig.update_coloraxes(colorbar=dict(thickness=10, len=0.65, title=dict(font=dict(size=11))))
    return fig


@st.cache_resource
def load_ml_bundle():
    return joblib.load(BUNDLE_PATH)


bundle = load_ml_bundle()
FEATURES = bundle["features"]
classifier = bundle["classifier"]
regressor = bundle["regressor"]
scaler = bundle["scaler"]
kmeans = bundle["kmeans"]
persona_map = bundle["persona_map"]
explainer = bundle["explainer"]

RISK_LABELS = {0: "Safe (Green)", 1: "Moderate Risk (Yellow)", 2: "High Risk (Red)"}
RISK_COLORS = {"Safe (Green)": "#10B981", "Moderate Risk (Yellow)": "#F59E0B", "High Risk (Red)": "#EF4444"}


def get_connection():
    return sqlite3.connect(DB_NAME, check_same_thread=False)


def verify_user(user_id: str, role: str, plain_password: str) -> bool:
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT password_hash FROM users WHERE user_id=? AND role=?",
            (user_id, role)
        ).fetchone()
    except sqlite3.OperationalError:
        conn.close()
        return False
    conn.close()
    if not row:
        return False
    return row[0] == hashlib.sha256(plain_password.encode("utf-8")).hexdigest()


@st.cache_data(ttl=20)
def load_hierarchy_data():
    conn = get_connection()
    depts = pd.read_sql("SELECT * FROM departments", conn)
    teachers = pd.read_sql("SELECT * FROM teachers", conn)
    students = pd.read_sql("SELECT * FROM students", conn)
    records = pd.read_sql("SELECT * FROM subject_records", conn)
    achievements = pd.read_sql("SELECT * FROM achievements", conn)
    try:
        mentoring = pd.read_sql("SELECT * FROM mentoring_logs", conn)
    except Exception:
        mentoring = pd.DataFrame(columns=["log_id", "student_id", "mentor_id", "mentor_name", "focus_area", "action_plan", "target_date", "status"])
    conn.close()

    agg = records.groupby("student_id").agg(
        attendance_pct=("attendance_pct", "mean"),
        internal_1=("internal_1", "mean"),
        internal_2=("internal_2", "mean"),
        lab_score=("lab_score", "mean"),
        assignment_score=("assignment_score", "mean"),
        late_submissions=("late_submissions", "sum")
    ).reset_index()

    merged = students.merge(agg, on="student_id").merge(depts[["dept_code", "dept_name", "hod_name"]], on="dept_code")
    for col in ["attendance_pct", "internal_1", "internal_2", "lab_score", "assignment_score"]:
        merged[col] = merged[col].round(1)

    X = merged[FEATURES]
    merged["pred_cgpa"] = np.clip(regressor.predict(X), 3.5, 10.0).round(2)
    merged["pred_risk_code"] = classifier.predict(X)
    merged["pred_risk"] = merged["pred_risk_code"].map(RISK_LABELS)
    clusters = kmeans.predict(scaler.transform(X))
    merged["persona"] = [persona_map[c] for c in clusters]

    ach_counts = achievements.groupby("student_id").size().reset_index(name="achievements_count")
    merged = merged.merge(ach_counts, on="student_id", how="left")
    merged["achievements_count"] = merged["achievements_count"].fillna(0).astype(int)

    return depts, teachers, merged, records, achievements, mentoring


@st.cache_data(ttl=60)
def compute_single_shap(feature_values_tuple: tuple) -> np.ndarray:
    row_df = pd.DataFrame([dict(zip(FEATURES, feature_values_tuple))])
    return explainer.shap_values(row_df)[0]


# --- INTERACTIVE SLIDE-OVER DRAWER FOR CLICKED STUDENT ROW ---
@st.dialog("🎓 Student 360° Quick-Inspect Drawer", width="large")
def show_student_drawer(s_row, s_subjects, s_achs):
    st.markdown(f"### {s_row['name']} (`{s_row['student_id']}`)")
    st.caption(f"{s_row['dept_name']} ({s_row['dept_code']}) • {s_row['year_of_study']} (Sem {int(s_row['semester'])}) • Persona: **{s_row['persona']}**")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Predicted CGPA", f"{s_row['pred_cgpa']:.2f}", f"{s_row['pred_cgpa'] - s_row['prev_cgpa']:+.2f}")
    c2.metric("Attendance", f"{s_row['attendance_pct']}%")
    c3.metric("Risk Status", s_row["pred_risk"].split(" ")[0])
    c4.metric("Achievements", len(s_achs))

    shap_vals = compute_single_shap(tuple(float(s_row[f]) for f in FEATURES))
    shap_df = pd.DataFrame({"Factor": FEATURES, "Impact": shap_vals}).sort_values(by="Impact")
    fig_s = px.bar(shap_df, x="Impact", y="Factor", orientation="h", color="Impact", color_continuous_scale="RdYlGn", height=260, title="SHAP Key Drivers")
    st.plotly_chart(style_plotly(fig_s), width="stretch")

    st.markdown("**Subject Performance**")
    st.dataframe(s_subjects[["subject_code", "subject_name", "attendance_pct", "internal_1", "internal_2", "lab_score", "late_submissions"]], width="stretch", hide_index=True)


def build_printable_report_html(s_row, s_subjects, s_achs):
    def get_grade(total_out_of_85):
        pct = (total_out_of_85 / 85.0) * 100
        if pct >= 85: return "O (Outstanding)", "#065F46", "#D1FAE5"
        if pct >= 75: return "A+ (Distinction)", "#1E40AF", "#DBEAFE"
        if pct >= 65: return "A (First Class)", "#1D4ED8", "#EFF6FF"
        if pct >= 55: return "B+ (Second Class)", "#92400E", "#FEF3C7"
        return "C (Pass / Remedial)", "#991B1B", "#FEE2E2"

    subj_rows = ""
    for _, r in s_subjects.iterrows():
        total_marks = round(float(r["internal_1"]) + float(r["internal_2"]) + float(r["lab_score"]) + float(r["assignment_score"]), 1)
        grade_lbl, g_color, g_bg = get_grade(total_marks)
        att_val = float(r["attendance_pct"])
        att_color = "#10B981" if att_val >= 75 else "#EF4444"
        subj_rows += f"""
        <tr>
            <td style="font-weight:700; color:#1E293B;">{r['subject_code']}</td>
            <td>
                <div style="font-weight:600; color:#0F172A;">{r['subject_name']}</div>
                <div style="font-size:11px; color:#64748B;">Faculty: {r['teacher_name']}</div>
            </td>
            <td>
                <div style="display:flex; align-items:center; gap:8px;">
                    <div style="flex:1; background:#E2E8F0; height:7px; border-radius:4px; overflow:hidden;">
                        <div style="width:{min(100, att_val)}%; background:{att_color}; height:100%;"></div>
                    </div>
                    <span style="font-weight:600; font-size:12px; color:{att_color};">{att_val:.1f}%</span>
                </div>
            </td>
            <td style="text-align:center;">{r['internal_1']:.1f} <span style="color:#94A3B8; font-size:11px;">/25</span></td>
            <td style="text-align:center;">{r['internal_2']:.1f} <span style="color:#94A3B8; font-size:11px;">/25</span></td>
            <td style="text-align:center;">{r['lab_score']:.1f} <span style="color:#94A3B8; font-size:11px;">/25</span></td>
            <td style="text-align:center;">{r['assignment_score']:.1f} <span style="color:#94A3B8; font-size:11px;">/10</span></td>
            <td style="text-align:center; font-weight:700; color:#0F172A;">{total_marks} <span style="color:#94A3B8; font-size:11px;">/85</span></td>
            <td style="text-align:center;">
                <span style="background:{g_bg}; color:{g_color}; padding:3px 9px; border-radius:12px; font-size:11px; font-weight:700;">{grade_lbl}</span>
            </td>
        </tr>
        """

    ach_items = "".join([
        f"<li style='margin-bottom:6px;'><strong>{a['title']}</strong> <span style='background:#EEF2FF; color:#3730A3; padding:2px 8px; border-radius:10px; font-size:11px; font-weight:600;'>{a['category']}</span> — {a['description']}</li>"
        for _, a in s_achs.iterrows()
    ]) or "<li style='color:#64748B;'>No co-curricular awards logged for the current semester.</li>"

    cgpa_delta = round(float(s_row["pred_cgpa"]) - float(s_row["prev_cgpa"]), 2)
    delta_str = f"{cgpa_delta:+.2f}"
    risk_text = s_row["pred_risk"]
    risk_badge_bg = "#FEE2E2" if "High" in risk_text else ("#FEF3C7" if "Moderate" in risk_text else "#D1FAE5")
    risk_badge_fg = "#991B1B" if "High" in risk_text else ("#92400E" if "Moderate" in risk_text else "#065F46")
    att_eligible = "ELIGIBLE (>= 75%)" if float(s_row["attendance_pct"]) >= 75 else "SHORTAGE ALERT (< 75%)"

    return f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <title>F-A-L-T-U Official Report Card — {s_row['student_id']}</title>
        <style>
            @page {{ size: A4; margin: 14mm; }}
            body {{
                font-family: 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
                background: #F1F5F9;
                color: #1E293B;
                margin: 0;
                padding: 24px;
            }}
            .print-bar {{
                max-width: 900px;
                margin: 0 auto 16px auto;
                display: flex;
                justify-content: flex-end;
            }}
            .print-btn {{
                background: #1E1B4B;
                color: #FFFFFF;
                border: none;
                padding: 10px 20px;
                border-radius: 8px;
                font-size: 13px;
                font-weight: 600;
                cursor: pointer;
            }}
            .sheet {{
                max-width: 900px;
                margin: 0 auto;
                background: #FFFFFF;
                border: 1px solid #CBD5E1;
                border-top: 6px solid #1E1B4B;
                box-shadow: 0 10px 30px rgba(15, 23, 42, 0.08);
                padding: 36px 40px;
            }}
            .header {{
                display: flex;
                justify-content: space-between;
                align-items: center;
                border-bottom: 2px solid #E2E8F0;
                padding-bottom: 18px;
                margin-bottom: 22px;
            }}
            .univ-title {{
                font-size: 26px;
                font-weight: 800;
                color: #1E1B4B;
                letter-spacing: 0.06em;
                margin: 0;
            }}
            .univ-sub {{
                font-size: 13px;
                color: #475569;
                font-weight: 600;
                margin-top: 2px;
            }}
            .doc-tag {{
                text-align: right;
            }}
            .doc-tag span {{
                display: inline-block;
                background: #FEF3C7;
                color: #92400E;
                border: 1px solid #F59E0B;
                padding: 4px 12px;
                border-radius: 4px;
                font-size: 11px;
                font-weight: 700;
                letter-spacing: 0.05em;
            }}
            .info-grid {{
                display: grid;
                grid-template-columns: 1fr 1fr;
                gap: 10px 24px;
                background: #F8FAFC;
                border: 1px solid #E2E8F0;
                border-radius: 8px;
                padding: 16px 20px;
                margin-bottom: 22px;
                font-size: 13px;
            }}
            .info-row {{ display: flex; justify-content: space-between; border-bottom: 1px dashed #E2E8F0; padding-bottom: 4px; }}
            .info-lbl {{ color: #64748B; font-weight: 600; }}
            .info-val {{ color: #0F172A; font-weight: 700; }}
            .kpi-grid {{
                display: grid;
                grid-template-columns: repeat(4, 1fr);
                gap: 14px;
                margin-bottom: 24px;
            }}
            .kpi-box {{
                border: 1px solid #E2E8F0;
                border-radius: 8px;
                padding: 14px;
                background: #FFFFFF;
            }}
            .kpi-title {{ font-size: 11px; text-transform: uppercase; color: #64748B; font-weight: 700; letter-spacing: 0.04em; }}
            .kpi-num {{ font-size: 22px; font-weight: 800; color: #1E1B4B; margin: 4px 0; }}
            .kpi-note {{ font-size: 11px; color: #475569; }}
            h3.sec-head {{
                font-size: 14px;
                text-transform: uppercase;
                letter-spacing: 0.05em;
                color: #1E1B4B;
                border-left: 4px solid #D97706;
                padding-left: 10px;
                margin: 22px 0 12px 0;
            }}
            table {{
                width: 100%;
                border-collapse: collapse;
                font-size: 12.5px;
                margin-bottom: 22px;
            }}
            th {{
                background: #1E1B4B;
                color: #FFFFFF;
                text-align: left;
                padding: 10px 10px;
                font-weight: 600;
                font-size: 11.5px;
                text-transform: uppercase;
            }}
            td {{
                padding: 10px 10px;
                border-bottom: 1px solid #E2E8F0;
            }}
            tr:nth-child(even) {{ background: #F8FAFC; }}
            .advisor-box {{
                background: #EFF6FF;
                border: 1px solid #BFDBFE;
                border-left: 4px solid #2563EB;
                border-radius: 6px;
                padding: 14px 18px;
                font-size: 13px;
                color: #1E3A8A;
                margin-bottom: 20px;
            }}
            .signatures {{
                display: flex;
                justify-content: space-between;
                margin-top: 44px;
                padding-top: 14px;
                border-top: 1px solid #CBD5E1;
                font-size: 12px;
                color: #475569;
            }}
            .sig-block {{ text-align: center; width: 220px; }}
            .sig-line {{ border-top: 1px solid #64748B; margin-bottom: 6px; }}
            @media print {{
                body {{ background: #FFFFFF; padding: 0; }}
                .print-bar {{ display: none; }}
                .sheet {{ box-shadow: none; border: 1px solid #94A3B8; }}
            }}
        </style>
    </head>
    <body>
        <div class="print-bar">
            <button class="print-btn" onclick="window.print()">🖨️ Print / Save Official Transcript as PDF</button>
        </div>

        <div class="sheet">
            <div class="header">
                <div>
                    <h1 class="univ-title">F-A-L-T-U</h1>
                    <div class="univ-sub">FAKIRCHAND AND LAKIRCHAND TRUST UNIVERSITY</div>
                    <div style="font-size:11.5px; color:#64748B; margin-top:2px;">Office of the Controller of Examinations &amp; Academic Analytics</div>
                </div>
                <div class="doc-tag">
                    <span>OFFICIAL STATEMENT OF MARKS</span>
                    <div style="font-size:11px; color:#64748B; margin-top:6px;">Transcript ID: <b>AKATSUKI/2026/{s_row['student_id']}</b></div>
                </div>
            </div>

            <div class="info-grid">
                <div class="info-row"><span class="info-lbl">Student Name:</span><span class="info-val">{s_row['name']}</span></div>
                <div class="info-row"><span class="info-lbl">Roll Number:</span><span class="info-val">{s_row['student_id']}</span></div>
                <div class="info-row"><span class="info-lbl">Department:</span><span class="info-val">{s_row['dept_name']} ({s_row['dept_code']})</span></div>
                <div class="info-row"><span class="info-lbl">Academic Year / Sem:</span><span class="info-val">{s_row['year_of_study']} (Semester {int(s_row['semester'])})</span></div>
                <div class="info-row"><span class="info-lbl">Head of Department:</span><span class="info-val">{s_row['hod_name']}</span></div>
                <div class="info-row"><span class="info-lbl">Exam Eligibility:</span><span class="info-val">{att_eligible}</span></div>
            </div>

            <div class="kpi-grid">
                <div class="kpi-box">
                    <div class="kpi-title">Previous CGPA</div>
                    <div class="kpi-num">{float(s_row['prev_cgpa']):.2f} <span style="font-size:12px; color:#64748B;">/ 10</span></div>
                    <div class="kpi-note">Verified Prior Record</div>
                </div>
                <div class="kpi-box">
                    <div class="kpi-title">Predicted Final CGPA</div>
                    <div class="kpi-num">{float(s_row['pred_cgpa']):.2f} <span style="font-size:12px; color:#64748B;">/ 10</span></div>
                    <div class="kpi-note">Projected Shift: <b>{delta_str}</b></div>
                </div>
                <div class="kpi-box">
                    <div class="kpi-title">Overall Attendance</div>
                    <div class="kpi-num">{float(s_row['attendance_pct']):.1f}%</div>
                    <div class="kpi-note">University Min: 75.0%</div>
                </div>
                <div class="kpi-box">
                    <div class="kpi-title">AI Risk &amp; Persona</div>
                    <div style="margin:6px 0;">
                        <span style="background:{risk_badge_bg}; color:{risk_badge_fg}; padding:3px 8px; border-radius:4px; font-size:11px; font-weight:700;">{risk_text}</span>
                    </div>
                    <div class="kpi-note">{s_row['persona']}</div>
                </div>
            </div>

            <h3 class="sec-head">Subject-Wise Continuous Assessment &amp; Attendance</h3>
            <table>
                <thead>
                    <tr>
                        <th>Code</th>
                        <th>Subject &amp; Faculty</th>
                        <th style="width:140px;">Attendance</th>
                        <th style="text-align:center;">Int 1</th>
                        <th style="text-align:center;">Int 2</th>
                        <th style="text-align:center;">Lab</th>
                        <th style="text-align:center;">Assign</th>
                        <th style="text-align:center;">Total</th>
                        <th style="text-align:center;">Grade</th>
                    </tr>
                </thead>
                <tbody>
                    {subj_rows}
                </tbody>
            </table>

            <div class="advisor-box">
                <strong>AI Academic Diagnostic Summary:</strong>
                Student is classified under the <b>{s_row['persona']}</b> behavioral cohort with a projected final CGPA of <b>{float(s_row['pred_cgpa']):.2f}</b>.
                Continuous internal scores and attendance compliance are tracked live via the F-A-L-T-U Academic Intelligence Engine (<code>akatsuki.db</code>).
            </div>

            <h3 class="sec-head">Verified Co-Curricular &amp; Academic Achievements</h3>
            <ul style="font-size:13px; padding-left:20px; margin-bottom:24px;">
                {ach_items}
            </ul>

            <div class="signatures">
                <div class="sig-block">
                    <div class="sig-line"></div>
                    <b>{s_row['hod_name']}</b><br>Head of Department ({s_row['dept_code']})
                </div>
                <div class="sig-block">
                    <div class="sig-line"></div>
                    <b>Academic Registrar</b><br>F-A-L-T-U Examination Cell
                </div>
                <div class="sig-block">
                    <div class="sig-line"></div>
                    <b>Controller of Examinations</b><br>Fakirchand &amp; Lakirchand Trust Univ.
                </div>
            </div>
        </div>
    </body>
    </html>
    """


def generate_ai_advice(student_row, mode="study_plan"):
    weaknesses = []
    if student_row["attendance_pct"] < 75:
        weaknesses.append(f"Low Attendance ({student_row['attendance_pct']}% vs 75% university minimum)")
    if (student_row["internal_1"] + student_row["internal_2"]) < 30:
        weaknesses.append("Low Internal Assessment scores")
    if student_row["late_submissions"] >= 4:
        weaknesses.append(f"Accumulated Late Submissions ({int(student_row['late_submissions'])} across subjects)")
    if student_row["study_hours_daily"] < 2.5:
        weaknesses.append(f"Low Daily Self-Study ({student_row['study_hours_daily']} hrs/day)")
    if not weaknesses:
        weaknesses.append("Consistent performance — focus on distinction & research/hackathons")

    if mode == "study_plan":
        return f"""### Personalized 7-Day Academic Recovery Plan for {student_row['name']} ({student_row['dept_code']} • {student_row['year_of_study']})
**Detected Priority Areas:** {', '.join(weaknesses)}

- **Days 1–2 (Core Subject Revision):** Review lecture notes and solve previous Internal 1 & 2 papers across your {student_row['dept_code']} core subjects (2 hrs/day).
- **Days 3–4 (Lab & Assignment Clearance):** Complete pending practical records and clear all {int(student_row['late_submissions'])} overdue submissions.
- **Days 5–6 (Focused Study Sprints):** Increase daily self-study from {student_row['study_hours_daily']} hrs to **3.5 hrs** using 50/10 Pomodoro blocks.
- **Day 7 (Mentor Review):** Meet your department faculty mentor and ensure attendance stays above **80%**."""
    else:
        return f"""**Subject:** Academic Progress & Mentoring Alert – {student_row['name']} ({student_row['student_id']} | {student_row['dept_code']} - {student_row['year_of_study']})

Dear Parent / Guardian,

This is an automated early-warning notice from the **Department of {student_row['dept_name']}** (HOD: {student_row['hod_name']}). Our predictive analytics system currently places **{student_row['name']}** ({student_row['year_of_study']}, Semester {int(student_row['semester'])}) in the **{student_row['pred_risk']}** tier with a projected CGPA of **{student_row['pred_cgpa']}**.

**Key Metrics Summary:**
- Overall Attendance: {student_row['attendance_pct']}%
- Average Internal Marks: {student_row['internal_1'] + student_row['internal_2']}/50
- Total Late Submissions: {int(student_row['late_submissions'])}
- Verified Co-Curricular Achievements: {int(student_row['achievements_count'])}

We have scheduled a faculty mentoring session this week to support {student_row['name']}'s academic recovery.

Warm regards,  
**{student_row['hod_name']}**  
Head of Department ({student_row['dept_code']})"""


# --- SESSION STATE ---
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
    st.session_state.role = None
    st.session_state.entity_id = None
if "show_landing" not in st.session_state:
    st.session_state.show_landing = True

depts_df, teachers_df, students_df, records_df, achievements_df, mentoring_df = load_hierarchy_data()

# =========================================================
# 0. UNIVERSITY FRONT PAGE (BEFORE AUTHENTICATION)
# =========================================================
if not st.session_state.logged_in and st.session_state.show_landing:
    render_front_page(depts_df, teachers_df, students_df)
    st.stop()

# =========================================================
# HIERARCHICAL ROLE LOGIN (CENTERED GLASSMORPHIC GATEWAY)
# =========================================================
if not st.session_state.logged_in:
    st.markdown("<br>", unsafe_allow_html=True)
    col1, col2, col3 = st.columns([0.95, 1.4, 0.95])
    with col2:
        st.markdown("""
        <div class="univ-brand-box">
            <span class="univ-crest">🏛️</span>
            <div class="univ-acronym">F-A-L-T-U</div>
            <div class="univ-fullname">Fakirchand and Lakirchand Trust University</div>
            <div class="univ-divider"></div>
        </div>
        """, unsafe_allow_html=True)

        with st.container(border=True):
            st.markdown("<div style='text-align:center; color:#94A3B8; font-size:13px; font-weight:600; letter-spacing:0.06em; text-transform:uppercase; margin-bottom:10px;'>Unified Academic Intelligence Portal</div>", unsafe_allow_html=True)

            role = st.selectbox(
                "Select Hierarchy Access Level",
                [
                    "🏛️ University Main Admin (All Departments)",
                    "👔 Department HOD (BCA / BBA / BCom / BSc / BTech)",
                    "👩‍🏫 Subject Teacher (Marks, Attendance & Achievements)",
                    "🎓 Student Portal (Personal Analytics & Achievements)"
                ]
            )

            if role.startswith("🏛️"):
                admin_id = st.text_input("Admin ID", value="UNIV_DEAN_01")
                admin_pwd = st.text_input("Password", type="password", value="admin@2026")
                st.markdown("<div style='height:6px;'></div>", unsafe_allow_html=True)
                if st.button("Enter University Main Console →", width="stretch", type="primary"):
                    if verify_user(admin_id, "Main Admin", admin_pwd):
                        st.session_state.logged_in = True
                        st.session_state.role = "Main Admin"
                        st.session_state.entity_id = admin_id
                        st.rerun()
                    else:
                        st.error("Invalid Main Admin credentials. (Default: UNIV_DEAN_01 / admin@2026)")

            elif role.startswith("👔"):
                hod_options = (depts_df["dept_code"] + " — " + depts_df["hod_name"] + " (" + depts_df["dept_name"] + ")").tolist()
                sel_hod = st.selectbox("Select Department HOD", hod_options)
                hod_pwd = st.text_input("Password", type="password", value="hod@123")
                st.markdown("<div style='height:6px;'></div>", unsafe_allow_html=True)
                if st.button("Enter HOD Sub-Database →", width="stretch", type="primary"):
                    dept_id = sel_hod.split(" — ")[0]
                    if verify_user(dept_id, "HOD", hod_pwd):
                        st.session_state.logged_in = True
                        st.session_state.role = "HOD"
                        st.session_state.entity_id = dept_id
                        st.rerun()
                    else:
                        st.error("Invalid HOD password. (Default: hod@123)")

            elif role.startswith("👩‍🏫"):
                tch_options = (teachers_df["teacher_id"] + " — " + teachers_df["teacher_name"] + " [" + teachers_df["dept_code"] + ": " + teachers_df["subject_name"] + "]").tolist()
                sel_tch = st.selectbox("Select Subject Teacher", tch_options)
                tch_pwd = st.text_input("Password", type="password", value="teacher@123")
                st.markdown("<div style='height:6px;'></div>", unsafe_allow_html=True)
                if st.button("Enter Faculty Workspace →", width="stretch", type="primary"):
                    tch_id = sel_tch.split(" — ")[0]
                    if verify_user(tch_id, "Teacher", tch_pwd):
                        st.session_state.logged_in = True
                        st.session_state.role = "Teacher"
                        st.session_state.entity_id = tch_id
                        st.rerun()
                    else:
                        st.error("Invalid Teacher password. (Default: teacher@123)")

            else:
                c_d, c_y = st.columns(2)
                dept_filter = c_d.selectbox("Department", ["ALL"] + depts_df["dept_code"].tolist())
                year_filter = c_y.selectbox("Year", ["ALL", "1st Year", "2nd Year", "3rd Year"])
                sub_students = students_df.copy()
                if dept_filter != "ALL":
                    sub_students = sub_students[sub_students["dept_code"] == dept_filter]
                if year_filter != "ALL":
                    sub_students = sub_students[sub_students["year_of_study"] == year_filter]
                stu_options = (sub_students["student_id"] + " — " + sub_students["name"] + " (" + sub_students["year_of_study"] + ")").tolist()
                sel_stu = st.selectbox("Select Student", stu_options)
                stu_pwd = st.text_input("Password", type="password", value="student@123")
                st.markdown("<div style='height:6px;'></div>", unsafe_allow_html=True)
                if st.button("Enter Student Portal →", width="stretch", type="primary"):
                    stu_id = sel_stu.split(" — ")[0]
                    if verify_user(stu_id, "Student", stu_pwd):
                        st.session_state.logged_in = True
                        st.session_state.role = "Student"
                        st.session_state.entity_id = stu_id
                        st.rerun()
                    else:
                        st.error("Invalid Student password. (Default: student@123)")

            st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
            if st.button("← Back to Front Page", width="stretch"):
                st.session_state.show_landing = True
                st.rerun()

    st.stop()

# =========================================================
# SIDEBAR NAVIGATION
# =========================================================
with st.sidebar:
    st.markdown("### 🏛️ F-A-L-T-U")
    st.caption("Fakirchand and Lakirchand Trust University")
    st.caption(f"Access: **{st.session_state.role}** • `{st.session_state.entity_id}`")
    st.divider()

    if st.session_state.role == "Main Admin":
        page = st.radio("University Console", [
            "🌳 Database Tree Explorer",
            "📊 Cross-Department & Heatmap",
            "🔎 Student 360° Search & Report",
            "✏️ Update Any Name",
            "🧠 XAI & What-If Simulator",
            "⚙️ Live ML Model Retrainer"
        ])
    elif st.session_state.role == "HOD":
        page = st.radio("HOD Console", [
            "🏢 Department Overview & Toppers",
            "🩺 Remedial Cohorts & Mentoring",
            "➕ Enroll New Student",
            "🔎 Student 360° Search & Report",
            "👩‍🏫 Faculty & Subject Matrix",
            "🧠 XAI & What-If Simulator"
        ])
    elif st.session_state.role == "Teacher":
        page = st.radio("Teacher Workspace", [
            "📋 Subject Roster (Click to Inspect)",
            "✏️ Update Marks & Attendance",
            "📤 Bulk CSV Marks Upload",
            "🏆 Award Student Achievement",
            "🤝 Schedule Student Mentoring",
            "📝 Subject Notes Manager"
        ])
    else:
        page = st.radio("Student Portal", [
            "🎯 My Academic Profile",
            "📝 Subject Notes",
            "📝 Exam Readiness & Quiz",
            "🤖 360° AI Mentor & Project Hub",
            "🤝 My Mentor Action Plans",
            "🏆 My Achievements & Transcript",
            "🎛️ What-If CGPA Simulator"
        ])

    st.divider()
    st.markdown("#### 🤖 FALTU Copilot")
    copilot_mode_ui = st.radio(
        "Execution Mode",
        ["Auto (Online Boost + Offline)", "Offline Local Only"],
        key="copilot_exec_mode",
    )
    gemini_key_input = st.text_input(
        "Gemini API Key (Optional)",
        value=os.environ.get("GEMINI_API_KEY", ""),
        type="password",
        key="gemini_api_key_input",
    )
    st.session_state["fast_model_id"] = DEFAULT_FAST_DIR
    st.session_state["active_agent_model"] = (
        "FORCE_OFFLINE" if copilot_mode_ui == "Offline Local Only" else "AUTO_HYBRID"
    )
    st.session_state["gemini_api_key"] = gemini_key_input.strip()
    st.caption(f"Local Fallback: `{os.path.basename(DEFAULT_FAST_DIR.rstrip('/\\\\'))}`")

    if st.button("Clear Model Cache", width="stretch"):
        st.cache_data.clear()
        st.cache_resource.clear()
        st.rerun()

    st.divider()
    if st.button("Switch Role / Logout", width="stretch"):
        st.session_state.logged_in = False
        st.rerun()

# =========================================================
# 1. MAIN UNIVERSITY ADMIN VIEWS
# =========================================================
if st.session_state.role == "Main Admin":
    if page == "🌳 Database Tree Explorer":
        render_hero("🌳 F-A-L-T-U Relational Database Tree", "Main Database → 5 Department HODs → 15 Subject Faculty → 702 Unique Students")

        k1, k2, k3, k4, k5 = st.columns(5)
        with k1: render_kpi("Departments", len(depts_df), "5 HOD Sub-Bases")
        with k2: render_kpi("Faculty", len(teachers_df), "15 Core Subjects", "green")
        with k3: render_kpi("Students", len(students_df), "1st / 2nd / 3rd Yr", "green")
        with k4: render_kpi("Subject Records", len(records_df), "Live SQLite 3NF", "amber")
        with k5: render_kpi("Mentoring Logs", len(mentoring_df), "Active Interventions")

        st.markdown("<br>", unsafe_allow_html=True)
        tree_df = students_df.merge(teachers_df[["dept_code", "teacher_name", "subject_name"]], on="dept_code")
        tree_summary = tree_df.groupby(["dept_code", "hod_name", "teacher_name", "subject_name"]).size().reset_index(name="student_count")
        fig_tree = px.sunburst(
            tree_summary,
            path=["dept_code", "hod_name", "teacher_name", "subject_name"],
            values="student_count",
            title="Interactive Hierarchy Tree: Department → HOD → Teacher → Subject"
        )
        st.plotly_chart(style_plotly(fig_tree), width="stretch")

        st.subheader("Interactive Drill-Down Browser (Click any row to inspect 360° Dossier)")
        sel_dept = st.selectbox("1️⃣ Select Department Sub-Base (HOD)", depts_df["dept_code"] + " - " + depts_df["hod_name"])
        d_code = sel_dept.split(" - ")[0]

        dept_teachers = teachers_df[teachers_df["dept_code"] == d_code]
        sel_tch = st.selectbox("2️⃣ Select Teacher Sub-Base (Subject)", dept_teachers["teacher_id"] + " - " + dept_teachers["teacher_name"] + " (" + dept_teachers["subject_name"] + ")")
        t_id = sel_tch.split(" - ")[0]

        sub_roster = records_df[records_df["teacher_id"] == t_id].merge(
            students_df[["student_id", "name", "year_of_study", "semester", "pred_cgpa", "pred_risk", "achievements_count"]],
            on="student_id"
        )
        event = st.dataframe(
            sub_roster[["student_id", "name", "year_of_study", "semester", "attendance_pct", "internal_1", "internal_2", "lab_score", "assignment_score", "achievements_count", "pred_cgpa", "pred_risk"]],
            width="stretch",
            hide_index=True,
            on_select="rerun",
            selection_mode="single-row"
        )
        if event and event.selection.rows:
            clicked_sid = sub_roster.iloc[event.selection.rows[0]]["student_id"]
            s_r = students_df[students_df["student_id"] == clicked_sid].iloc[0]
            s_sub = records_df[records_df["student_id"] == clicked_sid]
            s_ac = achievements_df[achievements_df["student_id"] == clicked_sid]
            show_student_drawer(s_r, s_sub, s_ac)

    elif page == "📊 Cross-Department & Heatmap":
        render_hero("📊 Cross-Department & Subject Difficulty Intelligence", "Compare intake strength, risk ratios, and subject bottlenecks across all 5 streams")

        dept_summary = students_df.groupby(["dept_code", "dept_name", "hod_name"]).agg(
            Total_Students=("student_id", "count"),
            Avg_Predicted_CGPA=("pred_cgpa", "mean"),
            Avg_Attendance=("attendance_pct", "mean"),
            High_Risk_Students=("pred_risk_code", lambda s: (s == 2).sum()),
            Total_Achievements=("achievements_count", "sum")
        ).reset_index()
        dept_summary["Avg_Predicted_CGPA"] = dept_summary["Avg_Predicted_CGPA"].round(2)
        dept_summary["Avg_Attendance"] = dept_summary["Avg_Attendance"].round(1)
        st.dataframe(dept_summary, width="stretch", hide_index=True)

        c1, c2 = st.columns(2)
        with c1:
            yr_counts = students_df.groupby(["dept_code", "year_of_study"]).size().reset_index(name="Students")
            fig_yr = px.bar(
                yr_counts, x="dept_code", y="Students", color="year_of_study", barmode="group",
                text="Students", title="Student Strength by Department & Year"
            )
            st.plotly_chart(style_plotly(fig_yr), width="stretch")
        with c2:
            fig_risk = px.bar(students_df, x="dept_code", color="pred_risk", barmode="group", color_discrete_map=RISK_COLORS, title="Risk Tier Distribution Across Departments")
            st.plotly_chart(style_plotly(fig_risk), width="stretch")

        st.subheader("🔥 Subject Difficulty & Engagement Heatmap (All 15 Courses)")
        sub_heat = records_df.merge(teachers_df[["teacher_id", "dept_code"]], on="teacher_id").groupby(["dept_code", "subject_name"]).agg(
            Attendance=("attendance_pct", "mean"),
            Internal_1=("internal_1", "mean"),
            Internal_2=("internal_2", "mean"),
            Lab_Score=("lab_score", "mean")
        ).reset_index().round(1)
        heat_matrix = sub_heat.set_index("subject_name")[["Attendance", "Internal_1", "Internal_2", "Lab_Score"]]
        fig_hm = px.imshow(heat_matrix, text_auto=True, color_continuous_scale="RdYlGn", aspect="auto", title="Subject-Wise Average Performance Heatmap")
        st.plotly_chart(style_plotly(fig_hm), width="stretch")

    elif page == "✏️ Update Any Name":
        render_hero("✏️ University Directory Name Editor", "Update any Student, Subject Teacher, or Department HOD name across all tables and login credentials")

        if "name_updated_msg" in st.session_state:
            st.success(st.session_state.pop("name_updated_msg"))

        entity_type = st.radio("Select Record Type to Rename", ["Student", "Teacher", "HOD"], horizontal=True)

        if entity_type == "Student":
            search_txt = st.text_input("Filter Student by Name or Roll Number", placeholder="Type name or Roll ID...")
            sub_s = students_df[
                students_df["name"].str.contains(search_txt, case=False, na=False) |
                students_df["student_id"].str.contains(search_txt, case=False, na=False)
            ] if search_txt.strip() else students_df
            options = (sub_s["student_id"] + " — " + sub_s["name"] + " (" + sub_s["dept_code"] + " • " + sub_s["year_of_study"] + ")").tolist()
            selected = st.selectbox("Select Student", options)
            target_id = selected.split(" — ")[0]
            current_name = students_df[students_df["student_id"] == target_id].iloc[0]["name"]

        elif entity_type == "Teacher":
            options = (teachers_df["teacher_id"] + " — " + teachers_df["teacher_name"] + " [" + teachers_df["dept_code"] + ": " + teachers_df["subject_name"] + "]").tolist()
            selected = st.selectbox("Select Teacher", options)
            target_id = selected.split(" — ")[0]
            current_name = teachers_df[teachers_df["teacher_id"] == target_id].iloc[0]["teacher_name"]

        else:
            options = (depts_df["dept_code"] + " — " + depts_df["hod_name"] + " (" + depts_df["dept_name"] + ")").tolist()
            selected = st.selectbox("Select Department HOD", options)
            target_id = selected.split(" — ")[0]
            current_name = depts_df[depts_df["dept_code"] == target_id].iloc[0]["hod_name"]

        with st.form("rename_entity_form"):
            new_name_input = st.text_input("New Full Name", value=current_name)
            if st.form_submit_button("Save Updated Name to Database", type="primary"):
                ok, msg = update_entity_name(entity_type, target_id, new_name_input)
                if ok:
                    st.cache_data.clear()
                    st.session_state["name_updated_msg"] = msg
                    st.rerun()
                else:
                    st.error(msg)

    elif page == "⚙️ Live ML Model Retrainer":
        render_hero("⚙️ MLOps: Live Model Retraining & Drift Monitor", "Retrain XGBoost Classifier, XGBoost Regressor, K-Means & SHAP on live SQLite records")
        st.write("Whenever teachers update marks or attendance in SQLite, run a live training cycle here to refresh `spas_ml_bundle.pkl` with the latest university distribution.")

        if st.button("🚀 Retrain ML Models on Live University Database", type="primary"):
            with st.spinner("Extracting live SQLite aggregates and fitting XGBoost + K-Means + SHAP..."):
                df_live = students_df.copy()
                raw_target = (
                    0.28 * df_live["prev_cgpa"] +
                    0.10 * ((df_live["internal_1"] + df_live["internal_2"]) / 50 * 10) +
                    0.12 * (df_live["lab_score"] / 25 * 10) +
                    0.15 * (df_live["attendance_pct"] / 10) +
                    0.10 * df_live["assignment_score"] +
                    0.10 * np.clip(df_live["study_hours_daily"] * 1.4, 0, 10) +
                    0.08 * np.clip(df_live["lms_logins_weekly"] / 2.2, 0, 10) -
                    0.18 * (df_live["late_submissions"] / 3.0) + 0.6
                )
                y_reg = np.clip(raw_target, 3.5, 10.0)
                y_cls = np.where((y_reg < 5.8) | (df_live["attendance_pct"] < 65), 2,
                        np.where((y_reg < 7.0) | (df_live["attendance_pct"] < 75), 1, 0))

                X = df_live[FEATURES]
                X_tr, X_te, yc_tr, yc_te, yr_tr, yr_te = train_test_split(X, y_cls, y_reg, test_size=0.2, random_state=42, stratify=y_cls)

                new_clf = XGBClassifier(n_estimators=150, max_depth=4, learning_rate=0.08, random_state=42).fit(X_tr, yc_tr)
                new_reg = XGBRegressor(n_estimators=150, max_depth=4, learning_rate=0.08, random_state=42).fit(X_tr, yr_tr)
                new_scaler = StandardScaler()
                X_sc = new_scaler.fit_transform(X)
                new_km = KMeans(n_clusters=4, random_state=42, n_init=10).fit(X_sc)

                df_live["tmp_c"] = new_km.labels_
                df_live["tmp_y"] = y_reg
                order = df_live.groupby("tmp_c")[["tmp_y", "attendance_pct"]].mean().sort_values(by=["tmp_y", "attendance_pct"], ascending=False).index.tolist()
                new_pmap = {
                    order[0]: "Consistent High Achiever",
                    order[1]: "Steady Performer",
                    order[2]: "Potential / Low Engagement",
                    order[3]: "Critical At-Risk"
                }
                new_exp = shap.TreeExplainer(new_reg)

                joblib.dump({
                    "classifier": new_clf, "regressor": new_reg, "scaler": new_scaler,
                    "kmeans": new_km, "persona_map": new_pmap, "explainer": new_exp, "features": FEATURES
                }, BUNDLE_PATH)
                st.cache_resource.clear()
                st.cache_data.clear()

                c_preds = new_clf.predict(X_te)
                r_preds = new_reg.predict(X_te)
                m1, m2, m3 = st.columns(3)
                with m1: render_kpi("Updated Classifier Accuracy", f"{accuracy_score(yc_te, c_preds):.2%}", f"F1: {f1_score(yc_te, c_preds, average='weighted'):.4f}", "green")
                with m2: render_kpi("Updated CGPA RMSE", f"{np.sqrt(mean_squared_error(yr_te, r_preds)):.4f}", f"R²: {r2_score(yr_te, r_preds):.4f}", "green")
                with m3: render_kpi("Training Records", len(df_live), "Saved to spas_ml_bundle.pkl", "amber")
                st.success("Live ML pipeline retrained and saved! Reloading updated model weights...")

# =========================================================
# 2. DEPARTMENT HOD VIEWS
# =========================================================
if st.session_state.role == "HOD":
    dept_code = st.session_state.entity_id
    dept_info = depts_df[depts_df["dept_code"] == dept_code].iloc[0]
    dept_students_all = students_df[students_df["dept_code"] == dept_code]
    dept_teachers = teachers_df[teachers_df["dept_code"] == dept_code]

    if page == "🏢 Department Overview & Toppers":
        render_hero(f"🏢 {dept_info['dept_name']} ({dept_code})", f"Head of Department: {dept_info['hod_name']} • {dept_info['hod_email']}")

        yr_sel = st.selectbox("Filter Cohort by Year", ["All Years", "1st Year", "2nd Year", "3rd Year"])
        dept_students = dept_students_all if yr_sel == "All Years" else dept_students_all[dept_students_all["year_of_study"] == yr_sel]

        k1, k2, k3, k4 = st.columns(4)
        hr_cnt = int((dept_students["pred_risk_code"] == 2).sum())
        with k1: render_kpi("Cohort Strength", len(dept_students), f"{yr_sel}")
        with k2: render_kpi("Predicted Avg CGPA", f"{dept_students['pred_cgpa'].mean():.2f}", "10-Point Scale", "green")
        with k3: render_kpi("High-Risk Alerts", hr_cnt, f"{hr_cnt/len(dept_students):.1%} of cohort", "red")
        with k4: render_kpi("Achievements", int(dept_students["achievements_count"].sum()), "Verified Awards", "amber")

        st.markdown("<br>", unsafe_allow_html=True)
        st.subheader(f"🏆 {dept_code} Top 3 Academic & Co-Curricular Leaders ({yr_sel})")
        top3 = dept_students.sort_values(by=["pred_cgpa", "achievements_count"], ascending=False).head(3)
        medals = ["🥇 Rank #1", "🥈 Rank #2", "🥉 Rank #3"]
        p_cols = st.columns(3)
        for idx, (_, top_s) in enumerate(top3.iterrows()):
            with p_cols[idx]:
                st.markdown(f"""
                <div class="podium-card">
                    <div style="color:#FACC15; font-weight:700; font-size:14px;">{medals[idx]}</div>
                    <div style="font-size:20px; font-weight:800; color:#F8FAFC; margin:6px 0;">{top_s['name']}</div>
                    <div style="color:#94A3B8; font-size:13px;">{top_s['student_id']} • {top_s['year_of_study']}</div>
                    <div style="margin-top:10px; font-size:16px; color:#34D399; font-weight:700;">CGPA: {top_s['pred_cgpa']} | 🏆 {top_s['achievements_count']} Awards</div>
                </div>
                """, unsafe_allow_html=True)

        st.divider()
        c1, c2 = st.columns(2)
        with c1:
            rc = dept_students["pred_risk"].value_counts().reset_index()
            rc.columns = ["Risk", "Count"]
            fig_p = px.pie(rc, names="Risk", values="Count", hole=0.55, color="Risk", color_discrete_map=RISK_COLORS, title=f"{dept_code} Risk Distribution")
            st.plotly_chart(style_plotly(fig_p), width="stretch")
        with c2:
            fig_s = px.scatter(dept_students, x="attendance_pct", y="pred_cgpa", color="persona", hover_data=["student_id", "name", "year_of_study"], title=f"{dept_code} Behavioral Personas (K-Means)")
            st.plotly_chart(style_plotly(fig_s), width="stretch")

        st.subheader(f"🚨 {dept_code} Student Watchlist (Click any row to open 360° Drawer)")
        watchlist = dept_students.sort_values(by="pred_cgpa").reset_index(drop=True)
        ev = st.dataframe(
            watchlist[["student_id", "name", "year_of_study", "semester", "attendance_pct", "internal_1", "internal_2", "achievements_count", "pred_cgpa", "pred_risk", "persona"]],
            width="stretch",
            hide_index=True,
            on_select="rerun",
            selection_mode="single-row"
        )
        if ev and ev.selection.rows:
            sel_sid = watchlist.iloc[ev.selection.rows[0]]["student_id"]
            show_student_drawer(
                students_df[students_df["student_id"] == sel_sid].iloc[0],
                records_df[records_df["student_id"] == sel_sid],
                achievements_df[achievements_df["student_id"] == sel_sid]
            )

    elif page == "🩺 Remedial Cohorts & Mentoring":
        render_hero(f"🩺 {dept_code} AI Remedial Cohort Grouping & Mentoring Tracker", "Root-cause clustering of at-risk students + live HOD counseling assignment")

        att_lag = dept_students_all[dept_students_all["attendance_pct"] < 75]
        marks_lag = dept_students_all[(dept_students_all["internal_1"] + dept_students_all["internal_2"]) < 30]
        late_lag = dept_students_all[dept_students_all["late_submissions"] >= 5]

        c1, c2, c3 = st.columns(3)
        with c1: render_kpi("Attendance Shortage (<75%)", len(att_lag), "Requires Condonation Warning", "red")
        with c2: render_kpi("Internal Marks Lag (<30/50)", len(marks_lag), "Remedial Bridge Classes", "amber")
        with c3: render_kpi("Assignment Backlog (5+ Late)", len(late_lag), "Deadline Accountability", "amber")

        st.divider()
        col_left, col_right = st.columns([1.1, 1.2])
        with col_left:
            st.subheader("➕ Assign 1-on-1 HOD Mentoring Session")
            sel_s = st.selectbox("Select Student", dept_students_all["student_id"] + " - " + dept_students_all["name"] + " (" + dept_students_all["year_of_study"] + ")")
            target_sid = sel_s.split(" - ")[0]
            focus = st.selectbox("Primary Intervention Focus", ["Attendance Recovery (<75%)", "Internal Assessment Remedial", "Assignment & Lab Catch-Up", "Comprehensive Academic Probation"])
            plan_txt = st.text_area("Actionable Mentor Instructions", value="Attend 100% of lectures for the next 3 weeks and complete weekly problem sheets.")
            t_date = st.date_input("Target Review Date", value=date.today() + timedelta(days=14))
            if st.button("Assign & Save Mentoring Plan", type="primary"):
                conn = get_connection()
                conn.execute(
                    "INSERT INTO mentoring_logs (student_id, mentor_id, mentor_name, focus_area, action_plan, target_date, status) VALUES (?, ?, ?, ?, ?, ?, 'Scheduled')",
                    (target_sid, dept_info["hod_id"], dept_info["hod_name"], focus, plan_txt, str(t_date))
                )
                conn.commit()
                conn.close()
                st.cache_data.clear()
                st.success("Mentoring session logged in database and pushed to Student Portal!")
                st.rerun()

        with col_right:
            st.subheader("📋 Active Department Mentoring Logs")
            dept_logs = mentoring_df[mentoring_df["student_id"].isin(dept_students_all["student_id"])].merge(
                dept_students_all[["student_id", "name", "year_of_study"]], on="student_id"
            )
            if dept_logs.empty:
                st.info("No mentoring sessions logged for this department yet.")
            else:
                st.dataframe(dept_logs[["log_id", "student_id", "name", "year_of_study", "mentor_name", "focus_area", "target_date", "status"]], width="stretch", hide_index=True)

            st.subheader("✉️ Quick Parent Warning Email Generator")
            row_sel = dept_students_all[dept_students_all["student_id"] == target_sid].iloc[0]
            if st.button("Draft Parent Warning Email for Selected Student"):
                st.markdown(generate_ai_advice(row_sel, mode="email"))

    elif page == "👩‍🏫 Faculty & Subject Matrix":
        render_hero(f"👩‍🏫 {dept_code} Faculty & Subject Matrix", "Subject-level attendance and assessment averages across department courses")
        dept_records = records_df[records_df["teacher_id"].isin(dept_teachers["teacher_id"])].merge(dept_teachers, on=["teacher_id", "subject_code", "subject_name"])
        sub_stats = dept_records.groupby(["teacher_id", "teacher_name", "subject_code", "subject_name"]).agg(
            Avg_Attendance=("attendance_pct", "mean"),
            Avg_Internal_1=("internal_1", "mean"),
            Avg_Internal_2=("internal_2", "mean"),
            Avg_Lab=("lab_score", "mean"),
            Total_Late_Submissions=("late_submissions", "sum")
        ).reset_index().round(2)
        st.dataframe(sub_stats, width="stretch", hide_index=True)

    elif page == "➕ Enroll New Student":
        render_hero(f"➕ New Student Admission & Onboarding ({dept_code})", "Auto-generates Roll Number, creates subject records across department faculty, and provisions SHA-256 login")
        with st.form("enroll_student_form"):
            c1, c2, c3 = st.columns(3)
            s_name = c1.text_input("Full Student Name", placeholder="e.g., Ratan Tata Jr")
            s_year = c2.selectbox("Academic Year", ["1st Year", "2nd Year", "3rd Year"])
            sem_map = {"1st Year": [1, 2], "2nd Year": [3, 4], "3rd Year": [5, 6]}
            s_sem = c3.selectbox("Current Semester", sem_map[s_year])

            c4, c5, c6 = st.columns(3)
            s_cgpa = c4.number_input("Entry / Previous CGPA", 4.0, 10.0, 7.5, step=0.1)
            s_study = c5.number_input("Daily Self-Study Hours", 0.5, 8.0, 3.0, step=0.5)
            s_lms = c6.number_input("Weekly LMS Logins", 0, 30, 10)

            if st.form_submit_button("Enroll Student & Provision Portal Access", type="primary"):
                if not s_name.strip():
                    st.error("Please enter the student's full name.")
                else:
                    created_id = enroll_new_student(s_name, dept_code, s_year, s_sem, s_cgpa, s_study, s_lms)
                    st.cache_data.clear()
                    st.success(f"Enrolled **{s_name}** with Roll Number **`{created_id}`**! Default login password: `student@123`.")
                    st.rerun()

# =========================================================
# SHARED: STUDENT 360° SEARCH & REPORT CARD (ADMIN + HOD)
# =========================================================
if st.session_state.role in ["Main Admin", "HOD"] and page == "🔎 Student 360° Search & Report":
    scope_df = students_df if st.session_state.role == "Main Admin" else students_df[students_df["dept_code"] == st.session_state.entity_id]
    render_hero("🔎 Student 360° Dossier & Official Report Card", "Search any student by name or roll number to inspect full records and export printable report cards")

    search_query = st.text_input("Search by Student Name or Roll Number", placeholder="e.g., Gautam Gulati, Virat Kohli, BCA26_1001...")
    matches = scope_df[
        scope_df["name"].str.contains(search_query, case=False, na=False) |
        scope_df["student_id"].str.contains(search_query, case=False, na=False)
    ] if search_query.strip() else scope_df.head(25)

    if matches.empty:
        st.warning("No matching student found in your access scope.")
    else:
        chosen = st.selectbox("Select Matching Student", matches["student_id"] + " — " + matches["name"] + " (" + matches["dept_code"] + " • " + matches["year_of_study"] + ")")
        sid = chosen.split(" — ")[0]
        s_row = scope_df[scope_df["student_id"] == sid].iloc[0]
        s_subjects = records_df[records_df["student_id"] == sid].merge(teachers_df[["teacher_id", "teacher_name"]], on="teacher_id")
        s_achs = achievements_df[achievements_df["student_id"] == sid]

        k1, k2, k3, k4 = st.columns(4)
        with k1: render_kpi("Predicted CGPA", f"{s_row['pred_cgpa']:.2f}", f"Prev: {s_row['prev_cgpa']}", "green")
        with k2: render_kpi("Attendance", f"{s_row['attendance_pct']}%", "Min Req: 75%", "amber")
        with k3: render_kpi("Risk Tier", s_row["pred_risk"].split(" ")[0], s_row["persona"], "red" if s_row["pred_risk_code"] == 2 else "green")
        with k4: render_kpi("Achievements", len(s_achs), f"{s_row['dept_code']} • {s_row['year_of_study']}")

        st.markdown("<br>", unsafe_allow_html=True)
        report_html = build_printable_report_html(s_row, s_subjects, s_achs)
        st.download_button(
            "📄 Download Official Student Report Card (HTML / Print-to-PDF)",
            data=report_html,
            file_name=f"{sid}_{s_row['name'].replace(' ', '_')}_ReportCard.html",
            mime="text/html",
            type="primary"
        )

        st.subheader("Subject-Wise Breakdown")
        st.dataframe(s_subjects[["subject_code", "subject_name", "teacher_name", "attendance_pct", "internal_1", "internal_2", "lab_score", "assignment_score", "late_submissions"]], width="stretch", hide_index=True)

        st.subheader("Verified Achievements")
        if s_achs.empty:
            st.info("No achievements logged for this student yet.")
        else:
            for _, a in s_achs.iterrows():
                st.success(f"**{a['title']}** ({a['category']}) — {a['description']}")

# =========================================================
# SHARED: XAI & SIMULATOR (MAIN ADMIN + HOD)
# =========================================================
if st.session_state.role in ["Main Admin", "HOD"] and page == "🧠 XAI & What-If Simulator":
    scope_df = students_df if st.session_state.role == "Main Admin" else students_df[students_df["dept_code"] == st.session_state.entity_id]
    render_hero("🧠 Explainable AI (SHAP) & Live What-If Simulator", "Simulate attendance & marks improvements and inspect real-time SHAP feature attributions")

    sel = st.selectbox("Select Student", scope_df["student_id"] + " - " + scope_df["name"] + " (" + scope_df["dept_code"] + " • " + scope_df["year_of_study"] + ")")
    row = scope_df[scope_df["student_id"] == sel.split(" - ")[0]].iloc[0]

    col_l, col_r = st.columns([1, 1.35])
    with col_l:
        st.subheader("🎛️ Intervention Sliders")
        sim_att = st.slider("Attendance (%)", 35.0, 100.0, float(row["attendance_pct"]))
        sim_int1 = st.slider("Internal 1 (out of 25)", 0.0, 25.0, float(row["internal_1"]))
        sim_int2 = st.slider("Internal 2 (out of 25)", 0.0, 25.0, float(row["internal_2"]))
        sim_lab = st.slider("Lab Score (out of 25)", 0.0, 25.0, float(row["lab_score"]))
        sim_assign = st.slider("Assignment Score (out of 10)", 0.0, 10.0, float(row["assignment_score"]))
        sim_late = st.slider("Total Late Submissions", 0, 15, int(row["late_submissions"]))
        sim_study = st.slider("Daily Study Hours", 0.5, 8.0, float(row["study_hours_daily"]))

    with col_r:
        sim_input = pd.DataFrame([{
            "attendance_pct": sim_att, "prev_cgpa": row["prev_cgpa"],
            "internal_1": sim_int1, "internal_2": sim_int2, "lab_score": sim_lab,
            "assignment_score": sim_assign, "late_submissions": sim_late,
            "lms_logins_weekly": row["lms_logins_weekly"], "study_hours_daily": sim_study
        }])
        new_cgpa = float(np.clip(regressor.predict(sim_input)[0], 3.5, 10.0))
        new_risk = RISK_LABELS[int(classifier.predict(sim_input)[0])]
        m1, m2 = st.columns(2)
        with m1: render_kpi("Simulated CGPA", f"{new_cgpa:.2f}", f"{new_cgpa - row['pred_cgpa']:+.2f} vs Current", "green")
        with m2: render_kpi("Simulated Status", new_risk.split(" ")[0], new_risk, "amber")

        shap_vals = explainer.shap_values(sim_input)[0]
        shap_df = pd.DataFrame({"Feature": FEATURES, "Impact": shap_vals}).sort_values(by="Impact")
        shap_df["Direction"] = np.where(shap_df["Impact"] >= 0, "Positive Boost", "Negative Drag")
        fig_shap = px.bar(
            shap_df, x="Impact", y="Feature", orientation="h", color="Direction",
            color_discrete_map={"Positive Boost": "#10B981", "Negative Drag": "#EF4444"},
            title="SHAP Feature Impact on CGPA"
        )
        st.plotly_chart(style_plotly(fig_shap), width="stretch")

# =========================================================
# 3. SUBJECT TEACHER VIEWS
# =========================================================
if st.session_state.role == "Teacher":
    t_id = st.session_state.entity_id
    t_info = teachers_df[teachers_df["teacher_id"] == t_id].iloc[0]
    t_records = records_df[records_df["teacher_id"] == t_id].merge(
        students_df[["student_id", "name", "year_of_study", "semester", "pred_cgpa", "pred_risk", "achievements_count"]],
        on="student_id"
    )

    if page == "📋 Subject Roster (Click to Inspect)":
        render_hero(f"📋 {t_info['subject_name']} ({t_info['subject_code']})", f"Faculty: {t_info['teacher_name']} • Click any student row to open their 360° drawer")
        ev_t = st.dataframe(
            t_records[["student_id", "name", "year_of_study", "semester", "attendance_pct", "internal_1", "internal_2", "lab_score", "assignment_score", "late_submissions", "achievements_count", "pred_risk"]],
            width="stretch",
            hide_index=True,
            on_select="rerun",
            selection_mode="single-row"
        )
        if ev_t and ev_t.selection.rows:
            clicked_sid = t_records.iloc[ev_t.selection.rows[0]]["student_id"]
            show_student_drawer(
                students_df[students_df["student_id"] == clicked_sid].iloc[0],
                records_df[records_df["student_id"] == clicked_sid],
                achievements_df[achievements_df["student_id"] == clicked_sid]
            )

    elif page == "✏️ Update Marks & Attendance":
        render_hero("✏️ Live Marks & Attendance Entry", f"{t_info['subject_name']} ({t_info['subject_code']}) • Updates persist directly to SQLite DB")

        if "marks_saved_msg" in st.session_state:
            st.success(st.session_state.pop("marks_saved_msg"))

        sel_stu = st.selectbox(
            "Select Student",
            t_records["student_id"] + " - " + t_records["name"] + " (" + t_records["year_of_study"] + ")",
            key=f"select_stu_{t_id}"
        )
        sid = sel_stu.split(" - ")[0]
        rec = t_records[t_records["student_id"] == sid].iloc[0]

        with st.form(key=f"update_marks_form_{sid}_{t_id}"):
            c1, c2, c3 = st.columns(3)
            new_att = c1.number_input("Subject Attendance (%)", 0.0, 100.0, float(rec["attendance_pct"]), step=0.5, key=f"att_{sid}_{t_id}")
            new_i1 = c2.number_input("Internal 1 (Max 25)", 0.0, 25.0, float(rec["internal_1"]), step=0.5, key=f"i1_{sid}_{t_id}")
            new_i2 = c3.number_input("Internal 2 (Max 25)", 0.0, 25.0, float(rec["internal_2"]), step=0.5, key=f"i2_{sid}_{t_id}")
            new_lab = c1.number_input("Lab Score (Max 25)", 0.0, 25.0, float(rec["lab_score"]), step=0.5, key=f"lab_{sid}_{t_id}")
            new_asg = c2.number_input("Assignment (Max 10)", 0.0, 10.0, float(rec["assignment_score"]), step=0.5, key=f"asg_{sid}_{t_id}")
            new_late = c3.number_input("Late Submissions", 0, 20, int(rec["late_submissions"]), step=1, key=f"late_{sid}_{t_id}")

            if st.form_submit_button("Save to University Database", type="primary"):
                conn = get_connection()
                cur = conn.cursor()
                cur.execute(
                    """UPDATE subject_records
                       SET attendance_pct=?, internal_1=?, internal_2=?, lab_score=?, assignment_score=?, late_submissions=?
                       WHERE TRIM(student_id)=? AND TRIM(teacher_id)=?""",
                    (float(new_att), float(new_i1), float(new_i2), float(new_lab), float(new_asg), int(new_late), sid.strip(), t_id.strip())
                )
                rows_affected = cur.rowcount
                conn.commit()
                conn.close()

                if rows_affected > 0:
                    st.cache_data.clear()
                    st.session_state["marks_saved_msg"] = f"Saved! Updated {rec['name']} ({sid}) in {t_info['subject_name']} — Attendance: {new_att}%, Int 1: {new_i1}, Int 2: {new_i2}."
                    st.rerun()
                else:
                    st.error(f"Database match failed for student_id='{sid}' and teacher_id='{t_id}'. Check subject_records table.")

    elif page == "🏆 Award Student Achievement":
        render_hero("🏆 Award Student Achievement / Certification", "Log verified hackathons, research papers, sports medals, or certifications")
        sel_stu = st.selectbox("Select Student", t_records["student_id"] + " - " + t_records["name"] + " (" + t_records["year_of_study"] + ")")
        sid = sel_stu.split(" - ")[0]
        with st.form("add_ach_form"):
            ach_title = st.text_input("Achievement Title", placeholder="e.g., Smart India Hackathon Finalist")
            ach_cat = st.selectbox("Category", ["Technical", "Academic", "Sports", "Certification", "Leadership", "Entrepreneurship"])
            ach_desc = st.text_area("Description", placeholder="Details of award, rank, or certification authority")
            if st.form_submit_button("Add Achievement to Student Record", type="primary"):
                if ach_title and ach_desc:
                    conn = get_connection()
                    conn.execute("INSERT INTO achievements (student_id, title, category, description, year) VALUES (?, ?, ?, ?, 2026)", (sid, ach_title, ach_cat, ach_desc))
                    conn.commit()
                    conn.close()
                    st.cache_data.clear()
                    st.success("Achievement permanently saved to student profile!")
                    st.rerun()

    elif page == "🤝 Schedule Student Mentoring":
        render_hero("🤝 Schedule Subject Mentoring Session", f"Assign subject-level remedial guidance for {t_info['subject_name']}")
        sel_stu = st.selectbox("Select Student", t_records["student_id"] + " - " + t_records["name"] + " (" + t_records["year_of_study"] + ")")
        sid = sel_stu.split(" - ")[0]
        with st.form("tch_mentor_form"):
            focus = st.text_input("Topic / Focus Area", value=f"{t_info['subject_name']} Concept & Lab Remedial")
            plan = st.text_area("Action Plan", value="Solve previous 2 internal papers and submit pending lab exercises.")
            t_dt = st.date_input("Target Date", value=date.today() + timedelta(days=10))
            if st.form_submit_button("Send Mentoring Plan to Student", type="primary"):
                conn = get_connection()
                conn.execute(
                    "INSERT INTO mentoring_logs (student_id, mentor_id, mentor_name, focus_area, action_plan, target_date, status) VALUES (?, ?, ?, ?, ?, ?, 'Scheduled')",
                    (sid, t_id, t_info["teacher_name"], focus, plan, str(t_dt))
                )
                conn.commit()
                conn.close()
                st.cache_data.clear()
                st.success("Mentoring session assigned and saved to SQLite!")
                st.rerun()

    elif page == "📤 Bulk CSV Marks Upload":
        render_hero(f"📤 Bulk Marks & Attendance CSV Import — {t_info['subject_name']}", "Download your class template, edit in Excel, and upload to update all students at once")
        template_cols = ["student_id", "name", "year_of_study", "attendance_pct", "internal_1", "internal_2", "lab_score", "assignment_score", "late_submissions"]
        st.download_button(
            "📥 Download Current Class Roster CSV",
            data=t_records[template_cols].to_csv(index=False),
            file_name=f"{t_info['subject_code']}_Roster_Template.csv",
            mime="text/csv"
        )
        uploaded_csv = st.file_uploader("Upload Updated Subject CSV", type=["csv"])
        if uploaded_csv is not None:
            up_df = pd.read_csv(uploaded_csv)
            st.dataframe(up_df.head(10), width="stretch", hide_index=True)
            if st.button("Commit Batch Marks to SQLite Database", type="primary"):
                ok, msg, count = bulk_update_subject_csv(up_df, t_id)
                if ok:
                    st.cache_data.clear()
                    st.success(f"{msg}: Updated {count} student records for {t_info['subject_name']}!")
                    st.rerun()
                else:
                    st.error(msg)

    elif page == "📝 Subject Notes Manager":
        render_hero(
            f"📝 Subject Notes & Files — {t_info['subject_name']} ({t_info['subject_code']})",
            f"Shared by {t_info['teacher_name']} • Share to all students in your class or selected students, edit, or delete"
        )

        roster_options = (
            t_records["student_id"] + " — " + t_records["name"] + " (" + t_records["year_of_study"] + ")"
        ).tolist()
        roster_map = dict(zip(roster_options, t_records["student_id"].tolist()))

        st.subheader("➕ Share New Note or File")
        with st.form(key=f"share_note_form_{t_id}"):
            n_title = st.text_input("Note Title", placeholder="e.g., Unit 2 Lecture Notes & Lab Exercise")
            n_content = st.text_area("Study Notes / Instructions", height=120, placeholder="Write key concepts, formulas, or instructions...")
            n_file = st.file_uploader(
                "Attach File (Optional)",
                type=["pdf", "txt", "md", "csv", "xlsx", "docx", "pptx", "png", "jpg", "jpeg", "zip"],
            )
            audience_mode = st.radio(
                "Share With",
                ["All Students in Subject Class", "Selected Students Only"],
                horizontal=True,
            )
            picked_labels = st.multiselect(
                "Select Specific Students (used when 'Selected Students Only' is chosen)",
                options=roster_options,
            )
            if st.form_submit_button("Publish Note to Students", type="primary"):
                scope_val = "SELECTED" if audience_mode == "Selected Students Only" else "ALL"
                chosen_ids = [roster_map[lbl] for lbl in picked_labels]
                ok, msg = create_subject_note(
                    teacher_id=t_id,
                    teacher_name=t_info["teacher_name"],
                    dept_code=t_info["dept_code"],
                    subject_code=t_info["subject_code"],
                    subject_name=t_info["subject_name"],
                    title=n_title,
                    content=n_content,
                    uploaded_file=n_file,
                    target_scope=scope_val,
                    selected_student_ids=chosen_ids,
                )
                if ok:
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)

        st.divider()
        st.subheader("📚 Shared Notes (Edit, Re-Target, or Delete)")
        t_notes_df = get_teacher_notes(t_id)
        if t_notes_df.empty:
            st.info("No notes shared for this subject yet.")
        else:
            for _, nr in t_notes_df.iterrows():
                nid = int(nr["note_id"])
                with st.expander(f"#{nid} — {nr['title']}  |  Scope: {nr['target_scope']}  |  {nr['created_at']}"):
                    st.caption(f"Subject: {nr['subject_name']} ({nr['subject_code']}) • Teacher: {nr['teacher_name']}")
                    if nr["file_name"] and nr["file_path"] and os.path.exists(nr["file_path"]):
                        with open(nr["file_path"], "rb") as fp:
                            st.download_button(
                                f"📎 Download Attachment: {nr['file_name']}",
                                data=fp.read(),
                                file_name=nr["file_name"],
                                key=f"t_dl_{nid}",
                            )

                    current_selected_ids = {x.strip() for x in str(nr["selected_student_ids"] or "").split(",") if x.strip()}
                    default_labels = [lbl for lbl, sid_val in roster_map.items() if sid_val in current_selected_ids]

                    with st.form(key=f"edit_note_form_{nid}"):
                        e_title = st.text_input("Title", value=nr["title"], key=f"etitle_{nid}")
                        e_content = st.text_area("Notes Content", value=nr["content"] or "", height=100, key=f"econtent_{nid}")
                        e_file = st.file_uploader(
                            "Replace Attached File (Optional)",
                            type=["pdf", "txt", "md", "csv", "xlsx", "docx", "pptx", "png", "jpg", "jpeg", "zip"],
                            key=f"efile_{nid}",
                        )
                        e_scope_ui = st.radio(
                            "Audience",
                            ["All Students in Subject Class", "Selected Students Only"],
                            index=1 if nr["target_scope"] == "SELECTED" else 0,
                            horizontal=True,
                            key=f"escope_{nid}",
                        )
                        e_selected_labels = st.multiselect(
                            "Selected Students",
                            options=roster_options,
                            default=default_labels,
                            key=f"esel_{nid}",
                        )
                        c_save, c_del = st.columns([1, 1])
                        if c_save.form_submit_button("Save Changes", type="primary"):
                            ok, msg = update_subject_note(
                                note_id=nid,
                                teacher_id=t_id,
                                title=e_title,
                                content=e_content,
                                target_scope="SELECTED" if e_scope_ui == "Selected Students Only" else "ALL",
                                selected_student_ids=[roster_map[lbl] for lbl in e_selected_labels],
                                uploaded_file=e_file,
                            )
                            if ok:
                                st.success(msg)
                                st.rerun()
                            else:
                                st.error(msg)

                        if c_del.form_submit_button("Delete Note"):
                            ok, msg = delete_subject_note(nid, t_id)
                            if ok:
                                st.warning(msg)
                                st.rerun()
                            else:
                                st.error(msg)

# =========================================================
# 4. STUDENT PORTAL VIEWS
# =========================================================
if st.session_state.role == "Student":
    sid = st.session_state.entity_id
    s_row = students_df[students_df["student_id"] == sid].iloc[0]
    s_subjects = records_df[records_df["student_id"] == sid].merge(teachers_df[["teacher_id", "teacher_name"]], on="teacher_id")
    s_achs = achievements_df[achievements_df["student_id"] == sid]
    s_logs = mentoring_df[mentoring_df["student_id"] == sid]

    if page == "🎯 My Academic Profile":
        render_hero(f"🎯 {s_row['name']} ({sid})", f"{s_row['dept_name']} ({s_row['dept_code']}) • {s_row['year_of_study']} (Sem {int(s_row['semester'])}) • HOD: {s_row['hod_name']}")

        if st.button("🔄 Refresh Latest Marks & Attendance from Database"):
            st.cache_data.clear()
            st.rerun()

        c1, c2, c3, c4, c5 = st.columns(5)
        with c1: render_kpi("Predicted CGPA", f"{s_row['pred_cgpa']:.2f}", f"{s_row['pred_cgpa'] - s_row['prev_cgpa']:+.2f} vs Prev", "green")
        with c2: render_kpi("Avg Attendance", f"{s_row['attendance_pct']}%", "Across 3 Subjects", "amber")
        with c3: render_kpi("Risk Status", s_row["pred_risk"].split(" ")[0], s_row["pred_risk"], "red" if s_row["pred_risk_code"] == 2 else "green")
        with c4: render_kpi("Persona", s_row["persona"].split(" ")[0], s_row["persona"])
        with c5: render_kpi("Achievements", len(s_achs), "Verified Awards", "amber")

        st.markdown("<br>", unsafe_allow_html=True)
        st.subheader("📚 Live Subject-Wise Marks & Attendance")
        st.dataframe(
            s_subjects[["subject_code", "subject_name", "teacher_name", "attendance_pct", "internal_1", "internal_2", "lab_score", "assignment_score", "late_submissions"]],
            width="stretch",
            hide_index=True
        )

        st.divider()
        col_a, col_b = st.columns(2)
        with col_a:
            dept_peers = students_df[students_df["dept_code"] == s_row["dept_code"]]
            labels = ["Attendance %", "Internal 1 (x4)", "Internal 2 (x4)", "Lab (x4)", "Assignment (x10)"]
            s_vals = [s_row["attendance_pct"], s_row["internal_1"]*4, s_row["internal_2"]*4, s_row["lab_score"]*4, s_row["assignment_score"]*10]
            p_vals = [dept_peers["attendance_pct"].mean(), dept_peers["internal_1"].mean()*4, dept_peers["internal_2"].mean()*4, dept_peers["lab_score"].mean()*4, dept_peers["assignment_score"].mean()*10]
            fig_r = go.Figure()
            fig_r.add_trace(go.Scatterpolar(r=s_vals, theta=labels, fill="toself", name="You"))
            fig_r.add_trace(go.Scatterpolar(r=p_vals, theta=labels, fill="toself", name=f"{s_row['dept_code']} Avg"))
            fig_r.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 100])), title=f"You vs. {s_row['dept_code']} Average")
            st.plotly_chart(style_plotly(fig_r), width="stretch")

        with col_b:
            shap_vals = compute_single_shap(tuple(float(s_row[f]) for f in FEATURES))
            shap_df = pd.DataFrame({"Factor": FEATURES, "Impact": shap_vals}).sort_values(by="Impact")
            fig_b = px.bar(shap_df, x="Impact", y="Factor", orientation="h", color="Impact", color_continuous_scale="RdYlGn", title="SHAP Feature Impact on Your CGPA")
            st.plotly_chart(style_plotly(fig_b), width="stretch")

    elif page == "📝 Subject Notes":
        render_hero(
            f"📝 Subject Notes — {s_row['name']}",
            "Notes and files shared by your subject teachers, organized by subject and teacher name"
        )

        student_sub_codes = s_subjects["subject_code"].dropna().unique().tolist()
        s_notes_df = get_student_notes(sid, subject_codes=student_sub_codes)

        if s_notes_df.empty:
            st.info("No notes have been shared for your subjects yet.")
        else:
            subj_choices = ["All Subjects"] + sorted(s_notes_df["subject_name"].dropna().unique().tolist())
            chosen_subj = st.selectbox("Filter by Subject", subj_choices)
            filtered_notes = (
                s_notes_df
                if chosen_subj == "All Subjects"
                else s_notes_df[s_notes_df["subject_name"] == chosen_subj]
            )

            for _, nr in filtered_notes.iterrows():
                nid = int(nr["note_id"])
                with st.container(border=True):
                    st.markdown(f"### {nr['title']}")
                    st.caption(
                        f"**Subject:** {nr['subject_name']} (`{nr['subject_code']}`)  •  "
                        f"**Shared by:** {nr['teacher_name']}  •  "
                        f"**Posted:** {nr['created_at']}"
                    )
                    if nr["content"]:
                        st.markdown(nr["content"])
                    if nr["file_name"] and nr["file_path"] and os.path.exists(nr["file_path"]):
                        with open(nr["file_path"], "rb") as fp:
                            st.download_button(
                                f"📥 Download {nr['file_name']}",
                                data=fp.read(),
                                file_name=nr["file_name"],
                                key=f"s_dl_{nid}_{sid}",
                            )

    elif page == "📝 Exam Readiness & Quiz":
        render_hero(
            f"📝 Offline Exam Readiness & Practice Quiz — {s_row['name']}",
            "Self-check quiz generated from your shared subject unit notes and internal performance telemetry"
        )

        sub_codes = s_subjects["subject_code"].tolist()
        sub_labels = (
            s_subjects["subject_code"] + " — " + s_subjects["subject_name"] + " (Faculty: " + s_subjects["teacher_name"] + ")"
        ).tolist()
        label_to_code = dict(zip(sub_labels, sub_codes))

        c_sub, c_cnt, c_btn = st.columns([2.6, 1.1, 1.1])
        chosen_lbl = c_sub.selectbox("Choose Subject", sub_labels, key=f"quiz_sub_{sid}")
        chosen_code = label_to_code[chosen_lbl]
        q_count = c_cnt.selectbox("Questions", [3, 4, 5], index=2, key=f"quiz_cnt_{sid}")

        attempt_key = f"quiz_attempt_{sid}_{chosen_code}"
        if attempt_key not in st.session_state:
            st.session_state[attempt_key] = 1

        c_btn.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
        if c_btn.button("🔄 New Quiz Set", width="stretch", key=f"new_quiz_{sid}_{chosen_code}"):
            st.session_state[attempt_key] += 1
            st.rerun()

        s_notes_df = get_student_notes(sid, subject_codes=sub_codes)
        quiz_items = build_offline_practice_quiz(
            student_id=sid,
            s_subjects=s_subjects,
            notes_df=s_notes_df,
            selected_subject_code=chosen_code,
            num_questions=int(q_count),
            attempt_seed=st.session_state[attempt_key],
        )

        with st.form(key=f"quiz_form_{sid}_{chosen_code}_{st.session_state[attempt_key]}"):
            user_answers = {}
            for idx, q in enumerate(quiz_items, 1):
                st.markdown(f"**Q{idx}. {q['question']}**")
                user_answers[idx] = st.radio(
                    f"Select answer for Q{idx}",
                    options=q["options"],
                    index=None,
                    key=f"q_{sid}_{chosen_code}_{st.session_state[attempt_key]}_{idx}",
                    label_visibility="collapsed",
                )
                st.markdown("---")

            submitted_quiz = st.form_submit_button("Submit & Grade Quiz", type="primary")

        if submitted_quiz:
            correct_cnt = 0
            for idx, q in enumerate(quiz_items, 1):
                picked = user_answers.get(idx)
                if picked == q["answer"]:
                    correct_cnt += 1
                    st.success(f"**Q{idx}: Correct!** — {q['explanation']}")
                else:
                    st.error(f"**Q{idx}: Incorrect.** Your answer: `{picked or 'Unanswered'}` | Correct: `{q['answer']}` — {q['explanation']}")

            score_pct = round((correct_cnt / max(1, len(quiz_items))) * 100, 1)
            st.info(f"**Final Quiz Score:** `{correct_cnt} / {len(quiz_items)}` (`{score_pct}%`)")

    elif page == "🤖 360° AI Mentor & Project Hub":
        render_hero(
            f"🤖 360° AI Academic & Career Copilot — {s_row['name']}",
            f"Holistic analysis of your {s_row['dept_code']} ({s_row['year_of_study']}) marks, attendance, SHAP risk drivers & achievements"
        )

        analysis = analyze_student_holistically(s_row, s_subjects, s_achs)
        best_s = analysis["best_subject"]
        weak_s = analysis["weak_subject"]

        c1, c2, c3 = st.columns(3)
        with c1:
            render_kpi("Strongest Subject", best_s["subject_name"], f"Score: {best_s['total_score']:.1f}/85 • Anchor for Projects", "green")
        with c2:
            render_kpi("Priority Focus Subject", weak_s["subject_name"], f"Score: {weak_s['total_score']:.1f}/85 • Needs Revision", "red")
        with c3:
            render_kpi("Target Career Track", analysis["career_role"].split("/")[0].strip(), analysis["cert_rec"], "amber")

        st.markdown("<br>", unsafe_allow_html=True)

        tab1, tab2, tab3, tab4 = st.tabs([
            "📈 Result Improvement & Attendance Plan",
            "🚀 Personalized Project Ideas",
            "💼 Career & Portfolio Roadmap",
            "💬 Ask AI Copilot"
        ])

        with tab1:
            st.subheader("1️⃣ ML Subject-by-Subject Weakness & Bottleneck Diagnosis")
            diag_display = analysis["sub_diagnostics_df"].rename(columns={
                "subject_code": "Code",
                "subject_name": "Subject",
                "teacher_name": "Faculty",
                "attendance_pct": "Attendance %",
                "total_score": "Total (/85)",
                "ml_risk_prob": "ML Risk %",
                "ml_diagnosis": "AI Root-Cause Diagnosis"
            })
            st.dataframe(diag_display, width="stretch", hide_index=True)

            st.subheader("2️⃣ Exam Eligibility & Attendance Status")
            if s_row["attendance_pct"] < 75.0:
                st.error(analysis["att_status"])
            else:
                st.success(analysis["att_status"])

            st.subheader("3️⃣ Targeted Topic & Score Recovery Plan")
            for item in analysis["diagnostics"]:
                st.markdown(f"- {item}")

            st.divider()
            st.markdown(generate_ai_advice(s_row, mode="study_plan"))

        with tab2:
            st.subheader(f"🚀 Recommended {s_row['dept_code']} Projects Tailored to Your Profile")
            st.caption(f"Ranked using your strongest subject (**{best_s['subject_name']}**) and **{s_row['year_of_study']}** curriculum:")
            for idx, proj in enumerate(analysis["projects"], 1):
                with st.container(border=True):
                    st.markdown(f"#### {idx}. {proj['title']}  `[{proj['level']}]`")
                    st.markdown(f"**Aligned Subject:** {proj['anchor_subject']} &nbsp;|&nbsp; **Tech / Methodology:** `{proj['stack']}`")
                    st.write(proj["outcome"])

        with tab3:
            st.subheader("💼 Placement, Certification & Achievement Strategy")
            st.info(f"**Recommended Career Track:** {analysis['career_role']}")
            st.markdown(f"- **Top Industry Certification:** {analysis['cert_rec']}")
            st.markdown(f"- **Portfolio Audit:** {analysis['portfolio_gap']}")
            st.markdown(f"- **Semester Milestone:** {analysis['milestone_rec']}")

        with tab4:
            st.subheader("💬 Interactive AI Student Advisor")
            st.caption("Click a quick-analysis button or type any question and press Enter:")

            if "copilot_q" not in st.session_state:
                st.session_state["copilot_q"] = ""

            q_cols = st.columns(5)
            if q_cols[0].button("📈 Raise my CGPA", key=f"btn_cgpa_{sid}"):
                st.session_state["copilot_q"] = "How can I improve my CGPA and results?"
            if q_cols[1].button("🎯 Where am I lacking?", key=f"btn_weak_{sid}"):
                st.session_state["copilot_q"] = "Where am I lacking and where do I have to improve?"
            if q_cols[2].button("🚀 Best project", key=f"btn_proj_{sid}"):
                st.session_state["copilot_q"] = "Give me a project idea based on my best subject"
            if q_cols[3].button("📊 Class rank", key=f"btn_rank_{sid}"):
                st.session_state["copilot_q"] = "What is my rank and percentile compared to my classmates?"
            if q_cols[4].button("💼 Career path", key=f"btn_car_{sid}"):
                st.session_state["copilot_q"] = "What career and certifications fit my profile?"

            with st.form(key=f"copilot_ask_form_{sid}", clear_on_submit=False):
                c_in, c_btn = st.columns([4.5, 1])
                typed_q = c_in.text_input(
                    "Or type your own question:",
                    placeholder="e.g., Where am I lacking and where do I have to improve?",
                    label_visibility="collapsed"
                )
                submitted_q = c_btn.form_submit_button("Ask AI →", type="primary", width="stretch")
                if submitted_q and typed_q.strip():
                    st.session_state["copilot_q"] = typed_q.strip()

            if st.session_state["copilot_q"]:
                st.markdown("---")
                with st.spinner("Analyzing student profile with Akatsuki Copilot..."):
                    ans = answer_copilot_question(
                        st.session_state["copilot_q"],
                        s_row,
                        s_subjects,
                        s_achs,
                        model_id=st.session_state.get("active_agent_model", "AUTO_HYBRID"),
                        fast_model_id=st.session_state.get("fast_model_id"),
                        api_key=st.session_state.get("gemini_api_key"),
                    )
                st.markdown(ans)

    elif page == "🤝 My Mentor Action Plans":
        render_hero("🤝 Assigned Faculty & HOD Mentoring Action Plans", "Track active guidance from your HOD and subject teachers")
        if s_logs.empty:
            st.success("No remedial mentoring alerts assigned! Keep maintaining your current academic trajectory.")
        else:
            for _, lg in s_logs.iterrows():
                st.info(f"**{lg['focus_area']}** — Assigned by **{lg['mentor_name']}** | Target Date: `{lg['target_date']}` | Status: **{lg['status']}**\n\n{lg['action_plan']}")
                if lg["status"] != "Completed":
                    if st.button(f"Mark Action Plan #{lg['log_id']} as Completed", key=f"done_{lg['log_id']}"):
                        conn = get_connection()
                        conn.execute("UPDATE mentoring_logs SET status='Completed' WHERE log_id=?", (int(lg["log_id"]),))
                        conn.commit()
                        conn.close()
                        st.cache_data.clear()
                        st.success("Marked as Completed! Your HOD and Teacher can now see your progress.")
                        st.rerun()

    elif page == "🏆 My Achievements & Transcript":
        render_hero(f"📚 Official Transcript & Achievements — {s_row['name']}", "Download your verified report card or review subject-level marks")
        report_html = build_printable_report_html(s_row, s_subjects, s_achs)
        st.download_button(
            "📄 Download My Official Report Card (HTML / Print-to-PDF)",
            data=report_html,
            file_name=f"{sid}_Official_Report_Card.html",
            mime="text/html",
            type="primary"
        )
        st.subheader("Subject Marks & Attendance Breakdown")
        st.dataframe(s_subjects[["subject_code", "subject_name", "teacher_name", "attendance_pct", "internal_1", "internal_2", "lab_score", "assignment_score", "late_submissions"]], width="stretch", hide_index=True)

        st.subheader("🏆 Verified Achievements & Co-Curricular Milestones")
        if s_achs.empty:
            st.info("No achievements recorded yet.")
        else:
            for _, a in s_achs.iterrows():
                st.success(f"**{a['title']}** ({a['category']} • {a['year']}) — {a['description']}")

    elif page == "🎛️ What-If CGPA Simulator":
        render_hero("🎛️ Interactive CGPA Target Simulator", "Test how improving attendance, study hours, or Internal 2 boosts your final CGPA")
        s_att = st.slider("Target Attendance (%)", 40.0, 100.0, float(s_row["attendance_pct"]))
        s_int2 = st.slider("Target Internal 2 (out of 25)", 0.0, 25.0, float(s_row["internal_2"]))
        s_study = st.slider("Daily Study Hours", 0.5, 8.0, float(s_row["study_hours_daily"]))
        s_late = st.slider("Total Late Submissions", 0, 12, int(s_row["late_submissions"]))

        test_df = pd.DataFrame([{
            "attendance_pct": s_att, "prev_cgpa": s_row["prev_cgpa"], "internal_1": s_row["internal_1"],
            "internal_2": s_int2, "lab_score": s_row["lab_score"], "assignment_score": s_row["assignment_score"],
            "late_submissions": s_late, "lms_logins_weekly": s_row["lms_logins_weekly"], "study_hours_daily": s_study
        }])
        sim_cgpa = float(np.clip(regressor.predict(test_df)[0], 3.5, 10.0))
        st.success(f"Projected Final CGPA: **{sim_cgpa:.2f}** (Change: **{sim_cgpa - s_row['pred_cgpa']:+.2f}**)")