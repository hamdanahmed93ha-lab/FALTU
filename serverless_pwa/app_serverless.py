import hashlib
import os
import shutil
import pyodide_js

await pyodide_js.loadPackage("sqlite3")

import sqlite3
from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import StandardScaler

PERSIST_DIR = "/mnt/persist" if os.path.isdir("/mnt/persist") else os.path.dirname(os.path.abspath(__file__))
DB_NAME = os.path.join(PERSIST_DIR, "akatsuki.db")
SEED_DB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "seed_akatsuki.db")

if not os.path.exists(DB_NAME) and os.path.exists(SEED_DB):
    shutil.copy2(SEED_DB, DB_NAME)

st.set_page_config(
    page_title="F-A-L-T-U | Serverless University ERP",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
    #MainMenu {visibility: hidden;}
    header {background: transparent !important;}
    .stDeployButton {display: none !important;}
    .stApp {
        background: radial-gradient(circle at top right, #1E1B4B 0%, #0B1120 45%, #02060D 100%);
    }
    .hero-banner {
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.22) 0%, rgba(16, 185, 129, 0.14) 100%);
        border: 1px solid rgba(99, 102, 241, 0.35);
        border-radius: 16px;
        padding: 18px 22px;
        margin-bottom: 16px;
    }
    .hero-title {
        font-size: 24px;
        font-weight: 800;
        background: linear-gradient(90deg, #A5B4FC, #34D399);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
    }
    .hero-sub { color: #94A3B8; font-size: 13px; margin-top: 4px; }
    .kpi-card {
        background: rgba(17, 24, 39, 0.82);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-left: 4px solid #6366F1;
        border-radius: 12px;
        padding: 14px 16px;
    }
    .kpi-card.green { border-left-color: #10B981; }
    .kpi-card.amber { border-left-color: #F59E0B; }
    .kpi-card.red   { border-left-color: #EF4444; }
    .kpi-label { color: #94A3B8; font-size: 11px; text-transform: uppercase; font-weight: 600; }
    .kpi-value { color: #F8FAFC; font-size: 22px; font-weight: 800; margin: 4px 0; }
    .kpi-delta { color: #34D399; font-size: 12px; }
    .welcome-card {
        max-width: 580px;
        margin: 12px auto;
        padding: 28px 22px;
        border-radius: 24px;
        border: 1.5px solid rgba(34, 211, 238, 0.45);
        background: linear-gradient(180deg, rgba(4, 15, 29, 0.82) 0%, rgba(3, 10, 22, 0.94) 100%);
        text-align: center;
        box-shadow: 0 0 28px rgba(34, 211, 238, 0.14);
    }
    .neon-title { font-size: clamp(28px, 5vw, 42px); font-weight: 800; color: #F8FAFC; line-height: 1.15; }
    .neon-cyan { color: #18E6FF; text-shadow: 0 0 18px rgba(24, 230, 255, 0.45); }
    .neon-sub { font-size: clamp(22px, 4vw, 32px); font-weight: 700; color: #E2E8F0; margin-bottom: 12px; }
    .neon-tag { color: #38BDF8; letter-spacing: 0.25em; font-weight: 700; font-size: 15px; margin-bottom: 18px; }
    div[data-testid="stButton"] > button[kind="primary"] {
        background: linear-gradient(90deg, #067A9E 0%, #0EC5E8 50%, #0888AD 100%) !important;
        color: #FFFFFF !important;
        font-size: 18px !important;
        font-weight: 700 !important;
        padding: 12px 28px !important;
        border-radius: 999px !important;
        border: 2px solid #5CEEFF !important;
        box-shadow: 0 0 20px rgba(24, 230, 255, 0.45) !important;
    }
    @media (max-width: 768px) {
        .block-container { padding: 0.65rem !important; max-width: 100vw !important; }
        .modebar-container { display: none !important; }
        div[data-testid="stHorizontalBlock"] { flex-direction: column !important; gap: 0.6rem !important; }
        div[data-testid="stHorizontalBlock"] > div[data-testid="column"] { width: 100% !important; min-width: 100% !important; }
        .stButton > button, .stDownloadButton > button { min-height: 44px !important; }
    }
</style>
""", unsafe_allow_html=True)

FEATURES = [
    "attendance_pct", "prev_cgpa", "internal_1", "internal_2",
    "lab_score", "assignment_score", "late_submissions",
    "lms_logins_weekly", "study_hours_daily"
]
RISK_LABELS = {0: "Safe (Green)", 1: "Moderate Risk (Yellow)", 2: "High Risk (Red)"}
RISK_COLORS = {"Safe (Green)": "#10B981", "Moderate Risk (Yellow)": "#F59E0B", "High Risk (Red)": "#EF4444"}


def get_conn():
    return sqlite3.connect(DB_NAME, check_same_thread=False)


def render_hero(title, subtitle=""):
    sub = f'<div class="hero-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(f'<div class="hero-banner"><div class="hero-title">{title}</div>{sub}</div>', unsafe_allow_html=True)


def render_kpi(label, value, delta="", accent=""):
    st.markdown(
        f'<div class="kpi-card {accent}"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div><div class="kpi-delta">{delta}</div></div>',
        unsafe_allow_html=True,
    )


def style_plotly(fig):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17,24,39,0.45)",
        font=dict(color="#E2E8F0", size=12),
        title=dict(font=dict(size=14), x=0.01, y=0.97),
        margin=dict(t=52, b=24, l=12, r=12),
    )
    return fig


@st.cache_data(ttl=20)
def load_all_data():
    conn = get_conn()
    depts = pd.read_sql("SELECT * FROM departments", conn)
    teachers = pd.read_sql("SELECT * FROM teachers", conn)
    students = pd.read_sql("SELECT * FROM students", conn)
    records = pd.read_sql("SELECT * FROM subject_records", conn)
    achievements = pd.read_sql("SELECT * FROM achievements", conn)
    conn.close()

    agg = records.groupby("student_id").agg(
        attendance_pct=("attendance_pct", "mean"),
        internal_1=("internal_1", "mean"),
        internal_2=("internal_2", "mean"),
        lab_score=("lab_score", "mean"),
        assignment_score=("assignment_score", "mean"),
        late_submissions=("late_submissions", "sum"),
    ).reset_index()

    merged = students.merge(agg, on="student_id").merge(depts[["dept_code", "dept_name", "hod_name"]], on="dept_code")
    for col in ["attendance_pct", "internal_1", "internal_2", "lab_score", "assignment_score"]:
        merged[col] = merged[col].round(1)

    raw_cgpa = (
        0.28 * merged["prev_cgpa"]
        + 0.10 * ((merged["internal_1"] + merged["internal_2"]) / 50 * 10)
        + 0.12 * (merged["lab_score"] / 25 * 10)
        + 0.15 * (merged["attendance_pct"] / 10)
        + 0.10 * merged["assignment_score"]
        + 0.10 * np.clip(merged["study_hours_daily"] * 1.4, 0, 10)
        + 0.08 * np.clip(merged["lms_logins_weekly"] / 2.2, 0, 10)
        - 0.18 * (merged["late_submissions"] / 3.0)
        + 0.6
    )
    merged["pred_cgpa"] = np.clip(raw_cgpa, 3.5, 10.0).round(2)
    merged["pred_risk_code"] = np.where(
        (merged["pred_cgpa"] < 5.8) | (merged["attendance_pct"] < 65),
        2,
        np.where((merged["pred_cgpa"] < 7.0) | (merged["attendance_pct"] < 75), 1, 0),
    )
    merged["pred_risk"] = merged["pred_risk_code"].map(RISK_LABELS)

    scaler = StandardScaler()
    km = KMeans(n_clusters=4, random_state=42, n_init=5).fit(scaler.fit_transform(merged[FEATURES]))
    merged["tmp_c"] = km.labels_
    order = merged.groupby("tmp_c")[["pred_cgpa", "attendance_pct"]].mean().sort_values(
        by=["pred_cgpa", "attendance_pct"], ascending=False
    ).index.tolist()
    pmap = {
        order[0]: "Consistent High Achiever",
        order[1]: "Steady Performer",
        order[2]: "Potential / Low Engagement",
        order[3]: "Critical At-Risk",
    }
    merged["persona"] = merged["tmp_c"].map(pmap)
    merged.drop(columns=["tmp_c"], inplace=True)

    ach_counts = achievements.groupby("student_id").size().reset_index(name="achievements_count")
    merged = merged.merge(ach_counts, on="student_id", how="left")
    merged["achievements_count"] = merged["achievements_count"].fillna(0).astype(int)
    return depts, teachers, merged, records, achievements


def verify_user(user_id: str, role: str, plain_password: str) -> bool:
    conn = get_conn()
    row = conn.execute("SELECT password_hash FROM users WHERE user_id=? AND role=?", (user_id, role)).fetchone()
    conn.close()
    return bool(row) and row[0] == hashlib.sha256(plain_password.encode("utf-8")).hexdigest()


if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
    st.session_state.role = None
    st.session_state.entity_id = None
if "show_landing" not in st.session_state:
    st.session_state.show_landing = True

depts_df, teachers_df, students_df, records_df, achievements_df = load_all_data()

# --- 0. SERVERLESS WELCOME PAGE WITH DOWNLOAD APP BUTTON ---
if not st.session_state.logged_in and st.session_state.show_landing:
    st.markdown("""
    <div class="welcome-card">
        <div style="font-size:48px; margin-bottom:8px;">🏛️</div>
        <div class="neon-title">Student <span class="neon-cyan">Performance</span></div>
        <div class="neon-sub">Analysis System</div>
        <div class="neon-tag">F • A • L • T • U</div>
        <p style="color:#94A3B8; font-size:13.5px; margin-bottom:20px;">
            100% Serverless Offline-First Academic Intelligence ERP • Runs directly on your device with zero server lag.
        </p>
    </div>
    """, unsafe_allow_html=True)

    _, c_mid, _ = st.columns([1, 2, 1])
    with c_mid:
        if st.button("Get Started  →", use_container_width=True, type="primary", key="start_btn"):
            st.session_state.show_landing = False
            st.rerun()

        st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
        if st.button("📲 Download / Install App (Offline)", use_container_width=True, key="dl_app_btn"):
            st.success(
                "**Install on Phone (Android / iOS):** Tap your browser menu (**⋮** in Chrome or **Share** in Safari) → **Add to Home screen / Install App**.\n\n"
                "**Install on Windows / Mac:** Click the **Install F-A-L-T-U** icon in your browser's address bar to run as a standalone desktop app with zero backend server."
            )
    st.stop()

# --- 1. ROLE LOGIN GATEWAY ---
if not st.session_state.logged_in:
    render_hero("🏛️ F-A-L-T-U Unified Portal", "Fakirchand and Lakirchand Trust University • Local Serverless Database")
    role = st.selectbox("Select Role", [
        "🏛️ University Main Admin",
        "👔 Department HOD",
        "👩‍🏫 Subject Teacher",
        "🎓 Student Portal",
    ])
    if role.startswith("🏛️"):
        uid = st.text_input("Admin ID", value="UNIV_DEAN_01")
        pwd = st.text_input("Password", type="password", value="admin@2026")
        if st.button("Login as Main Admin →", type="primary", use_container_width=True):
            if verify_user(uid, "Main Admin", pwd):
                st.session_state.update(logged_in=True, role="Main Admin", entity_id=uid)
                st.rerun()
            else:
                st.error("Invalid credentials (Default: UNIV_DEAN_01 / admin@2026)")
    elif role.startswith("👔"):
        sel = st.selectbox("Select HOD", (depts_df["dept_code"] + " — " + depts_df["hod_name"]).tolist())
        pwd = st.text_input("Password", type="password", value="hod@123")
        if st.button("Login as HOD →", type="primary", use_container_width=True):
            did = sel.split(" — ")[0]
            if verify_user(did, "HOD", pwd):
                st.session_state.update(logged_in=True, role="HOD", entity_id=did)
                st.rerun()
            else:
                st.error("Invalid HOD password (Default: hod@123)")
    elif role.startswith("👩‍🏫"):
        sel = st.selectbox("Select Teacher", (teachers_df["teacher_id"] + " — " + teachers_df["teacher_name"] + " (" + teachers_df["subject_name"] + ")").tolist())
        pwd = st.text_input("Password", type="password", value="teacher@123")
        if st.button("Login as Teacher →", type="primary", use_container_width=True):
            tid = sel.split(" — ")[0]
            if verify_user(tid, "Teacher", pwd):
                st.session_state.update(logged_in=True, role="Teacher", entity_id=tid)
                st.rerun()
            else:
                st.error("Invalid Teacher password (Default: teacher@123)")
    else:
        sel = st.selectbox("Select Student", (students_df["student_id"] + " — " + students_df["name"] + " (" + students_df["dept_code"] + ")").tolist())
        pwd = st.text_input("Password", type="password", value="student@123")
        if st.button("Enter Student Portal →", type="primary", use_container_width=True):
            sid = sel.split(" — ")[0]
            if verify_user(sid, "Student", pwd):
                st.session_state.update(logged_in=True, role="Student", entity_id=sid)
                st.rerun()
            else:
                st.error("Invalid Student password (Default: student@123)")

    if st.button("← Back to Welcome Screen", use_container_width=True):
        st.session_state.show_landing = True
        st.rerun()
    st.stop()

# --- 2. AUTHENTICATED DASHBOARDS ---
with st.sidebar:
    st.markdown("### 🏛️ F-A-L-T-U")
    st.caption(f"{st.session_state.role} • `{st.session_state.entity_id}`")
    if st.button("Switch Role / Logout", use_container_width=True):
        st.session_state.logged_in = False
        st.rerun()

if st.session_state.role == "Student":
    sid = st.session_state.entity_id
    s_row = students_df[students_df["student_id"] == sid].iloc[0]
    s_sub = records_df[records_df["student_id"] == sid]
    s_ach = achievements_df[achievements_df["student_id"] == sid]

    render_hero(f"🎯 {s_row['name']} ({sid})", f"{s_row['dept_name']} • {s_row['year_of_study']} (Sem {int(s_row['semester'])})")
    c1, c2, c3, c4 = st.columns(4)
    with c1: render_kpi("Predicted CGPA", f"{s_row['pred_cgpa']:.2f}", f"{s_row['pred_cgpa'] - s_row['prev_cgpa']:+.2f} vs Prev", "green")
    with c2: render_kpi("Avg Attendance", f"{s_row['attendance_pct']}%", "Min Req: 75%", "amber")
    with c3: render_kpi("Risk Tier", s_row["pred_risk"].split(" ")[0], s_row["persona"], "red" if s_row["pred_risk_code"] == 2 else "green")
    with c4: render_kpi("Achievements", len(s_ach), "Verified Awards", "amber")

    tab1, tab2, tab3 = st.tabs(["📚 Subject Marks", "🤖 Instant AI Mentor", "🎛️ CGPA Simulator"])
    with tab1:
        st.dataframe(s_sub[["subject_code", "subject_name", "attendance_pct", "internal_1", "internal_2", "lab_score", "assignment_score", "late_submissions"]], use_container_width=True, hide_index=True)
        fig = px.bar(s_sub, x="subject_name", y=["internal_1", "internal_2", "lab_score"], barmode="group", title="Subject-Wise Score Comparison")
        st.plotly_chart(style_plotly(fig), use_container_width=True)

    with tab2:
        weak_s = s_sub.assign(tot=s_sub["internal_1"] + s_sub["internal_2"] + s_sub["lab_score"] + s_sub["assignment_score"]).sort_values("tot").iloc[0]
        best_s = s_sub.assign(tot=s_sub["internal_1"] + s_sub["internal_2"] + s_sub["lab_score"] + s_sub["assignment_score"]).sort_values("tot", ascending=False).iloc[0]
        st.success(f"**Strongest Subject:** {best_s['subject_name']} ({best_s['tot']:.1f}/85)")
        st.warning(f"**Priority Focus Subject:** {weak_s['subject_name']} ({weak_s['tot']:.1f}/85)")
        st.markdown(f"""
        - **Attendance Guidance:** {'Maintain above 80% buffer.' if s_row['attendance_pct'] >= 75 else 'Urgent: Attend all upcoming classes to cross 75% eligibility.'}
        - **Study Strategy:** Increase daily self-study from `{s_row['study_hours_daily']} hrs` to `3.5 hrs` focusing on **{weak_s['subject_name']}**.
        - **Capstone Project Idea:** Build an applied **{s_row['dept_code']}** system anchored in **{best_s['subject_name']}**.
        """)

    with tab3:
        s_att = st.slider("Target Attendance (%)", 40.0, 100.0, float(s_row["attendance_pct"]))
        s_i2 = st.slider("Target Internal 2 (/25)", 0.0, 25.0, float(s_row["internal_2"]))
        s_st = st.slider("Daily Study Hours", 0.5, 8.0, float(s_row["study_hours_daily"]))
        sim_cgpa = float(np.clip(
            0.28 * s_row["prev_cgpa"] + 0.10 * ((s_row["internal_1"] + s_i2) / 50 * 10)
            + 0.12 * (s_row["lab_score"] / 25 * 10) + 0.15 * (s_att / 10)
            + 0.10 * s_row["assignment_score"] + 0.10 * np.clip(s_st * 1.4, 0, 10)
            + 0.08 * np.clip(s_row["lms_logins_weekly"] / 2.2, 0, 10)
            - 0.18 * (s_row["late_submissions"] / 3.0) + 0.6,
            3.5, 10.0,
        ))
        st.info(f"Simulated Final CGPA: **{sim_cgpa:.2f}** ({sim_cgpa - s_row['pred_cgpa']:+.2f})")

elif st.session_state.role == "Teacher":
    tid = st.session_state.entity_id
    t_info = teachers_df[teachers_df["teacher_id"] == tid].iloc[0]
    t_rec = records_df[records_df["teacher_id"] == tid].merge(students_df[["student_id", "name", "year_of_study"]], on="student_id")
    render_hero(f"👩‍🏫 {t_info['subject_name']} ({t_info['subject_code']})", f"Faculty: {t_info['teacher_name']} • Instant Local SQLite Updates")

    sel_s = st.selectbox("Select Student to Update", (t_rec["student_id"] + " — " + t_rec["name"]).tolist())
    sid = sel_s.split(" — ")[0]
    rec = t_rec[t_rec["student_id"] == sid].iloc[0]
    with st.form("t_edit"):
        att = st.number_input("Attendance %", 0.0, 100.0, float(rec["attendance_pct"]), step=0.5)
        i1 = st.number_input("Internal 1 (/25)", 0.0, 25.0, float(rec["internal_1"]), step=0.5)
        i2 = st.number_input("Internal 2 (/25)", 0.0, 25.0, float(rec["internal_2"]), step=0.5)
        if st.form_submit_button("Save Locally", type="primary"):
            conn = get_conn()
            conn.execute(
                "UPDATE subject_records SET attendance_pct=?, internal_1=?, internal_2=? WHERE student_id=? AND teacher_id=?",
                (att, i1, i2, sid, tid),
            )
            conn.commit()
            conn.close()
            st.cache_data.clear()
            st.success("Saved instantly to local IndexedDB!")
            st.rerun()
    st.dataframe(t_rec[["student_id", "name", "year_of_study", "attendance_pct", "internal_1", "internal_2", "lab_score"]], use_container_width=True, hide_index=True)

else:
    scope = students_df if st.session_state.role == "Main Admin" else students_df[students_df["dept_code"] == st.session_state.entity_id]
    render_hero(f"🏛️ {st.session_state.role} Overview", f"Total Students: {len(scope)} • Instant Client-Side Analytics")
    c1, c2, c3 = st.columns(3)
    with c1: render_kpi("Students", len(scope), "Active Cohort")
    with c2: render_kpi("Avg Predicted CGPA", f"{scope['pred_cgpa'].mean():.2f}", "10-Point Scale", "green")
    with c3: render_kpi("High-Risk Alerts", int((scope["pred_risk_code"] == 2).sum()), "Requires Mentoring", "red")
    fig_r = px.bar(scope, x="dept_code", color="pred_risk", barmode="group", color_discrete_map=RISK_COLORS, title="Risk Distribution")
    st.plotly_chart(style_plotly(fig_r), use_container_width=True)
    st.dataframe(scope[["student_id", "name", "dept_code", "year_of_study", "attendance_pct", "pred_cgpa", "pred_risk", "persona"]], use_container_width=True, hide_index=True)


