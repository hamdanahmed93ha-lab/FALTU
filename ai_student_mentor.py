import hashlib
import json
import math
import os
import sqlite3
import urllib.error
import urllib.request
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["USE_KERNELS"] = "0"

from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer
from paths_config import get_app_base_dir

BASE_DIR = get_app_base_dir()
DB_NAME = os.path.join(BASE_DIR, "akatsuki.db")
COACH_BUNDLE_PATH = os.path.join(BASE_DIR, "academic_coach_model.pkl")
MAIN_BUNDLE_PATH = os.path.join(BASE_DIR, "spas_ml_bundle.pkl")

MODELS_DIR = os.path.join(BASE_DIR, "models")
FAST_LOCAL_DIR = os.path.join(MODELS_DIR, "fast_copilot")
TRAINED_LOCAL_DIR = os.path.join(BASE_DIR, "trained_akatsuki_copilot")

DEFAULT_FAST_MODEL = (
    FAST_LOCAL_DIR
    if os.path.isdir(FAST_LOCAL_DIR) and os.listdir(FAST_LOCAL_DIR)
    else TRAINED_LOCAL_DIR
)
FAST_TIER_MODEL_ID = os.environ.get("AKATSUKI_FAST_MODEL", DEFAULT_FAST_MODEL)

DEFAULT_ONLINE_MODEL = os.environ.get("AKATSUKI_ONLINE_MODEL", "gemini-2.5-flash")

AGENT_SYSTEM_ROLE = (
    "You are the Akatsuki Academic Agent for F-A-L-T-U ERP. "
    "Act as a proactive academic mentor, study strategist, and career advisor. "
    "Analyze the student's live database metrics (CGPA, attendance, subject scores, risk tier, "
    "class rank, and achievements) and give clear, concrete, encouraging recommendations to improve."
)


def _has_local_weights(path_or_id: str) -> bool:
    return bool(path_or_id) and os.path.isdir(path_or_id) and any(os.listdir(path_or_id))


def _is_online_ready(api_key: str | None = None) -> tuple[bool, str]:
    key = (api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
    if not key:
        return False, ""
    try:
        req = urllib.request.Request("https://generativelanguage.googleapis.com", method="HEAD")
        with urllib.request.urlopen(req, timeout=2.5):
            return True, key
    except Exception:
        return False, key


def _call_online_copilot(
    user_prompt: str,
    api_key: str,
    model_name: str = DEFAULT_ONLINE_MODEL,
    max_tokens: int = 320,
) -> str | None:
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model_name}:generateContent?key={api_key}"
    )
    payload = {
        "systemInstruction": {"parts": [{"text": AGENT_SYSTEM_ROLE}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "temperature": 0.65,
            "topP": 0.9,
            "maxOutputTokens": max_tokens,
        },
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=8.0) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        candidates = body.get("candidates") or []
        if not candidates:
            return None
        parts = (candidates[0].get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts).strip()
        return text or None
    except (urllib.error.URLError, TimeoutError, Exception):
        return None


@st.cache_resource
def _load_bundles():
    coach = joblib.load(COACH_BUNDLE_PATH) if os.path.exists(COACH_BUNDLE_PATH) else None
    main = joblib.load(MAIN_BUNDLE_PATH) if os.path.exists(MAIN_BUNDLE_PATH) else None
    return coach, main


@st.cache_resource
def _get_agent_model(model_source: str):
    if not _has_local_weights(model_source):
        return None, None, "none"

    tok = AutoTokenizer.from_pretrained(model_source, local_files_only=True)
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    try:
        mdl = AutoModelForSeq2SeqLM.from_pretrained(
            model_source,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
            local_files_only=True,
        )
        arch = "seq2seq"
    except Exception:
        mdl = AutoModelForCausalLM.from_pretrained(
            model_source,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
            local_files_only=True,
        )
        arch = "causal"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mdl.to(device)
    mdl.eval()
    return tok, mdl, arch


@st.cache_data(ttl=30)
def _compute_peer_standing(dept_code: str, year_of_study: str, student_id: str, attendance_pct: float) -> dict:
    if not os.path.exists(DB_NAME):
        return {"rank": 1, "total": 1, "percentile": 50.0, "dept_avg_att": 80.0, "dept_avg_marks": 55.0}
    conn = sqlite3.connect(DB_NAME)
    peers = pd.read_sql(
        """SELECT s.student_id,
                  AVG(r.attendance_pct) AS att,
                  AVG(r.internal_1 + r.internal_2 + r.lab_score + r.assignment_score) AS sub_avg
           FROM students s
           JOIN subject_records r ON s.student_id = r.student_id
           WHERE s.dept_code = ? AND s.year_of_study = ?
           GROUP BY s.student_id""",
        conn,
        params=(dept_code, year_of_study),
    )
    conn.close()
    if peers.empty:
        return {"rank": 1, "total": 1, "percentile": 50.0, "dept_avg_att": 80.0, "dept_avg_marks": 55.0}

    peers["composite"] = peers["sub_avg"] * 0.7 + peers["att"] * 0.3
    peers = peers.sort_values(by="composite", ascending=False).reset_index(drop=True)
    idx_list = peers.index[peers["student_id"] == student_id].tolist()
    rank = (idx_list[0] + 1) if idx_list else len(peers)
    total = len(peers)
    percentile = round(100.0 * (1.0 - (rank - 1) / max(1, total)), 1)
    return {
        "rank": rank,
        "total": total,
        "percentile": percentile,
        "dept_avg_att": round(float(peers["att"].mean()), 1),
        "dept_avg_marks": round(float(peers["sub_avg"].mean()), 1),
    }


@st.cache_data(ttl=30)
def _fetch_student_notes_context(student_id: str, subject_codes_tuple: tuple) -> str:
    if not os.path.exists(DB_NAME):
        return "No shared subject notes found."
    conn = sqlite3.connect(DB_NAME)
    try:
        notes_df = pd.read_sql(
            "SELECT subject_code, subject_name, teacher_name, title, content, target_scope, selected_student_ids FROM subject_notes ORDER BY note_id DESC",
            conn,
        )
    except Exception:
        conn.close()
        return "No shared subject notes found."
    conn.close()

    if notes_df.empty:
        return "No shared subject notes found."

    allowed_codes = set(subject_codes_tuple)
    matched_notes = []
    for _, nr in notes_df.iterrows():
        if allowed_codes and nr["subject_code"] not in allowed_codes:
            continue
        scope = str(nr["target_scope"] or "ALL").upper()
        if scope == "SELECTED":
            sel_ids = {x.strip() for x in str(nr["selected_student_ids"] or "").split(",") if x.strip()}
            if student_id not in sel_ids:
                continue
        snippet = " ".join(str(nr["content"] or "").replace("#", "").replace("*", "").split())[:130]
        matched_notes.append(
            f"[{nr['subject_code']} - {nr['subject_name']} | Faculty: {nr['teacher_name']}] {nr['title']}: {snippet}"
        )
        if len(matched_notes) >= 6:
            break

    return " | ".join(matched_notes) if matched_notes else "No shared subject notes found."


def _simulate_counterfactual_cgpa(s_row: pd.Series, main_bundle: dict) -> tuple:
    curr_cgpa = float(s_row["pred_cgpa"])
    if main_bundle is None:
        return curr_cgpa, min(9.8, round(curr_cgpa + 0.55, 2)), "Improving Internal 2 & Attendance"

    reg = main_bundle["regressor"]
    improved = pd.DataFrame([{
        "attendance_pct": max(float(s_row["attendance_pct"]), 88.0),
        "prev_cgpa": float(s_row["prev_cgpa"]),
        "internal_1": float(s_row["internal_1"]),
        "internal_2": max(float(s_row["internal_2"]), 21.5),
        "lab_score": max(float(s_row["lab_score"]), 22.0),
        "assignment_score": max(float(s_row["assignment_score"]), 9.0),
        "late_submissions": 0,
        "lms_logins_weekly": max(int(s_row["lms_logins_weekly"]), 12),
        "study_hours_daily": max(float(s_row["study_hours_daily"]), 3.5),
    }])
    sim_cgpa = float(np.clip(reg.predict(improved)[0], 3.5, 10.0))
    if sim_cgpa <= curr_cgpa:
        sim_cgpa = min(9.9, round(curr_cgpa + 0.35, 2))
    return round(curr_cgpa, 2), round(sim_cgpa, 2), "Internal 2 >= 21.5/25, Attendance >= 88%, 0 Late Submissions"


def _agent_generate_local(
    user_prompt: str,
    max_tokens: int = 120,
    variation_seed: int = 0,
    model_source: str = FAST_TIER_MODEL_ID,
) -> str:
    tok, mdl, arch = _get_agent_model(model_source)
    if tok is None or mdl is None or arch == "none":
        return f"Local model not found at `{model_source}`. Make sure `models/fast_copilot` is populated inside the app directory."

    torch.manual_seed(variation_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(variation_seed)

    try:
        target_device = next(mdl.parameters()).device

        if arch == "causal" and hasattr(tok, "apply_chat_template") and tok.chat_template:
            messages = [
                {"role": "system", "content": AGENT_SYSTEM_ROLE},
                {"role": "user", "content": user_prompt},
            ]
            formatted_prompt = tok.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            formatted_prompt = f"{AGENT_SYSTEM_ROLE}\n\n{user_prompt}"

        inputs = tok(formatted_prompt, return_tensors="pt", max_length=448, truncation=True).to(target_device)

        gen_kwargs = {
            "max_new_tokens": max_tokens,
            "num_beams": 1,
            "do_sample": False,
            "repetition_penalty": 1.12,
            "pad_token_id": tok.eos_token_id or tok.pad_token_id,
        }

        with torch.inference_mode():
            outputs = mdl.generate(**inputs, **gen_kwargs)

        if arch == "causal":
            input_len = inputs["input_ids"].shape[1]
            gen_ids = outputs[0][input_len:]
        else:
            gen_ids = outputs[0]

        text = tok.decode(gen_ids, skip_special_tokens=True).strip()
        return text if text else "Agent returned an empty response. Try asking again with slightly more detail."
    except Exception as e:
        return f"Agent generation error: {e}"


def analyze_student_holistically(s_row: pd.Series, s_subjects: pd.DataFrame, s_achs: pd.DataFrame) -> dict:
    dept = s_row["dept_code"]
    year = s_row["year_of_study"]
    coach_bundle, main_bundle = _load_bundles()

    sub_df = s_subjects.copy()
    sub_df["total_score"] = sub_df["internal_1"] + sub_df["internal_2"] + sub_df["lab_score"] + sub_df["assignment_score"]

    if coach_bundle is not None:
        b_clf = coach_bundle["bottleneck_clf"]
        r_clf = coach_bundle["subj_risk_clf"]
        feats = coach_bundle["features"]
        b_labels = coach_bundle["bottleneck_labels"]

        X_sub = sub_df.copy()
        X_sub["prev_cgpa"] = float(s_row["prev_cgpa"])
        X_sub["study_hours_daily"] = float(s_row["study_hours_daily"])
        X_sub["lms_logins_weekly"] = int(s_row["lms_logins_weekly"])

        risk_probs = r_clf.predict_proba(X_sub[feats])[:, 1]
        bottleneck_preds = b_clf.predict(X_sub[feats])

        sub_df["ml_risk_prob"] = (risk_probs * 100).round(1)
        sub_df["ml_diagnosis"] = [b_labels[int(c)] for c in bottleneck_preds]
    else:
        sub_df["ml_risk_prob"] = np.where(sub_df["total_score"] < 52, 78.0, 22.0)
        sub_df["ml_diagnosis"] = "Run train_copilot_brain.py"

    best_sub = sub_df.sort_values(by=["total_score", "ml_risk_prob"], ascending=[False, True]).iloc[0]
    weak_sub = sub_df.sort_values(by=["ml_risk_prob", "total_score"], ascending=[False, True]).iloc[0]

    target_total = 62.0
    score_gap = max(0.0, round(target_total - float(weak_sub["total_score"]), 1))

    total_classes = 180
    attended_classes = int(round((s_row["attendance_pct"] / 100.0) * total_classes))
    if s_row["attendance_pct"] < 75.0:
        classes_needed = max(1, math.ceil((0.75 * total_classes - attended_classes) / 0.25))
        att_status = f"Shortage Alert: Attend {classes_needed} consecutive upcoming classes without absence to cross 75.0%."
    else:
        safe_buffer = max(0, math.floor((attended_classes - 0.75 * total_classes) / 0.75))
        att_status = f"Eligible: Safely above 75.0% with a buffer of {safe_buffer} classes."

    peer_stats = _compute_peer_standing(
        dept, year, s_row["student_id"], float(s_row["attendance_pct"])
    )
    curr_cgpa, sim_cgpa, sim_conditions = _simulate_counterfactual_cgpa(s_row, main_bundle)

    diagnostics = [
        f"Focus on **{weak_sub['subject_name']}** (`{weak_sub['total_score']:.1f}/85`, ML Risk `{weak_sub['ml_risk_prob']}%`) — Bottleneck: *{weak_sub['ml_diagnosis']}*.",
        f"Target gap in *{weak_sub['subject_name']}*: **+{score_gap} marks** toward a `62.0/85` safe benchmark.",
        att_status,
    ]

    projects = [
        {
            "title": f"{dept} {best_sub['subject_name']} Analytics & Decision Tool",
            "level": year,
            "stack": f"{dept} Core Tools & Python",
            "anchor_subject": best_sub["subject_name"],
            "outcome": f"Applies strengths in {best_sub['subject_name']} ({best_sub['total_score']:.1f}/85) to solve a real {dept} workflow.",
        }
    ]

    return {
        "sub_diagnostics_df": sub_df[["subject_code", "subject_name", "teacher_name", "attendance_pct", "total_score", "ml_risk_prob", "ml_diagnosis"]],
        "best_subject": best_sub,
        "weak_subject": weak_sub,
        "score_gap": score_gap,
        "att_status": att_status,
        "diagnostics": diagnostics,
        "projects": projects,
        "career_role": f"{dept} Academic & Applied Agent Track",
        "cert_rec": f"{dept} Domain Specialization",
        "milestone_rec": f"{len(s_achs)} verified achievement(s) logged",
        "portfolio_gap": "Use the Ask AI Copilot tab for fresh agentic guidance",
        "peer_stats": peer_stats,
        "curr_cgpa": curr_cgpa,
        "sim_cgpa": sim_cgpa,
        "sim_conditions": sim_conditions,
        "year": year,
    }


def answer_copilot_question(
    question: str,
    s_row: pd.Series,
    s_subjects: pd.DataFrame,
    s_achs: pd.DataFrame,
    model_id: str | None = None,
    fast_model_id: str | None = None,
    api_key: str | None = None,
    online_model_name: str | None = None,
) -> str:
    analysis = analyze_student_holistically(s_row, s_subjects, s_achs)
    best = analysis["best_subject"]
    weak = analysis["weak_subject"]
    peers = analysis["peer_stats"]

    if "agent_turn_counter" not in st.session_state:
        st.session_state["agent_turn_counter"] = 0
    if "recent_agent_replies" not in st.session_state:
        st.session_state["recent_agent_replies"] = []

    st.session_state["agent_turn_counter"] += 1
    turn_num = st.session_state["agent_turn_counter"]

    subj_lines = "; ".join([
        f"{r['subject_name']} (Att={r['attendance_pct']}%, Int1={r['internal_1']}/25, Int2={r['internal_2']}/25, Lab={r['lab_score']}/25, Assign={r['assignment_score']}/10, Late={r['late_submissions']})"
        for _, r in s_subjects.iterrows()
    ])
    ach_list = ", ".join(s_achs["title"].tolist()) if not s_achs.empty else "None"
    sub_codes_tuple = tuple(s_subjects["subject_code"].dropna().unique().tolist())
    notes_summary = _fetch_student_notes_context(str(s_row["student_id"]), sub_codes_tuple)

    live_context = (
        f"Student: {s_row['name']} ({s_row['dept_code']}, {s_row['year_of_study']}, Sem {int(s_row['semester'])}). "
        f"Previous CGPA: {float(s_row['prev_cgpa']):.2f}, Predicted CGPA: {float(s_row['pred_cgpa']):.2f}, Simulated Target CGPA: {analysis['sim_cgpa']:.2f}. "
        f"Risk Tier: {s_row['pred_risk']} ({s_row['persona']}). "
        f"Overall Attendance: {float(s_row['attendance_pct']):.1f}%, Daily Study: {s_row['study_hours_daily']} hrs/day, Weekly LMS Logins: {int(s_row['lms_logins_weekly'])}. "
        f"Class Rank: #{peers['rank']}/{peers['total']} ({peers['percentile']}th percentile). "
        f"Strongest Subject: {best['subject_name']} ({best['total_score']:.1f}/85). "
        f"Weakest Subject: {weak['subject_name']} ({weak['total_score']:.1f}/85, Risk={weak['ml_risk_prob']}%, Bottleneck={weak['ml_diagnosis']}). "
        f"Verified Achievements: {ach_list}. "
        f"Subject Breakdown: {subj_lines}."
    )

    q_lower = question.lower()
    is_list_query = any(
        k in q_lower for k in ["10", "5", "list", "suggest", "project", "plan", "schedule", "step", "lacking", "improve"]
    )
    local_token_budget = 160 if is_list_query else 105
    online_token_budget = 450 if is_list_query else 260

    user_prompt = (
        f"Turn #{turn_num}. Give clear, structured, actionable academic mentoring grounded in the student's metrics.\n"
        f"Student Question: {question.strip()}\n"
        f"Student Profile Telemetry: {live_context}"
    )

    prefer_online = (model_id or "AUTO_HYBRID").strip() != "FORCE_OFFLINE"
    if prefer_online:
        online_ok, key_val = _is_online_ready(api_key)
        if online_ok:
            chosen_online_model = (online_model_name or DEFAULT_ONLINE_MODEL).strip()
            online_reply = _call_online_copilot(
                user_prompt,
                api_key=key_val,
                model_name=chosen_online_model,
                max_tokens=online_token_budget,
            )
            if online_reply:
                st.session_state["recent_agent_replies"].append(online_reply)
                st.session_state["recent_agent_replies"] = st.session_state["recent_agent_replies"][-12:]
                return f"`Online Fast Mode • Model: {chosen_online_model} • Turn #{turn_num}`\n\n{online_reply}"

    chosen_fast = (fast_model_id or FAST_TIER_MODEL_ID).strip()
    seed = int(hashlib.md5(f"{question}|{turn_num}|{chosen_fast}".encode("utf-8")).hexdigest()[:8], 16)
    local_reply = _agent_generate_local(
        user_prompt,
        max_tokens=local_token_budget,
        variation_seed=seed,
        model_source=chosen_fast,
    )

    if local_reply:
        st.session_state["recent_agent_replies"].append(local_reply)
        st.session_state["recent_agent_replies"] = st.session_state["recent_agent_replies"][-12:]

    model_badge = os.path.basename(chosen_fast.rstrip("/\\")) or "Local Agent"
    return f"`Offline Fast Mode • Model: {model_badge} • Turn #{turn_num}`\n\n{local_reply}"