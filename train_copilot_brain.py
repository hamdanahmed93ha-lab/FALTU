import os
import sqlite3
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_NAME = os.path.join(BASE_DIR, "akatsuki.db")
COACH_BUNDLE_PATH = os.path.join(BASE_DIR, "academic_coach_model.pkl")

# Rich training corpus for Student Copilot NLU (7 distinct academic advisory intents)
INTENT_TRAINING_DATA = [
    # 1. WEAKNESS_DIAGNOSIS
    ("where am i lacking and where do i have to improve", "WEAKNESS_DIAGNOSIS"),
    ("which subject am i weakest in", "WEAKNESS_DIAGNOSIS"),
    ("what are my weak areas", "WEAKNESS_DIAGNOSIS"),
    ("why is my risk score high", "WEAKNESS_DIAGNOSIS"),
    ("which subject should i study first", "WEAKNESS_DIAGNOSIS"),
    ("diagnose my academic problems", "WEAKNESS_DIAGNOSIS"),
    ("am i failing any course", "WEAKNESS_DIAGNOSIS"),
    ("what topics do i need to revise", "WEAKNESS_DIAGNOSIS"),
    ("analyze my subject performance", "WEAKNESS_DIAGNOSIS"),
    ("show my bottlenecks and gaps", "WEAKNESS_DIAGNOSIS"),

    # 2. CGPA_RECOVERY
    ("how can i increase my cgpa", "CGPA_RECOVERY"),
    ("how do i raise my gpa and marks", "CGPA_RECOVERY"),
    ("what if i score better in internal 2", "CGPA_RECOVERY"),
    ("simulate my target cgpa", "CGPA_RECOVERY"),
    ("how many marks do i need to pass safely", "CGPA_RECOVERY"),
    ("improve my semester result", "CGPA_RECOVERY"),
    ("boost my overall grade", "CGPA_RECOVERY"),
    ("how can i reach 8 cgpa", "CGPA_RECOVERY"),
    ("recovery plan for low internal marks", "CGPA_RECOVERY"),
    ("lift my predicted score", "CGPA_RECOVERY"),

    # 3. ATTENDANCE_CHECK
    ("am i eligible for final exams", "ATTENDANCE_CHECK"),
    ("check my 75 percent attendance", "ATTENDANCE_CHECK"),
    ("how many classes do i need to attend", "ATTENDANCE_CHECK"),
    ("do i have attendance shortage", "ATTENDANCE_CHECK"),
    ("can i skip a class safely", "ATTENDANCE_CHECK"),
    ("how many lectures can i miss", "ATTENDANCE_CHECK"),
    ("will i get debarred for low attendance", "ATTENDANCE_CHECK"),
    ("attendance recovery calculation", "ATTENDANCE_CHECK"),

    # 4. PROJECT_IDEAS
    ("suggest a capstone project for me", "PROJECT_IDEAS"),
    ("give me hackathon ideas based on my best subject", "PROJECT_IDEAS"),
    ("what should i build for my final year project", "PROJECT_IDEAS"),
    ("recommend coding or research projects", "PROJECT_IDEAS"),
    ("project ideas matching my department", "PROJECT_IDEAS"),
    ("what mini project can i put on my resume", "PROJECT_IDEAS"),
    ("give me 3 project topics", "PROJECT_IDEAS"),
    ("build something using my strongest subject", "PROJECT_IDEAS"),

    # 5. CAREER_ROADMAP
    ("what career path suits my marks", "CAREER_ROADMAP"),
    ("which certifications should i do", "CAREER_ROADMAP"),
    ("how do i prepare for placements and internships", "CAREER_ROADMAP"),
    ("job roles for my degree", "CAREER_ROADMAP"),
    ("how to improve my resume and achievements", "CAREER_ROADMAP"),
    ("internship advice for my year", "CAREER_ROADMAP"),
    ("what skills do companies look for", "CAREER_ROADMAP"),

    # 6. PEER_BENCHMARK
    ("how do i compare with my classmates", "PEER_BENCHMARK"),
    ("what is my rank in my department", "PEER_BENCHMARK"),
    ("am i above or below department average", "PEER_BENCHMARK"),
    ("compare my marks with peers", "PEER_BENCHMARK"),
    ("where do i stand in my batch", "PEER_BENCHMARK"),
    ("my percentile in class", "PEER_BENCHMARK"),

    # 7. STUDY_SCHEDULE
    ("make a 7 day study timetable for me", "STUDY_SCHEDULE"),
    ("how many hours should i study daily", "STUDY_SCHEDULE"),
    ("daily routine to clear backlogs and late assignments", "STUDY_SCHEDULE"),
    ("give me a weekly revision schedule", "STUDY_SCHEDULE"),
    ("time management tips for exams", "STUDY_SCHEDULE"),
    ("plan my week for internal preparation", "STUDY_SCHEDULE"),
]

BOTTLENECK_LABELS = {
    0: "Thriving — Ready for Honors & Capstone",
    1: "Attendance & Lecture Continuity Deficit",
    2: "Conceptual & Exam-Writing Gap (Internals)",
    3: "Practical & Lab Implementation Gap",
    4: "Assignment & Deadline Discipline Deficit"
}

SUBJECT_FEATURES = [
    "attendance_pct", "internal_1", "internal_2", "lab_score",
    "assignment_score", "late_submissions", "prev_cgpa",
    "study_hours_daily", "lms_logins_weekly"
]


def train_all_copilot_models():
    # 1. Train NLP Intent Classifier (Character + Word n-gram TF-IDF + Calibrated Logistic Regression)
    texts = [t for t, _ in INTENT_TRAINING_DATA]
    labels = [y for _, y in INTENT_TRAINING_DATA]

    nlu_pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")),
        ("clf", LogisticRegression(C=4.0, max_iter=500, random_state=42))
    ])
    nlu_pipeline.fit(texts, labels)
    print(f"Trained Copilot NLP Intent Classifier across {len(set(labels))} intents ({len(texts)} samples).")

    # 2. Train Tabular Diagnostic & Risk Models on live akatsuki.db
    conn = sqlite3.connect(DB_NAME)
    students = pd.read_sql("SELECT * FROM students", conn)
    records = pd.read_sql("SELECT * FROM subject_records", conn)
    conn.close()

    df = records.merge(
        students[["student_id", "dept_code", "year_of_study", "prev_cgpa", "study_hours_daily", "lms_logins_weekly"]],
        on="student_id"
    )

    att_deficit = np.clip((80.0 - df["attendance_pct"]) / 35.0, 0, 1)
    internal_avg = (df["internal_1"] + df["internal_2"]) / 50.0
    exam_deficit = np.clip((0.72 - internal_avg) / 0.50, 0, 1)
    lab_deficit = np.clip((18.0 - df["lab_score"]) / 14.0, 0, 1)
    deadline_deficit = np.clip((df["late_submissions"] * 0.22) + ((7.5 - df["assignment_score"]) / 10.0), 0, 1)

    deficits = np.vstack([att_deficit, exam_deficit, lab_deficit, deadline_deficit]).T
    max_deficit = deficits.max(axis=1)
    dominant_issue = deficits.argmax(axis=1) + 1
    y_bottleneck = np.where(max_deficit < 0.28, 0, dominant_issue)

    subj_total = df["internal_1"] + df["internal_2"] + df["lab_score"] + df["assignment_score"]
    y_subj_risk = ((subj_total < 52.0) | (df["attendance_pct"] < 75.0)).astype(int)

    X = df[SUBJECT_FEATURES]
    X_tr, X_te, yb_tr, yb_te, yr_tr, yr_te = train_test_split(
        X, y_bottleneck, y_subj_risk, test_size=0.2, random_state=42, stratify=y_bottleneck
    )

    bottleneck_clf = RandomForestClassifier(
        n_estimators=250, max_depth=9, random_state=42, class_weight="balanced"
    ).fit(X_tr, yb_tr)

    subj_risk_clf = GradientBoostingClassifier(
        n_estimators=180, max_depth=4, learning_rate=0.07, random_state=42
    ).fit(X_tr, yr_tr)

    print(f"Bottleneck Classifier Accuracy: {accuracy_score(yb_te, bottleneck_clf.predict(X_te)):.2%}")
    print(f"Subject Risk Predictor Accuracy: {accuracy_score(yr_te, subj_risk_clf.predict(X_te)):.2%}")

    joblib.dump({
        "nlu_pipeline": nlu_pipeline,
        "bottleneck_clf": bottleneck_clf,
        "subj_risk_clf": subj_risk_clf,
        "features": SUBJECT_FEATURES,
        "bottleneck_labels": BOTTLENECK_LABELS
    }, COACH_BUNDLE_PATH)
    print(f"Saved upgraded Copilot bundle -> {COACH_BUNDLE_PATH}")


if __name__ == "__main__":
    train_all_copilot_models()