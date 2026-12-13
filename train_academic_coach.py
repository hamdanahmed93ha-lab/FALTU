import os
import sqlite3
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_NAME = os.path.join(BASE_DIR, "akatsuki.db")
COACH_BUNDLE_PATH = os.path.join(BASE_DIR, "academic_coach_model.pkl")

BOTTLENECK_LABELS = {
    0: "Thriving — Ready for Honors & Capstone",
    1: "Attendance & Lecture Continuity Deficit",
    2: "Conceptual & Exam-Writing Gap (Internals)",
    3: "Practical & Lab Implementation Gap",
    4: "Assignment & Deadline Discipline Deficit"
}

SUBJECT_FEATURES = [
    "attendance_pct",
    "internal_1",
    "internal_2",
    "lab_score",
    "assignment_score",
    "late_submissions",
    "prev_cgpa",
    "study_hours_daily",
    "lms_logins_weekly"
]


def train_diagnostic_coach():
    conn = sqlite3.connect(DB_NAME)
    students = pd.read_sql("SELECT * FROM students", conn)
    records = pd.read_sql("SELECT * FROM subject_records", conn)
    conn.close()

    df = records.merge(
        students[["student_id", "dept_code", "year_of_study", "prev_cgpa", "study_hours_daily", "lms_logins_weekly"]],
        on="student_id"
    )

    # Compute normalized component gaps (0.0 to 1.0 deficit scale) to label training data
    att_deficit = np.clip((80.0 - df["attendance_pct"]) / 35.0, 0, 1)
    internal_avg = (df["internal_1"] + df["internal_2"]) / 50.0
    exam_deficit = np.clip((0.72 - internal_avg) / 0.50, 0, 1)
    lab_deficit = np.clip((18.0 - df["lab_score"]) / 14.0, 0, 1)
    deadline_deficit = np.clip((df["late_submissions"] * 0.22) + ((7.5 - df["assignment_score"]) / 10.0), 0, 1)

    deficits = np.vstack([att_deficit, exam_deficit, lab_deficit, deadline_deficit]).T
    max_deficit = deficits.max(axis=1)
    dominant_issue = deficits.argmax(axis=1) + 1  # 1..4

    # Label 0 if all components are healthy (max_deficit < 0.28), else dominant bottleneck
    y_bottleneck = np.where(max_deficit < 0.28, 0, dominant_issue)

    # Subject-level at-risk target (1 if total subject score < 52/85 or attendance < 75%)
    subj_total = df["internal_1"] + df["internal_2"] + df["lab_score"] + df["assignment_score"]
    y_subj_risk = ((subj_total < 52.0) | (df["attendance_pct"] < 75.0)).astype(int)

    X = df[SUBJECT_FEATURES]

    X_tr, X_te, yb_tr, yb_te, yr_tr, yr_te = train_test_split(
        X, y_bottleneck, y_subj_risk, test_size=0.2, random_state=42, stratify=y_bottleneck
    )

    bottleneck_clf = RandomForestClassifier(
        n_estimators=200, max_depth=8, random_state=42, class_weight="balanced"
    ).fit(X_tr, yb_tr)

    subj_risk_clf = GradientBoostingClassifier(
        n_estimators=150, max_depth=4, learning_rate=0.08, random_state=42
    ).fit(X_tr, yr_tr)

    b_acc = accuracy_score(yb_te, bottleneck_clf.predict(X_te))
    r_acc = accuracy_score(yr_te, subj_risk_clf.predict(X_te))

    print(f"Trained Root-Cause Bottleneck Classifier — Test Accuracy: {b_acc:.2%}")
    print(f"Trained Subject-Level Risk Predictor     — Test Accuracy: {r_acc:.2%}")

    joblib.dump({
        "bottleneck_clf": bottleneck_clf,
        "subj_risk_clf": subj_risk_clf,
        "features": SUBJECT_FEATURES,
        "bottleneck_labels": BOTTLENECK_LABELS
    }, COACH_BUNDLE_PATH)
    print(f"Saved trained academic coach bundle -> {COACH_BUNDLE_PATH}")


if __name__ == "__main__":
    train_diagnostic_coach()