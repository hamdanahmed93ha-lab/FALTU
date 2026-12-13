import joblib
import pandas as pd
import numpy as np
import shap
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, r2_score
from xgboost import XGBClassifier, XGBRegressor

FEATURES = [
    "attendance_pct", "prev_cgpa", "internal_1", "internal_2",
    "lab_score", "assignment_score", "late_submissions",
    "lms_logins_weekly", "study_hours_daily"
]

def train_all_models():
    df = pd.read_csv("bca_students_data.csv")
    X = df[FEATURES]
    y_class = df["risk_level"]
    y_reg = df["final_cgpa"]

    X_train, X_test, yc_train, yc_test, yr_train, yr_test = train_test_split(
        X, y_class, y_reg, test_size=0.2, random_state=42, stratify=y_class
    )

    # 1. Benchmark Classifiers (Save these numbers for your Viva & Project Report!)
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=150, random_state=42),
        "XGBoost Classifier": XGBClassifier(n_estimators=150, max_depth=4, learning_rate=0.08, random_state=42)
    }

    print("\n--- CLASSIFICATION MODEL BENCHMARK ---")
    best_clf = None
    for name, model in models.items():
        model.fit(X_train, yc_train)
        preds = model.predict(X_test)
        acc = accuracy_score(yc_test, preds)
        f1 = f1_score(yc_test, preds, average="weighted")
        print(f"{name:22s} | Accuracy: {acc:.2%} | Weighted F1: {f1:.4f}")
        if name == "XGBoost Classifier":
            best_clf = model

    # 2. Train XGBoost CGPA Regressor
    reg_model = XGBRegressor(n_estimators=150, max_depth=4, learning_rate=0.08, random_state=42)
    reg_model.fit(X_train, yr_train)
    reg_preds = reg_model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(yr_test, reg_preds))
    r2 = r2_score(yr_test, reg_preds)
    print(f"\n--- CGPA REGRESSION METRICS ---")
    print(f"XGBoost Regressor      | RMSE: {rmse:.4f} CGPA | R² Score: {r2:.4f}")

    # 3. Train K-Means Student Persona Clustering (4 Clusters)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    df["cluster"] = kmeans.fit_predict(X_scaled)

    # Map clusters dynamically based on mean CGPA and Attendance
    cluster_summary = df.groupby("cluster")[["final_cgpa", "attendance_pct"]].mean()
    sorted_clusters = cluster_summary.sort_values(by=["final_cgpa", "attendance_pct"], ascending=False).index.tolist()
    persona_map = {
        sorted_clusters[0]: "Consistent High Achiever",
        sorted_clusters[1]: "Steady Performer",
        sorted_clusters[2]: "Potential / Low Engagement",
        sorted_clusters[3]: "Critical At-Risk"
    }
    print("\n--- K-MEANS PERSONA MAPPING ---")
    for cid, label in persona_map.items():
        print(f"Cluster {cid} -> {label} (Avg CGPA: {cluster_summary.loc[cid, 'final_cgpa']:.2f}, Att: {cluster_summary.loc[cid, 'attendance_pct']:.1f}%)")

    # 4. Initialize SHAP Explainer for Explainable AI
    explainer = shap.TreeExplainer(reg_model)

    # Save all artifacts
    artifacts = {
        "classifier": best_clf,
        "regressor": reg_model,
        "scaler": scaler,
        "kmeans": kmeans,
        "persona_map": persona_map,
        "explainer": explainer,
        "features": FEATURES
    }
    joblib.dump(artifacts, "spas_ml_bundle.pkl")
    print("\nSaved all trained models & SHAP explainer to: spas_ml_bundle.pkl")

if __name__ == "__main__":
    train_all_models()