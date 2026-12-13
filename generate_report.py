from docx import Document
from docx.shared import Pt, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH

def create_project_report():
    doc = Document()

    # Title Page
    title = doc.add_heading("F-A-L-T-U (FAKIRCHAND AND LAKIRCHAND TRUST UNIVERSITY): HIERARCHICAL STUDENT PERFORMANCE ANALYSIS & EXPLAINABLE EARLY-WARNING SYSTEM", 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    sub = doc.add_paragraph("A Final Year Project Report Submitted in Partial Fulfillment of the Requirements for the Degree of\nBACHELOR OF COMPUTER APPLICATIONS (BCA)\n\nAcademic Year: 2026")
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_page_break()

    # Abstract
    doc.add_heading("ABSTRACT", level=1)
    doc.add_paragraph(
        "Higher education institutions collect extensive academic, attendance, and co-curricular records across multiple undergraduate departments, "
        "yet traditional academic systems rely on reactive post-semester reporting. F-A-L-T-U (Fakirchand and Lakirchand Trust University) is an industry-grade, multi-department Student Performance "
        "Analysis System engineered using Python, SQLite (3NF), XGBoost, K-Means, SHAP (Explainable AI), and Streamlit. The platform models a four-tier "
        "university hierarchy—Main University Administration, Department Heads (BCA, BBA, BCom, BSc, BTech), Subject Teachers, and 702 Students across three academic years—secured "
        "with SHA-256 role-based authentication. Supervised XGBoost models forecast final CGPA and classify academic risk tiers (Safe, Moderate Risk, High Risk), "
        "while K-Means clustering uncovers behavioral student personas. Integrated SHAP feature attributions and a real-time 'What-If' intervention simulator empower faculty "
        "and students to take proactive, data-driven corrective actions."
    )

    # Chapter 1
    doc.add_heading("1. INTRODUCTION & OBJECTIVES", level=1)
    objectives = [
        "Design a normalized 3NF relational database modeling University Main Admin -> Department HODs -> Subject Teachers -> Students & Achievements.",
        "Implement SHA-256 password-authenticated Role-Based Access Control (RBAC) across all four institutional tiers.",
        "Build a dual machine learning pipeline combining XGBoost Regression (CGPA prediction), XGBoost Classification (early-warning risk tiers), and K-Means clustering.",
        "Integrate Explainable AI (SHAP) and an interactive 'What-If' simulator to quantify how attendance, internal scores, and assignment punctuality impact outcomes."
    ]
    for obj in objectives:
        doc.add_paragraph(obj, style="List Bullet")

    # Chapter 2
    doc.add_heading("2. SYSTEM ARCHITECTURE & DATABASE DESIGN", level=1)
    doc.add_paragraph(
        "The system follows a three-tier modular architecture:\n"
        "1. Presentation Layer: Interactive web dashboards built with Streamlit and Plotly.\n"
        "2. Intelligence & XAI Layer: Pre-trained XGBoost models, StandardScaler + K-Means clusterer, SHAP TreeExplainer, and academic recovery advisor.\n"
        "3. Data Persistence Layer: Normalized SQLite relational database (akatsuki.db) enforcing primary and foreign key constraints."
    )

    # Chapter 3: ML Benchmark Table
    doc.add_heading("3. EXPERIMENTAL RESULTS & MODEL BENCHMARKING", level=1)
    table = doc.add_table(rows=1, cols=4)
    table.style = "Table Grid"
    hdr = table.rows[0].cells
    hdr[0].text = "Algorithm / Model"
    hdr[1].text = "Task"
    hdr[2].text = "Evaluation Metrics"
    hdr[3].text = "System Role"

    rows_data = [
        ("Logistic Regression", "Risk Classification", "Accuracy: 76.67% | Weighted F1: 0.7617", "Linear Baseline Benchmark"),
        ("Random Forest", "Risk Classification", "Accuracy: 75.83% | Weighted F1: 0.7419", "Bagging Ensemble Benchmark"),
        ("XGBoost Classifier", "Multi-Class Risk Tier", "Accuracy: 75.83% | Weighted F1: 0.7523", "Early-Warning Risk Engine"),
        ("XGBoost Regressor", "Final CGPA Forecast", "RMSE: 0.4374 | R² Score: 0.6075", "CGPA & What-If Simulator"),
        ("K-Means (k=4)", "Persona Segmentation", "4 Behavioral Clusters", "Student Archetype Discovery"),
    ]
    for alg, task, met, role in rows_data:
        row_cells = table.add_row().cells
        row_cells[0].text = alg
        row_cells[1].text = task
        row_cells[2].text = met
        row_cells[3].text = role

    # Chapter 4: Conclusion
    doc.add_heading("4. CONCLUSION & FUTURE SCOPE", level=1)
    doc.add_paragraph(
        "F-A-L-T-U (Fakirchand and Lakirchand Trust University) transforms passive academic record-keeping into a transparent, proactive mentoring platform. "
        "Future enhancements include automated SMTP email notifications, LMS/biometric attendance API integration, and longitudinal semester forecasting."
    )

    doc.save("FALTU_University_BCA_Project_Report.docx")
    print("Saved: FALTU_University_BCA_Project_Report.docx")

if __name__ == "__main__":
    create_project_report()