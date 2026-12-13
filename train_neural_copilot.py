import os
import random
import sqlite3
import torch
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_NAME = os.path.join(BASE_DIR, "akatsuki.db")
SAVE_DIR = os.path.join(BASE_DIR, "trained_akatsuki_copilot")
BASE_MODEL = "google/flan-t5-small"

# Domain-specific project ideas mapped by subject so the neural model learns concrete titles & stacks
SUBJECT_IDEAS = {
    "Python & Artificial Intelligence": [
        "1. Automated Student Risk & CGPA Early-Warning Dashboard (Python, XGBoost, Streamlit)",
        "2. Smart Classroom Attendance Tracker using Face Embeddings (OpenCV, SQLite)",
        "3. Resume & Skill-Gap Analyzer using TF-IDF & Cosine Similarity (Scikit-Learn, Flask)",
        "4. Fake News & Phishing URL Classifier with Explainable Feature Weights (SHAP, Pandas)",
        "5. Voice-Enabled Campus FAQ & Timetable Assistant (SpeechRecognition, SQLite)",
        "6. Exam Question Difficulty Predictor from Past Papers (NLP, Logistic Regression)",
        "7. Personalized Study-Hour Optimizer & Pomodoro Telemetry App (Python, Plotly)",
        "8. Library Book Demand Forecaster using Historical Borrowing Logs (Time-Series, Pandas)",
        "9. Hostel Energy & Wi-Fi Anomaly Monitor (Isolation Forest, Streamlit)",
        "10. Automated Lab Assignment Plagiarism & Code Similarity Checker (AST, Python)"
    ],
    "Data Structures & Algorithms": [
        "1. Interactive Graph Pathfinding & Dijkstra/A* Visualizer (Python, NetworkX, Streamlit)",
        "2. Campus Shuttle Route & Shortest-Path Optimizer (Graphs, Priority Queues)",
        "3. Memory-Efficient Autocomplete & Spell-Checker Engine (Trie, Edit Distance)",
        "4. Multi-Level Task Scheduler & CPU Queue Simulator (Min-Heap, Priority Queues)",
        "5. File Compression & Decompression Utility using Huffman Coding (Binary Trees)",
        "6. Social Network Mutual-Friend & Community Recommender (BFS/DFS, Adjacency Lists)",
        "7. Undo/Redo Rich-Text & Code Snippet Editor (Doubly Linked Lists, Stacks)",
        "8. Dynamic Programming Knapsack & Budget Allocator (Memoization, Tabulation)",
        "9. Expression Parser & Scientific Equation Evaluator (Shunting-Yard, Stacks)",
        "10. Fast In-Memory Key-Value Cache with LRU Eviction (Hash Map + Doubly Linked List)"
    ],
    "Database Management Systems": [
        "1. Normalized University ERP & Transcript Generator (SQLite/PostgreSQL, 3NF Schema)",
        "2. Visual SQL Query Execution Plan & Index Performance Profiler (EXPLAIN QUERY PLAN, Python)",
        "3. Hospital Bed, Pharmacy & Doctor Shift Inventory System (Triggers, Stored Views)",
        "4. E-Commerce Order & ACID Transaction Simulator with Rollback Logs (SQL, Python)",
        "5. Automated Schema Normalization Checker (1NF to BCNF Dependency Analyzer)",
        "6. Alumni Placement & Internship Tracking Portal (Relational Joins, Aggregations)",
        "7. Library Fine Calculation & Reservation Locking Engine (Concurrency, Transactions)",
        "8. Expense Splitter & Ledger Audit System with Integrity Constraints (SQL Check Rules)",
        "9. Multi-Branch Retail Stock & Reorder Alert Warehouse (Indexing, Partitioning)",
        "10. CSV-to-Relational-Database Auto-Migrator & ER Visualizer (Pandas, Graphviz)"
    ],
    "Marketing Management": [
        "1. D2C Brand RFM Customer Segmentation & Churn Predictor (Excel, Python)",
        "2. Social Media Campaign ROI & Funnel Conversion Tracker (PowerBI, Analytics)",
        "3. College Fest Sponsorship Tier & Pricing Elasticity Model (Conjoint Analysis)",
        "4. Competitor Positioning & Perceptual Map Generator for EdTech Brands",
        "5. Referral Program Virality & Customer Acquisition Cost (CAC) Calculator",
        "6. Consumer Sentiment Analyzer on Product Reviews (NLP, Word Clouds)",
        "7. A/B Landing-Page Conversion & Bounce-Rate Diagnostic Dashboard",
        "8. Omnichannel Retail Attribution & Loyalty Reward Simulator",
        "9. Gen-Z Campus Buying Behavior Survey & Persona Clustering Study",
        "10. Launch Go-To-Market Playbook for a Local Sustainable Startup"
    ],
    "Financial Accounting": [
        "1. Automated Trial Balance & Balance Sheet Reconciliation Tool (Python, Excel)",
        "2. Startup Runway, Burn-Rate & Break-Even Sensitivity Dashboard",
        "3. Corporate Financial Ratio & Altman Z-Score Distress Screener",
        "4. Working Capital & Cash-Conversion-Cycle Optimizer for SMEs",
        "5. Automated Depreciation Schedule Generator (SLM vs WDV Comparison)",
        "6. Departmental Budget Variance & Cost-Center Audit Tracker",
        "7. Invoice Aging & Accounts Receivable Collection Forecaster",
        "8. DuPont ROE Decomposition & Peer Profitability Benchmarking Tool",
        "9. Personal & Student Stipend Tax/Savings Planner",
        "10. Inventory Valuation Simulator (FIFO, LIFO & Weighted Average)"
    ],
    "Linear Algebra": [
        "1. Image Compression & Denoising Engine using SVD (NumPy, Matplotlib)",
        "2. PageRank Link-Authority Simulator using Power Iteration & Eigenvectors",
        "3. Principal Component Analysis (PCA) Visualizer on Student Grades",
        "4. 2D/3D Geometric Transformation & Matrix Playground (Streamlit, Plotly)",
        "5. Markov Chain Weather & Attendance Transition Predictor",
        "6. Least-Squares Linear Regression Solver from Scratch (QR Decomposition)",
        "7. Cryptography Hill-Cipher Encoder/Decoder using Modular Matrix Inverses",
        "8. Spectral Graph Clustering on Campus Collaboration Networks",
        "9. Cryptography & Orthogonal Projection Error Minimizer",
        "10. Linear System & Gaussian Elimination Step-by-Step Tutor"
    ]
}

DEFAULT_IDEAS = [
    "1. Subject-Specific Interactive Study & Quiz Revision Dashboard (Python, Streamlit)",
    "2. Automated Attendance & Internal Marks Progress Forecaster (Pandas, Scikit-Learn)",
    "3. Peer Study-Group Matcher & Syllabus Milestone Tracker (SQLite, Python)",
    "4. Past-Paper Question Bank & Topic Frequency Analyzer (NLP, Python)",
    "5. Department Case-Study & Research Repository Portal (Web/SQLite)",
    "6. Personal Time-Blocking & Assignment Deadline Alert System",
    "7. Cohort Performance Benchmarking & Percentile Visualizer (Plotly)",
    "8. Automated Flashcard & Spaced-Repetition Exam Trainer",
    "9. Faculty-Student Mentoring Log & Action-Plan Tracker",
    "10. Capstone Portfolio & Verified Achievement Showcase Generator"
]


def _get_ideas_for_subject(subject_name: str, count: int = 10) -> str:
    ideas = SUBJECT_IDEAS.get(subject_name, DEFAULT_IDEAS)
    return "\n".join(ideas[:count])


def build_training_pairs_from_db():
    conn = sqlite3.connect(DB_NAME)
    students = pd.read_sql("SELECT * FROM students", conn)
    records = pd.read_sql("SELECT * FROM subject_records", conn)
    conn.close()

    pairs = []
    sample_students = students.sample(min(220, len(students)), random_state=42)

    for _, s in sample_students.iterrows():
        subs = records[records["student_id"] == s["student_id"]].copy()
        subs["total"] = subs["internal_1"] + subs["internal_2"] + subs["lab_score"] + subs["assignment_score"]
        best = subs.sort_values("total", ascending=False).iloc[0]
        weak = subs.sort_values("total", ascending=True).iloc[0]
        avg_att = round(float(subs["attendance_pct"].mean()), 1)
        late_sum = int(subs["late_submissions"].sum())

        context = (
            f"Student: {s['name']} ({s['dept_code']}, {s['year_of_study']}). "
            f"Prev CGPA: {s['prev_cgpa']}. Avg Attendance: {avg_att}%. "
            f"Study Hours: {s['study_hours_daily']}/day. Late Submissions: {late_sum}. "
            f"Strongest Subject: {best['subject_name']} ({best['total']:.1f}/85, Int1={best['internal_1']}, Int2={best['internal_2']}, Lab={best['lab_score']}). "
            f"Weakest Subject: {weak['subject_name']} ({weak['total']:.1f}/85, Int1={weak['internal_1']}, Int2={weak['internal_2']}, Lab={weak['lab_score']}, Att={weak['attendance_pct']}%)."
        )

        top10_ideas = _get_ideas_for_subject(best["subject_name"], 10)
        top5_ideas = _get_ideas_for_subject(best["subject_name"], 5)

        qa_templates = [
            # Multi-item project list queries
            (
                f"any good 10 project suggestion. Context: {context}",
                f"Based on your strongest subject {best['subject_name']} ({best['total']:.1f}/85) in {s['dept_code']}, here are 10 tailored project ideas:\n{top10_ideas}"
            ),
            (
                f"Suggest 10 project ideas for my portfolio. Context: {context}",
                f"Top 10 {s['dept_code']} project ideas anchored on {best['subject_name']}:\n{top10_ideas}"
            ),
            (
                f"Give me 5 project recommendations using my best subject. Context: {context}",
                f"Here are 5 practical projects leveraging your strength in {best['subject_name']} ({best['total']:.1f}/85):\n{top5_ideas}"
            ),
            # Weakness & gap diagnosis
            (
                f"Where am I lacking and where do I have to improve? Context: {context}",
                f"1. Priority Weak Subject: {weak['subject_name']} ({weak['total']:.1f}/85 vs {best['total']:.1f}/85 in {best['subject_name']}).\n"
                f"2. Component Breakdown: Int1 is {weak['internal_1']}/25, Int2 is {weak['internal_2']}/25, Lab is {weak['lab_score']}/25, Attendance is {weak['attendance_pct']}%.\n"
                f"3. Immediate Fix: Clear your {late_sum} late submissions and dedicate 1.5 daily revision hours to {weak['subject_name']}."
            ),
            (
                f"What is my weakest subject and why? Context: {context}",
                f"Your lowest-scoring subject is {weak['subject_name']} at {weak['total']:.1f}/85 (Int1: {weak['internal_1']}/25, Int2: {weak['internal_2']}/25, Lab: {weak['lab_score']}/25, Attendance: {weak['attendance_pct']}%). Prioritize {weak['subject_name']} before your next internal exam."
            ),
            # Subject comparison
            (
                f"Compare my best and worst subjects. Context: {context}",
                f"Strongest: {best['subject_name']} ({best['total']:.1f}/85) | Weakest: {weak['subject_name']} ({weak['total']:.1f}/85). Closing the {best['total'] - weak['total']:.1f}-mark gap in {weak['subject_name']} is your fastest way to lift your semester CGPA."
            ),
            # CGPA & study schedule
            (
                f"Give me a 5-step plan to raise my CGPA. Context: {context}",
                f"1. Lift {weak['subject_name']} from {weak['total']:.1f}/85 toward 65+/85 by practicing past internal papers.\n"
                f"2. Eliminate all {late_sum} late submissions to stop internal penalty drag.\n"
                f"3. Maintain attendance above 80% (currently {avg_att}%).\n"
                f"4. Keep daily self-study consistent at {max(3.5, float(s['study_hours_daily'])):.1f} hrs/day.\n"
                f"5. Leverage {best['subject_name']} ({best['total']:.1f}/85) for distinction-level lab and project marks."
            ),
            # Attendance check
            (
                f"Am I safe in attendance or at risk of shortage? Context: {context}",
                f"Your overall attendance is {avg_att}%, with {weak['subject_name']} at {weak['attendance_pct']}%. {'You are safely above the 75% university minimum.' if avg_att >= 75 else 'You are below the 75% threshold and must attend every upcoming class without absence.'}"
            ),
        ]
        pairs.extend(qa_templates)

    random.shuffle(pairs)
    return pairs


class CopilotDataset(Dataset):
    def __init__(self, pairs, tokenizer, max_src_len=280, max_tgt_len=260):
        self.pairs = pairs
        self.tokenizer = tokenizer
        self.max_src_len = max_src_len
        self.max_tgt_len = max_tgt_len

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        src, tgt = self.pairs[idx]
        model_inputs = self.tokenizer(
            src, max_length=self.max_src_len, padding="max_length", truncation=True, return_tensors="pt"
        )
        labels = self.tokenizer(
            tgt, max_length=self.max_tgt_len, padding="max_length", truncation=True, return_tensors="pt"
        ).input_ids
        labels[labels == self.tokenizer.pad_token_id] = -100
        return {
            "input_ids": model_inputs.input_ids.squeeze(0),
            "attention_mask": model_inputs.attention_mask.squeeze(0),
            "labels": labels.squeeze(0),
        }


def train():
    print("Building expanded multi-item training dataset from akatsuki.db...")
    pairs = build_training_pairs_from_db()
    print(f"Generated {len(pairs)} grounded student-advisor training examples.")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(BASE_MODEL)

    dataset = CopilotDataset(pairs, tokenizer)
    loader = DataLoader(dataset, batch_size=8, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

    model.train()
    epochs = 3
    for epoch in range(epochs):
        total_loss = 0.0
        for batch in loader:
            optimizer.zero_grad()
            out = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=batch["labels"].to(device),
            )
            loss = out.loss
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch + 1}/{epochs} — Avg Training Loss: {total_loss / len(loader):.4f}")

    os.makedirs(SAVE_DIR, exist_ok=True)
    model.save_pretrained(SAVE_DIR)
    tokenizer.save_pretrained(SAVE_DIR)
    print(f"Fine-tuned multi-item neural copilot saved to -> {SAVE_DIR}")


if __name__ == "__main__":
    train()