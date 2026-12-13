import sqlite3

DB_NAME = "akatsuki.db"

def setup_mentoring_table():
    conn = sqlite3.connect(DB_NAME)
    cur = conn.cursor()

    cur.executescript("""
    CREATE TABLE IF NOT EXISTS mentoring_logs (
        log_id INTEGER PRIMARY KEY AUTOINCREMENT,
        student_id TEXT NOT NULL,
        mentor_id TEXT NOT NULL,
        mentor_name TEXT NOT NULL,
        focus_area TEXT NOT NULL,
        action_plan TEXT NOT NULL,
        target_date TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'Scheduled',
        FOREIGN KEY (student_id) REFERENCES students(student_id)
    );
    """)

    # Seed 5 realistic mentoring records so the feature looks alive immediately
    sample_logs = [
        ("BCA26_1001", "HOD_BCA", "Dr. Rajeshwari Rao", "Attendance & Lab Compliance", "Attend next 15 consecutive lectures and submit pending DBMS lab record.", "2026-12-20", "In Progress"),
        ("BTECH26_1001", "HOD_BTECH", "Dr. Anirudh Deshmukh", "Internal 2 Recovery", "Complete 3 mock problem sets with Dr. Siddharth Gupta before Internal 2.", "2026-12-18", "Scheduled"),
        ("BBA25_2002", "TCH_BBA_01", "Prof. Sneha Joshi", "Assignment Punctuality", "Clear 3 pending Marketing case studies and attend weekly review.", "2026-12-22", "Scheduled"),
    ]
    cur.executemany(
        "INSERT INTO mentoring_logs (student_id, mentor_id, mentor_name, focus_area, action_plan, target_date, status) VALUES (?, ?, ?, ?, ?, ?, ?)",
        sample_logs
    )

    conn.commit()
    conn.close()
    print("Added 'mentoring_logs' table to akatsuki.db!")

if __name__ == "__main__":
    setup_mentoring_table()