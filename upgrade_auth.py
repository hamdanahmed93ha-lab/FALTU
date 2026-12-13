import hashlib
import sqlite3

DB_NAME = "akatsuki.db"

def hash_pwd(password: str) -> str:
    return hashlib.sha256(password.encode("utf-8")).hexdigest()

def setup_auth_table():
    conn = sqlite3.connect(DB_NAME)
    cur = conn.cursor()

    cur.executescript("""
    DROP TABLE IF EXISTS users;
    CREATE TABLE users (
        user_id TEXT PRIMARY KEY,
        role TEXT NOT NULL,
        password_hash TEXT NOT NULL,
        full_name TEXT NOT NULL
    );
    """)

    # 1. Main Admin
    users_data = [
        ("UNIV_DEAN_01", "Main Admin", hash_pwd("admin@2026"), "University Academic Dean")
    ]

    # 2. Department HODs (Password: hod@123)
    for dept_code, hod_name in cur.execute("SELECT dept_code, hod_name FROM departments").fetchall():
        users_data.append((dept_code, "HOD", hash_pwd("hod@123"), hod_name))

    # 3. Subject Teachers (Password: teacher@123)
    for tid, tname in cur.execute("SELECT teacher_id, teacher_name FROM teachers").fetchall():
        users_data.append((tid, "Teacher", hash_pwd("teacher@123"), tname))

    # 4. All 702 Students (Password: student@123)
    for sid, sname in cur.execute("SELECT student_id, name FROM students").fetchall():
        users_data.append((sid, "Student", hash_pwd("student@123"), sname))

    cur.executemany("INSERT INTO users VALUES (?, ?, ?, ?)", users_data)
    conn.commit()
    conn.close()
    print(f"Created 'users' table with {len(users_data)} SHA-256 authenticated accounts!")
    print("Demo Credentials -> Main Admin: admin@2026 | HOD: hod@123 | Teacher: teacher@123 | Student: student@123")

if __name__ == "__main__":
    setup_auth_table()