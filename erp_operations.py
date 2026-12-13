import hashlib
import os
import sqlite3
import pandas as pd

DB_NAME = os.path.join(os.path.dirname(os.path.abspath(__file__)), "akatsuki.db")

def get_conn():
    return sqlite3.connect(DB_NAME, check_same_thread=False)

def enroll_new_student(name: str, dept_code: str, year_of_study: str, semester: int, prev_cgpa: float, study_hours: float, lms_logins: int):
    conn = get_conn()
    cur = conn.cursor()

    yr_map = {"1st Year": (1, "26"), "2nd Year": (2, "25"), "3rd Year": (3, "24")}
    yr_num, batch_prefix = yr_map[year_of_study]

    # Generate next sequential Roll Number for that department & batch
    prefix_pattern = f"{dept_code}{batch_prefix}_%"
    existing = cur.execute("SELECT student_id FROM students WHERE student_id LIKE ?", (prefix_pattern,)).fetchall()
    max_num = yr_num * 1000
    for (sid,) in existing:
        try:
            num = int(sid.split("_")[1])
            if num > max_num:
                max_num = num
        except ValueError:
            pass
    new_sid = f"{dept_code}{batch_prefix}_{max_num + 1}"

    # 1. Insert into students
    cur.execute(
        "INSERT INTO students (student_id, name, dept_code, year_of_study, semester, prev_cgpa, lms_logins_weekly, study_hours_daily) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (new_sid, name.strip(), dept_code, year_of_study, int(semester), float(prev_cgpa), int(lms_logins), float(study_hours))
    )

    # 2. Create default subject_records for all teachers in that department
    teachers = cur.execute("SELECT teacher_id, subject_code, subject_name FROM teachers WHERE dept_code=?", (dept_code,)).fetchall()
    for t_id, sub_code, sub_name in teachers:
        cur.execute(
            """INSERT INTO subject_records
               (student_id, teacher_id, subject_code, subject_name, attendance_pct, internal_1, internal_2, lab_score, assignment_score, late_submissions)
               VALUES (?, ?, ?, ?, 85.0, 18.0, 18.0, 20.0, 8.0, 0)""",
            (new_sid, t_id, sub_code, sub_name)
        )

    # 3. Create SHA-256 login credentials (default password: student@123)
    pwd_hash = hashlib.sha256("student@123".encode("utf-8")).hexdigest()
    cur.execute(
        "INSERT OR REPLACE INTO users (user_id, role, password_hash, full_name) VALUES (?, 'Student', ?, ?)",
        (new_sid, pwd_hash, name.strip())
    )

    conn.commit()
    conn.close()
    return new_sid

def bulk_update_subject_csv(df_upload: pd.DataFrame, teacher_id: str):
    required = ["student_id", "attendance_pct", "internal_1", "internal_2", "lab_score", "assignment_score", "late_submissions"]
    missing = [c for c in required if c not in df_upload.columns]
    if missing:
        return False, f"Missing required columns: {missing}", 0

    conn = get_conn()
    cur = conn.cursor()
    updated = 0
    for _, row in df_upload.iterrows():
        cur.execute(
            """UPDATE subject_records
               SET attendance_pct=?, internal_1=?, internal_2=?, lab_score=?, assignment_score=?, late_submissions=?
               WHERE TRIM(student_id)=? AND TRIM(teacher_id)=?""",
            (
                float(row["attendance_pct"]),
                float(row["internal_1"]),
                float(row["internal_2"]),
                float(row["lab_score"]),
                float(row["assignment_score"]),
                int(row["late_submissions"]),
                str(row["student_id"]).strip(),
                teacher_id.strip()
            )
        )
        updated += cur.rowcount

    conn.commit()
    conn.close()
    return True, "Batch update successful", updated

def update_entity_name(entity_type: str, entity_id: str, new_name: str):
    clean_name = new_name.strip()
    if not clean_name:
        return False, "Name cannot be empty."

    conn = get_conn()
    cur = conn.cursor()

    if entity_type == "Student":
        cur.execute("UPDATE students SET name=? WHERE TRIM(student_id)=?", (clean_name, entity_id.strip()))
        cur.execute("UPDATE users SET full_name=? WHERE TRIM(user_id)=? AND role='Student'", (clean_name, entity_id.strip()))
    elif entity_type == "Teacher":
        cur.execute("UPDATE teachers SET teacher_name=? WHERE TRIM(teacher_id)=?", (clean_name, entity_id.strip()))
        cur.execute("UPDATE users SET full_name=? WHERE TRIM(user_id)=? AND role='Teacher'", (clean_name, entity_id.strip()))
    elif entity_type == "HOD":
        cur.execute("UPDATE departments SET hod_name=? WHERE TRIM(dept_code)=?", (clean_name, entity_id.strip()))
        cur.execute("UPDATE users SET full_name=? WHERE TRIM(user_id)=? AND role='HOD'", (clean_name, entity_id.strip()))
    else:
        conn.close()
        return False, "Invalid entity type."

    conn.commit()
    conn.close()
    return True, f"Updated {entity_type} (`{entity_id}`) name to **{clean_name}** across akatsuki.db!"