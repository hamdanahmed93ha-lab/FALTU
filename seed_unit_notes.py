import os
import sqlite3
from datetime import datetime, timedelta
from notes_operations import init_notes_table

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_NAME = os.path.join(BASE_DIR, "akatsuki.db")

UNIT_BLUEPRINTS = [
    (
        "Unit 1: Core Foundations & Key Concepts",
        (
            "### Unit 1 Overview — {subject_name} ({subject_code})\n"
            "- **Core Definitions & Scope:** Fundamental concepts, terminology, and problem framing for {subject_name}.\n"
            "- **Key Principles:** Essential rules, structures, and step-by-step workflows required for Internal 1.\n"
            "- **Practice Checklist:** Summarize core definitions, solve 5 short-answer questions, and review lecture examples."
        ),
    ),
    (
        "Unit 2: Methods, Architecture & Problem Solving",
        (
            "### Unit 2 Overview — {subject_name} ({subject_code})\n"
            "- **Core Techniques:** Standard methods, algorithms/models, and analytical steps used in {subject_name}.\n"
            "- **Worked Examples:** Walk through textbook and lab problems to spot common mistakes before Internal 2.\n"
            "- **Practice Checklist:** Attempt two full-length numerical/analytical problems without referring to notes."
        ),
    ),
    (
        "Unit 3: Applied Systems, Labs & Case Studies",
        (
            "### Unit 3 Overview — {subject_name} ({subject_code})\n"
            "- **Practical Application:** Connecting {subject_name} theory with hands-on lab tasks and real-world scenarios.\n"
            "- **Design & Trade-offs:** Compare approaches, edge cases, performance trade-offs, and validation steps.\n"
            "- **Practice Checklist:** Complete lab exercises cleanly and document key takeaways for practical/viva prep."
        ),
    ),
    (
        "Unit 4: Advanced Topics & Exam Revision Summary",
        (
            "### Unit 4 Overview — {subject_name} ({subject_code})\n"
            "- **Advanced & Edge Cases:** Higher-level extensions, exceptions, and integration points in {subject_name}.\n"
            "- **High-Yield Revision:** Quick recap of formulas, checklists, and frequently tested exam themes.\n"
            "- **Practice Checklist:** Build a one-page formula/concept sheet and do a timed self-test."
        ),
    ),
]


def seed_notes(notes_per_subject: int = 4):
    init_notes_table()
    clamped_count = max(2, min(5, int(notes_per_subject)))

    conn = sqlite3.connect(DB_NAME)
    conn.row_factory = sqlite3.Row
    teachers = conn.execute(
        "SELECT teacher_id, teacher_name, dept_code, subject_code, subject_name FROM teachers ORDER BY dept_code, teacher_id"
    ).fetchall()

    inserted = 0
    base_time = datetime.now()

    for idx, t in enumerate(teachers):
        t_id = t["teacher_id"]
        t_name = t["teacher_name"]
        d_code = t["dept_code"]
        s_code = t["subject_code"]
        s_name = t["subject_name"]

        for u_idx in range(clamped_count):
            unit_label, body_tmpl = UNIT_BLUEPRINTS[u_idx]
            title = f"{s_code} — {unit_label}"

            exists = conn.execute(
                "SELECT 1 FROM subject_notes WHERE teacher_id=? AND subject_code=? AND title=?",
                (t_id, s_code, title),
            ).fetchone()
            if exists:
                continue

            stamp = (base_time - timedelta(days=(clamped_count - u_idx), hours=idx % 12)).strftime("%Y-%m-%d %H:%M")
            content = body_tmpl.format(subject_name=s_name, subject_code=s_code)

            conn.execute(
                """
                INSERT INTO subject_notes (
                    teacher_id, teacher_name, dept_code, subject_code, subject_name,
                    title, content, file_name, file_path, target_scope, selected_student_ids, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, NULL, NULL, 'ALL', '', ?)
                """,
                (t_id, t_name, d_code, s_code, s_name, title, content, stamp),
            )
            inserted += 1

    conn.commit()
    conn.close()
    print(f"Seeded {inserted} unit notes across {len(teachers)} teacher/subject entries ({clamped_count} units each).")


if __name__ == "__main__":
    seed_notes(notes_per_subject=4)