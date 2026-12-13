import os
import re
import sqlite3
from datetime import datetime
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_NAME = os.path.join(BASE_DIR, "akatsuki.db")
NOTES_UPLOAD_DIR = os.path.join(BASE_DIR, "notes_uploads")


def _get_conn():
    return sqlite3.connect(DB_NAME, check_same_thread=False)


def init_notes_table():
    os.makedirs(NOTES_UPLOAD_DIR, exist_ok=True)
    conn = _get_conn()
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS subject_notes (
            note_id INTEGER PRIMARY KEY AUTOINCREMENT,
            teacher_id TEXT NOT NULL,
            teacher_name TEXT NOT NULL,
            dept_code TEXT NOT NULL,
            subject_code TEXT NOT NULL,
            subject_name TEXT NOT NULL,
            title TEXT NOT NULL,
            content TEXT NOT NULL,
            file_name TEXT,
            file_path TEXT,
            target_scope TEXT NOT NULL DEFAULT 'ALL',
            selected_student_ids TEXT DEFAULT '',
            created_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()


def _sanitize_filename(name: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9._-]", "_", os.path.basename(name or "attachment"))
    return clean or "attachment"


def create_subject_note(
    teacher_id: str,
    teacher_name: str,
    dept_code: str,
    subject_code: str,
    subject_name: str,
    title: str,
    content: str,
    uploaded_file=None,
    target_scope: str = "ALL",
    selected_student_ids: list[str] | None = None,
) -> tuple[bool, str]:
    init_notes_table()
    clean_title = (title or "").strip()
    clean_content = (content or "").strip()
    if not clean_title:
        return False, "Please enter a note title."
    if not clean_content and uploaded_file is None:
        return False, "Please enter note text or attach a file."

    scope = "SELECTED" if target_scope == "SELECTED" else "ALL"
    ids_list = [s.strip() for s in (selected_student_ids or []) if s and s.strip()]
    if scope == "SELECTED" and not ids_list:
        return False, "Select at least one student when targeting selected students."

    saved_file_name = None
    saved_file_path = None
    if uploaded_file is not None:
        os.makedirs(NOTES_UPLOAD_DIR, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_name = _sanitize_filename(uploaded_file.name)
        disk_name = f"{teacher_id}_{stamp}_{safe_name}"
        full_path = os.path.join(NOTES_UPLOAD_DIR, disk_name)
        with open(full_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        saved_file_name = uploaded_file.name
        saved_file_path = full_path

    conn = _get_conn()
    conn.execute(
        """
        INSERT INTO subject_notes (
            teacher_id, teacher_name, dept_code, subject_code, subject_name,
            title, content, file_name, file_path, target_scope, selected_student_ids, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            teacher_id,
            teacher_name,
            dept_code,
            subject_code,
            subject_name,
            clean_title,
            clean_content,
            saved_file_name,
            saved_file_path,
            scope,
            ",".join(ids_list),
            datetime.now().strftime("%Y-%m-%d %H:%M"),
        ),
    )
    conn.commit()
    conn.close()
    return True, f"Shared note '{clean_title}' ({scope})."


def update_subject_note(
    note_id: int,
    teacher_id: str,
    title: str,
    content: str,
    target_scope: str = "ALL",
    selected_student_ids: list[str] | None = None,
    uploaded_file=None,
) -> tuple[bool, str]:
    init_notes_table()
    clean_title = (title or "").strip()
    clean_content = (content or "").strip()
    if not clean_title:
        return False, "Note title cannot be empty."

    scope = "SELECTED" if target_scope == "SELECTED" else "ALL"
    ids_list = [s.strip() for s in (selected_student_ids or []) if s and s.strip()]
    if scope == "SELECTED" and not ids_list:
        return False, "Select at least one student for 'SELECTED' scope."

    conn = _get_conn()
    existing = conn.execute(
        "SELECT file_name, file_path FROM subject_notes WHERE note_id=? AND teacher_id=?",
        (int(note_id), teacher_id),
    ).fetchone()
    if not existing:
        conn.close()
        return False, "Note not found for this teacher."

    file_name, file_path = existing[0], existing[1]
    if uploaded_file is not None:
        if file_path and os.path.exists(file_path):
            try:
                os.remove(file_path)
            except OSError:
                pass
        os.makedirs(NOTES_UPLOAD_DIR, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_name = _sanitize_filename(uploaded_file.name)
        disk_name = f"{teacher_id}_{stamp}_{safe_name}"
        full_path = os.path.join(NOTES_UPLOAD_DIR, disk_name)
        with open(full_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        file_name = uploaded_file.name
        file_path = full_path

    conn.execute(
        """
        UPDATE subject_notes
        SET title=?, content=?, file_name=?, file_path=?, target_scope=?, selected_student_ids=?
        WHERE note_id=? AND teacher_id=?
        """,
        (
            clean_title,
            clean_content,
            file_name,
            file_path,
            scope,
            ",".join(ids_list),
            int(note_id),
            teacher_id,
        ),
    )
    conn.commit()
    conn.close()
    return True, f"Updated note '{clean_title}'."


def delete_subject_note(note_id: int, teacher_id: str) -> tuple[bool, str]:
    init_notes_table()
    conn = _get_conn()
    row = conn.execute(
        "SELECT file_path, title FROM subject_notes WHERE note_id=? AND teacher_id=?",
        (int(note_id), teacher_id),
    ).fetchone()
    if not row:
        conn.close()
        return False, "Note not found."

    file_path, title = row[0], row[1]
    conn.execute("DELETE FROM subject_notes WHERE note_id=? AND teacher_id=?", (int(note_id), teacher_id))
    conn.commit()
    conn.close()

    if file_path and os.path.exists(file_path):
        try:
            os.remove(file_path)
        except OSError:
            pass

    return True, f"Deleted note '{title}'."


def get_teacher_notes(teacher_id: str) -> pd.DataFrame:
    init_notes_table()
    conn = _get_conn()
    df = pd.read_sql(
        "SELECT * FROM subject_notes WHERE teacher_id=? ORDER BY note_id DESC",
        conn,
        params=(teacher_id,),
    )
    conn.close()
    return df


def get_student_notes(student_id: str, subject_codes: list[str] | None = None) -> pd.DataFrame:
    init_notes_table()
    conn = _get_conn()
    df = pd.read_sql("SELECT * FROM subject_notes ORDER BY note_id DESC", conn)
    conn.close()
    if df.empty:
        return df

    allowed_subs = set(subject_codes or [])
    visible_rows = []
    for _, r in df.iterrows():
        in_subject = (not allowed_subs) or (r["subject_code"] in allowed_subs)
        if not in_subject:
            continue
        scope = (r["target_scope"] or "ALL").upper()
        if scope == "ALL":
            visible_rows.append(r)
        else:
            selected_set = {x.strip() for x in str(r["selected_student_ids"] or "").split(",") if x.strip()}
            if student_id in selected_set:
                visible_rows.append(r)

    return pd.DataFrame(visible_rows) if visible_rows else pd.DataFrame(columns=df.columns)