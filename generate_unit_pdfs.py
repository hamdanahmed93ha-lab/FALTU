import os
import sqlite3
from fpdf import FPDF
from notes_operations import NOTES_UPLOAD_DIR, init_notes_table

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_NAME = os.path.join(BASE_DIR, "akatsuki.db")


def _clean_pdf_text(text: str) -> str:
    replacements = {
        "—": "-",
        "–": "-",
        "•": "-",
        "’": "'",
        "‘": "'",
        "“": '"',
        "”": '"',
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return text.encode("latin-1", errors="replace").decode("latin-1")


def generate_pdfs_for_notes():
    init_notes_table()
    os.makedirs(NOTES_UPLOAD_DIR, exist_ok=True)

    conn = sqlite3.connect(DB_NAME)
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT * FROM subject_notes ORDER BY note_id ASC").fetchall()

    updated = 0
    for r in rows:
        nid = int(r["note_id"])
        pdf_filename = f"{r['subject_code']}_Note_{nid}.pdf"
        pdf_path = os.path.join(NOTES_UPLOAD_DIR, pdf_filename)

        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_page()

        pdf.set_font("Helvetica", "B", 15)
        pdf.multi_cell(0, 8, _clean_pdf_text(f"F-A-L-T-U Subject Guide: {r['title']}"))

        pdf.set_font("Helvetica", "", 10)
        pdf.ln(2)
        meta = (
            f"Department: {r['dept_code']} | Subject: {r['subject_name']} ({r['subject_code']}) | "
            f"Faculty: {r['teacher_name']} | Date: {r['created_at']}"
        )
        pdf.multi_cell(0, 6, _clean_pdf_text(meta))
        pdf.ln(4)

        pdf.set_font("Helvetica", "", 11)
        body = _clean_pdf_text(r["content"] or "")
        for line in body.splitlines():
            clean_line = line.replace("**", "").replace("### ", "").strip()
            if clean_line:
                pdf.multi_cell(0, 6, clean_line)
                pdf.ln(1)

        pdf.output(pdf_path)

        conn.execute(
            "UPDATE subject_notes SET file_name=?, file_path=? WHERE note_id=?",
            (pdf_filename, pdf_path, nid),
        )
        updated += 1

    conn.commit()
    conn.close()
    print(f"Generated and linked {updated} PDF subject guides in {NOTES_UPLOAD_DIR}.")


if __name__ == "__main__":
    generate_pdfs_for_notes()