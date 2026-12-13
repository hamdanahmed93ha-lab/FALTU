import os
import shutil

OLD_DB = "edupulse_university.db"
NEW_DB = "akatsuki.db"

# 1. Rename the physical SQLite database file (preserving all your live edits, mentoring logs & enrollments)
if os.path.exists(OLD_DB):
    if os.path.exists(NEW_DB):
        os.remove(NEW_DB)
    shutil.move(OLD_DB, NEW_DB)
    print(f"Renamed '{OLD_DB}' -> '{NEW_DB}'")
elif os.path.exists(NEW_DB):
    print(f"'{NEW_DB}' already exists.")
else:
    print(f"Warning: '{OLD_DB}' not found in current directory.")

# 2. Update every Python file in the project to reference akatsuki.db
py_files = [
    "app.py",
    "erp_operations.py",
    "setup_university_db.py",
    "upgrade_auth.py",
    "upgrade_mentoring.py",
    "generate_report.py"
]

for fname in py_files:
    if os.path.exists(fname):
        with open(fname, "r", encoding="utf-8") as f:
            content = f.read()
        if OLD_DB in content:
            content = content.replace(OLD_DB, NEW_DB)
            with open(fname, "w", encoding="utf-8") as f:
                f.write(content)
            print(f"Updated database reference in {fname} -> {NEW_DB}")