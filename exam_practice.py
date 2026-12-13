import hashlib
import random
import re
import pandas as pd


def _extract_bullets_from_notes(notes_df: pd.DataFrame, subject_code: str) -> list[tuple[str, str, str]]:
    items = []
    if notes_df.empty:
        return items
    sub_notes = notes_df[notes_df["subject_code"] == subject_code]
    for _, row in sub_notes.iterrows():
        title = str(row["title"] or "").strip()
        teacher = str(row["teacher_name"] or "Faculty").strip()
        for raw_line in str(row["content"] or "").splitlines():
            clean = re.sub(r"[#*`>-]", "", raw_line).strip()
            if len(clean) >= 24 and not clean.lower().startswith("unit "):
                items.append((title, teacher, clean))
    return items


def build_offline_practice_quiz(
    student_id: str,
    s_subjects: pd.DataFrame,
    notes_df: pd.DataFrame,
    selected_subject_code: str,
    num_questions: int = 5,
    attempt_seed: int = 1,
) -> list[dict]:
    sub_row = s_subjects[s_subjects["subject_code"] == selected_subject_code].iloc[0]
    sub_name = str(sub_row["subject_name"])
    teacher_name = str(sub_row["teacher_name"])
    att_pct = float(sub_row["attendance_pct"])
    int_total = float(sub_row["internal_1"]) + float(sub_row["internal_2"])

    seed_val = int(
        hashlib.md5(f"{student_id}|{selected_subject_code}|{attempt_seed}".encode("utf-8")).hexdigest()[:8],
        16,
    )
    rng = random.Random(seed_val)

    note_bullets = _extract_bullets_from_notes(notes_df, selected_subject_code)
    questions = []

    if note_bullets:
        sampled = note_bullets[:]
        rng.shuffle(sampled)
        for unit_title, faculty, point in sampled[: min(3, num_questions)]:
            topic_head = point.split(":")[0].strip() if ":" in point else unit_title
            detail_tail = point.split(":", 1)[1].strip() if ":" in point else point
            correct = detail_tail[:115]
            distractors = [
                f"Skip {sub_name} unit prerequisites and rely only on final-day cramming.",
                f"Ignore {unit_title} concepts because they are excluded from internal evaluations.",
                f"Submit lab and assignment records after the semester deadline without faculty review.",
            ]
            options = [correct] + distractors
            rng.shuffle(options)
            questions.append(
                {
                    "question": f"[{unit_title}] According to {faculty}'s shared notes for {sub_name}, what is the key focus of '{topic_head}'?",
                    "options": options,
                    "answer": correct,
                    "explanation": f"From {unit_title} ({faculty}): {point}",
                }
            )

    bank = [
        {
            "question": f"In {sub_name} ({selected_subject_code}), what is the minimum university attendance required to avoid exam shortage?",
            "options": ["75.0%", "60.0%", "50.0%", "85.0%"],
            "answer": "75.0%",
            "explanation": f"F-A-L-T-U requires at least 75.0% attendance (your current attendance in {sub_name} is {att_pct:.1f}%).",
        },
        {
            "question": f"Your combined Internal 1 + Internal 2 score in {sub_name} is {int_total:.1f}/50. Which action gives the strongest recovery boost?",
            "options": [
                "Solve past Internal 1 & 2 papers, clear late assignments, and revise unit checklists.",
                "Stop attending lab sessions to focus solely on attendance in other courses.",
                "Wait until semester results are published before reviewing weak units.",
                "Reduce daily self-study hours below 1 hour per day.",
            ],
            "answer": "Solve past Internal 1 & 2 papers, clear late assignments, and revise unit checklists.",
            "explanation": "Continuous internal marks, lab scores, and zero late submissions directly drive your predicted CGPA.",
        },
        {
            "question": f"Before appearing for the {sub_name} practical/viva evaluation, which preparation step is most effective?",
            "options": [
                "Review Unit 3 applied lab workflows, verify outputs, and summarize design trade-offs.",
                "Memorize only the subject code without testing lab exercises.",
                "Leave pending lab records incomplete until after the viva.",
                "Skip faculty mentoring feedback on weak lab modules.",
            ],
            "answer": "Review Unit 3 applied lab workflows, verify outputs, and summarize design trade-offs.",
            "explanation": "Unit 3 emphasizes connecting theory with hands-on lab execution and design trade-offs.",
        },
        {
            "question": f"How should you structure a 50/10 study sprint for {sub_name} unit revision?",
            "options": [
                "50 minutes of active problem-solving/recall followed by a 10-minute break.",
                "10 minutes of reading followed by a 50-minute social media break.",
                "50 minutes of passive highlighting without practice questions.",
                "Study only once a month for 5 hours straight.",
            ],
            "answer": "50 minutes of active problem-solving/recall followed by a 10-minute break.",
            "explanation": "Active recall and timed problem-solving sprints reinforce retention across units.",
        },
    ]

    rng.shuffle(bank)
    for item in bank:
        if len(questions) >= num_questions:
            break
        opts = item["options"][:]
        rng.shuffle(opts)
        questions.append(
            {
                "question": item["question"],
                "options": opts,
                "answer": item["answer"],
                "explanation": item["explanation"],
            }
        )

    return questions[:num_questions]