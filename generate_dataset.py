import numpy as np
import pandas as pd

PRIORITY_CELEBS = [
    "Gautam Gulati",
    "Bhuvan Bam",
    "Ashish Chanchlani",
    "CarryMinati (Ajey Nagar)",
    "MrBeast (Jimmy Donaldson)",
    "Cristiano Ronaldo",
    "Virat Kohli",
    "MS Dhoni",
    "Rohit Sharma",
    "Lionel Messi",
    "Samay Raina",
    "Tanmay Bhat",
    "Zakir Khan",
    "Abhishek Upmanyu",
    "Prajakta Koli",
    "Ranveer Allahbadia",
    "Raj Shamani",
    "Techno Gamerz (Ujjwal)",
    "Triggered Insaan (Nischay)",
    "Mythpat (Mithilesh)",
    "Sourav Joshi",
    "Flying Beast (Gaurav)",
    "Elvish Yadav",
    "Munawar Faruqui",
    "Shah Rukh Khan",
    "Salman Khan",
    "Akshay Kumar",
    "Hrithik Roshan",
    "Ranbir Kapoor",
    "Allu Arjun",
    "Prabhas",
    "Yash",
    "Vijay Thalapathy",
    "Mahesh Babu",
    "Alia Bhatt",
    "Deepika Padukone",
    "Rashmika Mandanna",
    "Kiara Advani",
    "Shraddha Kapoor",
    "Hardik Pandya",
    "Jasprit Bumrah",
    "KL Rahul",
    "Shubman Gill",
    "Rishabh Pant",
    "Suryakumar Yadav",
    "Ravindra Jadeja",
    "Sanju Samson",
    "Smriti Mandhana",
    "Neeraj Chopra",
    "PV Sindhu",
    "Sunil Chhetri",
    "Neymar Jr",
    "Kylian Mbappe",
    "LeBron James",
    "Stephen Curry",
    "Lewis Hamilton",
    "Max Verstappen",
    "Novak Djokovic",
    "Roger Federer",
    "Rafael Nadal",
    "Taylor Swift",
    "Selena Gomez",
    "Justin Bieber",
    "The Weeknd",
    "Drake",
    "Eminem",
    "Arijit Singh",
    "Shreya Ghoshal",
    "Diljit Dosanjh",
    "Badshah",
    "AP Dhillon",
    "Karan Aujla",
    "Armaan Malik",
    "Neha Kakkar",
    "Sunidhi Chauhan",
    "Sonu Nigam",
    "AR Rahman",
    "Anirudh Ravichander",
    "Tom Holland",
    "Robert Downey Jr",
    "Chris Hemsworth",
    "Cillian Murphy",
    "Keanu Reeves",
    "Dwayne Johnson",
    "Will Smith",
    "Leonardo DiCaprio",
    "Tom Cruise",
    "Zendaya",
    "Emma Watson",
    "Scarlett Johansson",
    "IShowSpeed",
    "Kai Cenat",
    "PewDiePie",
    "Markiplier",
    "Logan Paul",
    "KSI",
    "MKBHD (Marques Brownlee)",
    "Technical Guruji",
    "Physics Wallah (Alakh)",
    "Aman Dhattarwal"
]

def build_celebrity_names(n_students):
    names = list(PRIORITY_CELEBS)
    batch_num = 2
    while len(names) < n_students:
        for celeb in PRIORITY_CELEBS:
            names.append(f"{celeb} (Batch {batch_num})")
            if len(names) == n_students:
                break
        batch_num += 1
    return names[:n_students]

def generate_bca_dataset(n_students=600, seed=42):
    np.random.seed(seed)

    student_ids = [f"BCA2026_{1001 + i}" for i in range(n_students)]
    names = build_celebrity_names(n_students)
    semesters = np.random.choice([3, 4, 5, 6], size=n_students)

    attendance_pct = np.clip(np.random.normal(78, 13, n_students), 35, 100).round(1)
    prev_cgpa = np.clip(np.random.normal(7.2, 1.3, n_students), 4.0, 9.9).round(2)
    internal_1 = np.clip(np.random.normal(18, 4.5, n_students), 4, 25).round(1)
    internal_2 = np.clip(internal_1 + np.random.normal(0.5, 2.5, n_students), 4, 25).round(1)
    lab_score = np.clip(np.random.normal(20, 3.8, n_students), 5, 25).round(1)
    assignment_score = np.clip(np.random.normal(8.0, 1.8, n_students), 2, 10).round(1)
    late_submissions = np.random.poisson(1.8, n_students)
    lms_logins_weekly = np.clip(np.random.normal(9, 4, n_students), 0, 25).astype(int)
    study_hours_daily = np.clip(np.random.normal(2.8, 1.2, n_students), 0.5, 7.0).round(1)

    raw_score = (
        0.28 * prev_cgpa +
        0.10 * ((internal_1 + internal_2) / 50 * 10) +
        0.12 * (lab_score / 25 * 10) +
        0.15 * (attendance_pct / 10) +
        0.10 * assignment_score +
        0.10 * np.clip(study_hours_daily * 1.4, 0, 10) +
        0.08 * np.clip(lms_logins_weekly / 2.2, 0, 10) -
        0.18 * late_submissions +
        np.random.normal(0.6, 0.35, n_students)
    )
    final_cgpa = np.clip(raw_score, 3.5, 10.0).round(2)

    def classify_risk(row):
        if row["final_cgpa"] < 5.8 or row["attendance_pct"] < 65:
            return 2  # High Risk
        elif row["final_cgpa"] < 7.0 or row["attendance_pct"] < 75 or row["late_submissions"] >= 4:
            return 1  # Moderate Risk
        return 0      # Safe

    df = pd.DataFrame({
        "student_id": student_ids,
        "name": names,
        "semester": semesters,
        "attendance_pct": attendance_pct,
        "prev_cgpa": prev_cgpa,
        "internal_1": internal_1,
        "internal_2": internal_2,
        "lab_score": lab_score,
        "assignment_score": assignment_score,
        "late_submissions": late_submissions,
        "lms_logins_weekly": lms_logins_weekly,
        "study_hours_daily": study_hours_daily,
        "final_cgpa": final_cgpa
    })
    df["risk_level"] = df.apply(classify_risk, axis=1)

    df.to_csv("bca_students_data.csv", index=False)
    print("Dataset generated with celebrity names:")
    print(df[["student_id", "name", "semester", "final_cgpa"]].head(10).to_string(index=False))

if __name__ == "__main__":
    generate_bca_dataset()