import hashlib
import json
import os
from io import BytesIO

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from groq import APIError, Groq


REQUIRED_COLUMNS = [
    "student_id",
    "branch",
    "cgpa",
    "aptitude_score",
    "coding_score",
    "skills",
    "target_role",
]

ROLE_SKILLS = {
    "Cloud Engineer": [
        "AWS",
        "Azure",
        "Linux",
        "Networking",
        "Docker",
        "Kubernetes",
        "CI/CD",
    ],
    "Cybersecurity Analyst": [
        "Networking",
        "Linux",
        "Cybersecurity",
        "Ethical Hacking",
        "Cryptography",
        "Wireshark",
    ],
    "Data Analyst": [
        "Python",
        "SQL",
        "Pandas",
        "Statistics",
        "Excel",
        "Power BI",
        "Data Visualization",
    ],
    "Embedded Systems Engineer": [
        "C",
        "Embedded C",
        "Microcontrollers",
        "RTOS",
        "UART",
        "SPI",
        "I2C",
        "Debugging",
    ],
    "Electronics Engineer": [
        "C",
        "Analog Electronics",
        "Digital Electronics",
        "VLSI",
        "Microcontrollers",
        "Verilog",
        "PCB Design",
        "MATLAB",
    ],
    "Mechanical Design Engineer": [
        "CATIA",
        "SolidWorks",
        "AutoCAD",
        "ANSYS",
        "GD&T",
        "Design",
        "Manufacturing",
    ],
    "Software Developer": [
        "Python",
        "Java",
        "C++",
        "Data Structures",
        "Algorithms",
        "Git",
        "SQL",
        "OOP",
        "Problem Solving",
    ],
    "Web Developer": [
        "HTML",
        "CSS",
        "JavaScript",
        "React",
        "Node.js",
        "REST API",
        "Git",
    ],
}

SCORE_WEIGHTS = {
    "cgpa_score": 0.25,
    "aptitude_score": 0.25,
    "coding_score": 0.30,
    "skill_match_score": 0.20,
}


def parse_skills(value):
    if pd.isna(value):
        return []
    return [skill.strip() for skill in str(value).split(";") if skill.strip()]


def validate_and_score_csv(contents):
    if not contents:
        raise ValueError("The uploaded file is empty. Choose a CSV with student data.")

    try:
        frame = pd.read_csv(BytesIO(contents))
    except pd.errors.EmptyDataError as error:
        raise ValueError("The CSV is empty or has no header row.") from error
    except (pd.errors.ParserError, UnicodeDecodeError) as error:
        raise ValueError("Could not read this file as a valid CSV. Check its format and encoding.") from error

    frame.columns = [str(column).strip() for column in frame.columns]
    if len(frame.columns) != len(set(frame.columns)):
        raise ValueError("The CSV contains duplicate column names.")

    missing_columns = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing_columns:
        raise ValueError(
            "This CSV is missing required columns: "
            + ", ".join(missing_columns)
            + ". Required columns are: "
            + ", ".join(REQUIRED_COLUMNS)
        )
    if frame.empty:
        raise ValueError("The CSV has headers but no student rows.")

    frame = frame[REQUIRED_COLUMNS].copy()
    for column in ["student_id", "branch", "target_role"]:
        frame[column] = frame[column].fillna("").astype(str).str.strip()

    empty_fields = [
        column
        for column in ["student_id", "branch", "target_role"]
        if frame[column].eq("").any()
    ]
    if empty_fields:
        raise ValueError("Required values are missing from: " + ", ".join(empty_fields) + ".")

    if frame["student_id"].duplicated().any():
        duplicates = frame.loc[frame["student_id"].duplicated(keep=False), "student_id"]
        raise ValueError("Student IDs must be unique. Duplicates: " + ", ".join(duplicates.unique()[:5]) + ".")

    for column in ["cgpa", "aptitude_score", "coding_score"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
        if frame[column].isna().any():
            raise ValueError("The " + column + " column must contain a number in every row.")

    invalid_cgpa = ~frame["cgpa"].between(0, 10)
    if invalid_cgpa.any():
        raise ValueError("CGPA values must be between 0 and 10.")
    for column in ["aptitude_score", "coding_score"]:
        if not frame[column].between(0, 100).all():
            raise ValueError(column + " values must be between 0 and 100.")

    frame["skills"] = frame["skills"].fillna("").astype(str)
    unknown_roles = sorted(set(frame["target_role"]) - set(ROLE_SKILLS))
    if unknown_roles:
        raise ValueError(
            "No target-skill profile is configured for: "
            + ", ".join(unknown_roles)
            + ". Supported roles: "
            + ", ".join(sorted(ROLE_SKILLS))
            + "."
        )

    frame["cgpa_score"] = frame["cgpa"] * 10
    frame["skill_match_score"] = frame.apply(
        lambda row: 100
        * len(
            {
                skill.casefold()
                for skill in parse_skills(row["skills"])
            }
            & {skill.casefold() for skill in ROLE_SKILLS[row["target_role"]]}
        )
        / len(ROLE_SKILLS[row["target_role"]]),
        axis=1,
    )
    frame["readiness_score"] = sum(
        frame[column] * weight for column, weight in SCORE_WEIGHTS.items()
    ).round(1)
    frame["missing_skills"] = frame.apply(
        lambda row: [
            skill
            for skill in ROLE_SKILLS[row["target_role"]]
            if skill.casefold()
            not in {item.casefold() for item in parse_skills(row["skills"])}
        ],
        axis=1,
    )
    frame["readiness_band"] = frame["readiness_score"].apply(readiness_band)
    return frame


def readiness_band(score):
    if score >= 75:
        return "Ready"
    if score >= 50:
        return "Nearly"
    return "Not yet"


def generate_guidance(student):
    load_dotenv()
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is not set. Add it to a .env file or your environment, then try again."
        )

    student_skills = parse_skills(student["skills"])
    prompt_data = {
        "target_role": student["target_role"],
        "readiness_score": float(student["readiness_score"]),
        "readiness_band": student["readiness_band"],
        "cgpa": float(student["cgpa"]),
        "aptitude_score": float(student["aptitude_score"]),
        "coding_score": float(student["coding_score"]),
        "skills": student_skills,
        "missing_skills": student["missing_skills"],
    }
    response = Groq(api_key=api_key).chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an encouraging career-readiness coach. Base advice only on the "
                    "provided student data. Return one JSON object with exactly these keys: "
                    '"report" (an encouraging report of at most 120 words) and "learning_path" '
                    "(an array of exactly 3 objects, each with integer step 1, 2, or 3, "
                    'a concise "skill", and a concise "resource_type"). Avoid guarantees.'
                ),
            },
            {"role": "user", "content": json.dumps(prompt_data, ensure_ascii=False)},
        ],
        response_format={"type": "json_object"},
        temperature=0.4,
        max_tokens=500,
    )
    if not response.choices:
        raise ValueError("Groq returned no response choices. Please try again.")
    content = response.choices[0].message.content
    if not content:
        raise ValueError("Groq returned an empty response. Please try again.")

    try:
        result = json.loads(content)
    except json.JSONDecodeError as error:
        raise ValueError("Groq returned invalid JSON. Please try again.") from error

    report = result.get("report")
    learning_path = result.get("learning_path")
    if not isinstance(report, str) or len(report.split()) > 120:
        raise ValueError("Groq's readiness report must be text of no more than 120 words.")
    if not isinstance(learning_path, list) or len(learning_path) != 3:
        raise ValueError("Groq's learning path must contain exactly 3 steps.")

    for expected_step, item in enumerate(learning_path, start=1):
        if (
            not isinstance(item, dict)
            or set(item) != {"step", "skill", "resource_type"}
            or type(item.get("step")) is not int
            or item.get("step") != expected_step
            or not isinstance(item.get("skill"), str)
            or not item["skill"].strip()
            or not isinstance(item.get("resource_type"), str)
            or not item["resource_type"].strip()
        ):
            raise ValueError(
                "Groq returned an invalid learning path. Each step needs step, skill, and resource_type."
            )
    return {"report": report, "learning_path": learning_path}


def main():
    st.set_page_config(page_title="Career Readiness Dashboard", page_icon="🎓", layout="wide")
    st.title("Student Career Readiness Dashboard")
    st.caption(
        "Assess student readiness by target role, explore skill gaps, and generate personalized "
        "guidance with Groq."
    )

    uploaded_file = st.file_uploader("Upload student data (CSV)", type=["csv"])
    if uploaded_file is None:
        st.info(
            "Upload a CSV with these columns: "
            + ", ".join(REQUIRED_COLUMNS)
            + ". List multiple skills in the skills column separated by semicolons."
        )
        return

    csv_contents = uploaded_file.getvalue()
    try:
        students = validate_and_score_csv(csv_contents)
    except ValueError as error:
        st.error(str(error))
        return

    st.success("Loaded and validated " + str(len(students)) + " student records.")
    csv_digest = hashlib.sha256(csv_contents).hexdigest()[:12]

    with st.sidebar:
        st.header("Filters")
        branches = sorted(students["branch"].unique().tolist())
        selected_branches = st.multiselect("Branch", branches, default=branches)
        bands = ["Ready", "Nearly", "Not yet"]
        selected_bands = st.multiselect("Readiness band", bands, default=bands)

    filtered = students[
        students["branch"].isin(selected_branches)
        & students["readiness_band"].isin(selected_bands)
    ]
    summary_columns = [
        "student_id",
        "branch",
        "target_role",
        "readiness_score",
        "readiness_band",
        "cgpa_score",
        "aptitude_score",
        "coding_score",
        "skill_match_score",
        "missing_skills",
    ]
    summary = students[summary_columns].copy()
    summary["missing_skills"] = summary["missing_skills"].apply(lambda skills: "; ".join(skills))
    st.download_button(
        "Download batch summary CSV",
        data=summary.to_csv(index=False).encode("utf-8"),
        file_name="student_readiness_summary.csv",
        mime="text/csv",
    )

    overview_tab, leaderboard_tab, individual_tab = st.tabs(
        ["Overview", "Leaderboard", "Individual report"]
    )
    with overview_tab:
        metric_columns = st.columns(3)
        metric_columns[0].metric("Students in filter", len(filtered))
        metric_columns[1].metric(
            "Average readiness",
            f"{filtered['readiness_score'].mean():.1f}" if not filtered.empty else "—",
        )
        metric_columns[2].metric(
            "Ready",
            int(filtered["readiness_band"].eq("Ready").sum()),
        )
        st.subheader("Readiness overview")
        st.dataframe(
            filtered[summary_columns].sort_values("readiness_score", ascending=False),
            use_container_width=True,
            hide_index=True,
        )

    with leaderboard_tab:
        st.subheader("Readiness leaderboard")
        leaderboard = filtered.sort_values(
            ["readiness_score", "student_id"], ascending=[False, True]
        ).reset_index(drop=True)
        leaderboard.insert(0, "rank", range(1, len(leaderboard) + 1))
        st.dataframe(leaderboard[["rank"] + summary_columns], use_container_width=True, hide_index=True)

    with individual_tab:
        st.subheader("Individual student report")
        if filtered.empty:
            st.info("No students match the selected filters.")
        else:
            student_ids = filtered["student_id"].tolist()
            selected_id = st.selectbox("Student", student_ids)
            student = filtered.loc[filtered["student_id"] == selected_id].iloc[0]
            st.write(
                f"**{student['student_id']}** · {student['branch']} · "
                f"{student['target_role']}"
            )
            metrics = st.columns(4)
            metrics[0].metric("Readiness score", f"{student['readiness_score']:.1f}/100")
            metrics[1].metric("Band", student["readiness_band"])
            metrics[2].metric("Skill match", f"{student['skill_match_score']:.1f}%")
            metrics[3].metric("CGPA", f"{student['cgpa']:.2f}/10")
            st.write("**Skills:** " + (", ".join(parse_skills(student["skills"])) or "None listed"))
            st.write(
                "**Missing role skills:** "
                + (", ".join(student["missing_skills"]) or "No target skills missing")
            )

            report_key = csv_digest + ":" + str(selected_id)
            reports = st.session_state.setdefault("ai_reports", {})
            if st.button("Generate AI readiness report and learning path", key="generate_" + report_key):
                try:
                    reports[report_key] = generate_guidance(student)
                except (ValueError, APIError) as error:
                    st.error("Could not generate guidance: " + str(error))

            if report_key in reports:
                guidance = reports[report_key]
                st.markdown("**Encouraging readiness report**")
                st.write(guidance["report"])
                st.markdown("**3-step learning path (JSON)**")
                st.json(guidance["learning_path"])


if __name__ == "__main__":
    main()
