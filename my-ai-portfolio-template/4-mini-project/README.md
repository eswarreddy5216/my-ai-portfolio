# Student Career Readiness Dashboard

A Streamlit application for uploading student skill data, calculating role-based readiness, exploring skill gaps, and generating personalized reports and learning paths with the Groq API.

## Setup

1. Install Python 3.10 or newer.
2. Install the packages listed in `requirements.txt`:

   ```powershell
   pip install -r requirements.txt
   ```

3. Copy `.env.example` to `.env` and replace the placeholder with your Groq API key:

   ```text
   GROQ_API_KEY=your_groq_api_key
   ```

   Keep `.env` private; it is excluded by `.gitignore`. Alternatively, set `GROQ_API_KEY` in your environment.
4. Start the application when you're ready:

   ```powershell
   streamlit run app.py
   ```

The application only calls Groq when you select a student and click **Generate AI readiness report and learning path**. Without a configured key, CSV scoring and exploration still work; AI generation will display a configuration error.

## CSV format

Upload a CSV with these required columns:

| Column | Description |
| --- | --- |
| `student_id` | Unique student identifier |
| `branch` | Academic branch |
| `cgpa` | CGPA on a 0–10 scale |
| `aptitude_score` | Aptitude score on a 0–100 scale |
| `coding_score` | Coding score on a 0–100 scale |
| `skills` | Semicolon-separated skills, such as `Python;SQL;Git` |
| `target_role` | One of the target roles listed below |

Supported target roles are Cloud Engineer, Cybersecurity Analyst, Data Analyst, Embedded Systems Engineer, Electronics Engineer, Mechanical Design Engineer, Software Developer, and Web Developer. CSV headers are case-sensitive. Student identifiers must be unique.

## Readiness score

The application calculates each student's score as:

```text
readiness score =
    (CGPA / 10 × 100 × 0.25)
  + (aptitude score × 0.25)
  + (coding score × 0.30)
  + (target-role skill coverage × 100 × 0.20)


link = https://my-ai-portfolio-fgeprmawwzuweph3bqpuqy.streamlit.app/
```

The fixed weights are **CGPA 25%**, **aptitude 25%**, **coding 30%**, and **target-role skill coverage 20%**. Skill coverage is the percentage of the role's configured required skills present in the student's semicolon-separated skills list; comparison is case-insensitive.

Readiness bands are **Ready** at 75 or above, **Nearly** from 50 through 74.9, and **Not yet** below 50. The app provides branch and band filters, a leaderboard, an individual student view, and a CSV download of the complete uploaded batch summary.

## Groq-generated guidance

The AI report is limited to 120 words. The learning path is returned as JSON with exactly three objects, each containing `step`, `skill`, and `resource_type`. Guidance uses the `llama-3.3-70b-versatile` Groq model and the student's score, target role, and skill gaps.
