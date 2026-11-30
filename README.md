# Multiple-Choice Exam Psychometric & Knowledge Tracing Pipeline

A comprehensive diagnostic engine and interactive web dashboard that adapts Item Response Theory (IRT), Knowledge Space Theory, Association Rule Mining, Strongly Connected Components (SCCs), Student Clustering, and Collaborative Filtering to static multiple-choice exam response sheets (such as Scantron midterms, Canvas quizzes, or standardized tests).

---

## Key Capabilities

1. **Statistical Prerequisite Discovery & Strongly Connected Components (SCCs)**:
   - Estimates conditional mastery $P(Q_i = 1 \mid Q_j = 1) \ge \tau$ filtered by **Lift ($\ge 1.05$)** and **Phi association ($\phi \ge 0.05$)** to prevent easy questions from becoming false prerequisites.
   - Groups mutually implying questions ($Q_i \leftrightarrow Q_j$) into atomic micro-skills using the custom **Kosaraju SCC algorithm in `scc.py`** (`find_sccs`).
   - Condenses SCCs into a **Directed Acyclic Graph (DAG)** with transitive reduction and renders it both in Mermaid syntax and as an interactive SVG in the web dashboard.

2. **Question-Text-First LLM Skill Summarization**:
   - `topic_tag` is completely optional—SCCs are discovered purely from student response statistics.
   - When `question_text` and answer choices (`options` or `option_a`–`option_e`) are provided in `answer_key.csv`, `--llm-label` sends each SCC's questions and distractor traps to **Gemini (`gemini-2.5-flash`)** (or OpenAI / offline fallback) to summarize the underlying skill and diagnose misconceptions.

3. **Distractor, Co-Mastery & Co-Error Association Rules**:
   - Mines student transactions encoded as `(Question_ID, Chosen_Option)` to surface systematic wrong-answer traps (e.g., `{Q07_Opt_B, Q09_Opt_B} => {Q08_Opt_B}`) alongside question-level co-mastery and co-error rules.

4. **Teaching Sequence & Curriculum Evaluation**:
   - Organizes all discovered skills into **Teaching Phases** in topological prerequisite order, flagging **High-Priority Bottlenecks** and showing what each skill requires and unlocks downstream.

5. **IRT Ability ($\theta$), Student Cohorts & Personalized Study Plans**:
   - Estimates Rasch (1-PL) IRT latent ability ($\theta$) for each student and difficulty for each skill.
   - Segments students into learning archetypes with KMeans and generates prerequisite-ordered study plans via user-based collaborative filtering.

6. **Interactive Web Dashboard (`dashboard.html`)**:
   - **Multi-Exam Management**: Drag-and-drop CSV upload with a subject-themed real-time analysis popup, persistent storage under `exams/`, an exam selector, and **Delete Test**.
   - **Full Exploration**: Interactive SVG DAG, **Test Summary & Insights**, **Teaching & Learning Order**, **Misconceptions & Rules**, **Student Cohorts**, **Student Study Plans**, and **Overall Student Progress** across all saved tests.
   - **Search, Sort & Dynamic Tooltips**: Instant search and sortable columns across tables, plus hover/click popovers that explain every metric and rule in plain English.

---

## Input Data Schema

The pipeline requires two lightweight CSV tables:

### 1. `responses.csv`
| student_id | question_id | selected_option |
| :--- | :--- | :--- |
| Student_001 | Q01 | A |
| Student_001 | Q02 | B |
| Student_002 | Q01 | C |

### 2. `answer_key.csv`
Only `question_id` and `correct_option` are required. Include `question_text` and `option_a`–`option_d` (or `options`) for LLM skill summarization; `topic_tag` is optional.

| question_id | correct_option | question_text *(optional)* | option_a | option_b | option_c | option_d |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Q01 | B | Evaluate: 3 + 4 * 2 | 14 | 11 | 10 | 9 |
| Q02 | C | Evaluate: 18 - 6 / 2 | 6 | 12 | 15 | 9 |

Example files without `topic_tag` are included in the repo: `example_responses.csv` and `example_answer_key.csv`.

---

## Quickstart & CLI Commands

### 1. Launch the Web Dashboard
```bash
export GEMINI_API_KEY="your-api-key-here"   # optional, for live Gemini skill summaries
.venv/bin/python MC_tests.py serve --port 8080
```
Then open **http://127.0.0.1:8080/dashboard.html** to view saved tests, drag-and-drop new CSVs, and track student progress across exams.

### 2. Run Benchmark Demo (Synthetic Diagnostic Exam)
```bash
.venv/bin/python MC_tests.py demo --export-csv --llm-label
```
Generates a 350-student, 24-question synthetic exam, prints the full terminal report, and exports `sample_responses.csv`, `sample_answer_key.csv`, `diagnostic_report.md`, `diagnostic_report.json`, and `student_recommendations.json`.

### 3. Analyze Any Custom Exam via CLI
```bash
.venv/bin/python MC_tests.py analyze --responses example_responses.csv --key example_answer_key.csv --llm-label
```

Optional arguments:
- `--llm-label`: Auto-summarizes each SCC skill and misconception using Gemini/OpenAI (or offline synthesizer if no API key is set).
- `--tau`: Custom mastery implication threshold (default: auto-calibrated based on test mean).
- `--output-md`: Custom path for Markdown diagnostic report.
- `--output-json`: Custom path for structured JSON export.
- `--output-recommendations`: Custom path for the per-student recommendations JSON dictionary.

---

## Potential Improvements

Ideas:

- **Answer text**: Add support for using the chosen answer text versus the other answer choices to evaluate each student's thought process and their misconceptions
- **Test speededness** Account for speededness if possible