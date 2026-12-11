# Five-Minute Video Plan

| Time | Required focus | Evidence to show |
|---|---|---|
| 0:00–0:40 | Question, owner, affected party, boundary | Show `system-charter.yaml`: state the question (what prerequisite skills to teach first), `Instructor` as decision owner, `students` as affected party, and boundary (MC exams only; no automated grading or causal claims). |
| 0:40–1:20 | Observation, provenance, semantics, representation | Show `artifact-registry.csv` + `test datasets/HCI/responses.csv` & `answer_key.csv`: 651 real students x 20 HCI items (`HCItest.rda`, `HCIkey.rda`, McFarland 2017 PDF) with A–E options and Table 1 concept tags. |
| 1:20–2:10 | Central claim and uncertainty | Show `final_portfolio_testdriven_bio_scc.png` (or live dashboard): 61.1% mean, calibrated $\tau = 0.84$, 19 SCCs (`SCC_3` 84.8% unlocking 8 skills; `SCC_17` 29.6%, `SCC_4` 40.4%), IRT $\theta$, and `1.49x` top distractor lift (`final_portfolio_testdriven_misconception_lift.png`). |
| 2:10–3:00 | Causal question, simulation, alternatives, tradeoffs | Show `Teaching & Learning Order` tab: explain Phase 1 -> Phase 2 topological sequence as a simulated hypothesis vs. naive difficulty ranking, and note cross-sectional correlation cannot prove causation. |
| 3:00–3:50 | Bounded AI, authorization, evaluation or red team | Show `AI-USE.md` + `SCC_3` inspector: Gemini (`gemini-3.5-flash-lite`) only generates advisory JSON labels/remediation; instructor authorizes decisions; show `N < 20` stop condition. |
| 3:50–4:35 | Two-way trace and controlled failure | Show `integrated-trace.csv` (backward to raw HCI, forward to revision) and `failure-and-repair.md` (`404`/`429` silent LLM fallback -> `gemini-3.5-flash-lite` + backoff, and `\bfunction\b` CS misclassification fix). |
| 4:35–5:00 | Supported status, limitation, revision trigger | Show `feedback-responsibility-plan.md` & `validate_package.py` (`PASS`): supported for formative prioritization on HCI (`N = 651`), limited by single-exam snapshot, revised when post-test scores stall or an instructor flags an SCC. |
