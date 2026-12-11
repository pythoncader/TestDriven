# Controlled Failure and Repair

## Failure injected

Two linked failures were surfaced and tested on the HCI (`N = 651`, `20` items) vertical trace:

1. **Silent LLM Degradation (`HTTP 404` / `HTTP 429`)**: `MC_tests.py` (`ExamDiagnosticPipeline` / `call_llm`) sent all 19 SCC requests to `gemini-2.5-flash` (which returned `HTTP 404: Not Found` after model retirement) and subsequently to `gemini-3.8-flash` in rapid succession without pacing or retry, triggering `HTTP 429: Too Many Requests` (quota exceeded). On failure, `call_llm` silently fell back to the offline heuristic string: `"No dominant distractor rule detected (offline fallback; set GEMINI_API_KEY for LLM diagnosis)"`.
2. **Domain Misclassification in UI (`dashboard.html`)**: `detectEducationTheme()` checked a Computer Science regex containing `\bfunction\b` *before* the Science/Biology regex. Because HCI Item 4 states *"A homeostatic control mechanism functions to maintain..."*, the Biology exam was labeled `"Computer Science"`.

## Why the failure matters to the central trace

In `integrated-trace.csv` (Step 5 -> Step 8), instructors rely on the dashboard's SCC titles, misconception diagnoses, and subject framing to select Phase 1 bottlenecks for remediation. Silent fallback told the user `GEMINI_API_KEY` was missing even when `.env` was configured, replacing real question-aware diagnoses with generic placeholder text, while mislabeling Biology as Computer Science broke domain-boundary trust (`system-charter.yaml`).

## Detection evidence

- **Server & API logs**: `MC_tests.py serve` logged `[Notice] Gemini API call skipped/failed (HTTP Error 404: Not Found)` and `[Notice] Gemini API call skipped/failed (HTTP Error 429: Too Many Requests)` during HCI uploads, and the dashboard UI displayed the offline fallback string in the `SCC_3` inspector panel.
- **Direct endpoint probe**: Querying `generativelanguage.googleapis.com/v1beta/models` confirmed `gemini-2.5-flash` returned `404`, `gemini-3.8-flash` returned `429` (quota exhausted), and `gemini-3.5-flash-lite` returned `200 OK` with valid JSON.
- **UI regex inspection**: Inspecting `dashboard.html` (`detectEducationTheme`, lines 2219–2234) confirmed `\bfunction\b` matched HCI Biology text ahead of the Science check.

## Repair, bounded unknown, or justified refusal

- **Model & Rate-Limit Repair (`MC_tests.py`, lines 867–895 & 980–985)**:
  - Switched the Gemini endpoint from retired/exhausted models to `gemini-3.5-flash-lite`.
  - Added exponential backoff retry (`2s`, `4s`, `8s`, up to 4 attempts) on `HTTP 429` responses and `0.5s` pacing between SCC calls.
  - Verified live JSON output (`"micro_skill_name": "Homeostatic Negative Feedback Loops"`, `"cognitive_depth": "Application"`) and confirmed all 19 HCI SCC titles and teaching guidance populated in `exams/biology_exam_1_20261130_222639/diagnostic_report.json`.
- **Subject Classification Repair (`dashboard.html`, lines 2224–2230)**:
  - Moved the Science/Biology regex ahead of Computer Science, expanded biology terms (`homeostasis`, `organism`, `sensor`, `effector`, `blood`, `glucose`, `calcium`, `oxygen`, `physiolog`), and removed `\bfunction\b` from the CS regex.
- **Bounded Unknown / Stop Condition**:
  - When `N < 20` or all LLM retries fail, outputs remain explicitly marked as statistical-only / offline fallback rather than fabricated diagnoses, and `system-charter.yaml` requires human instructor verification before acting.

## Regression test or future control

1. **Pre-run API & `.env` smoke check**: Before bulk SCC labeling, verify `GEMINI_API_KEY` against the configured model endpoint with a single JSON-schema probe (`generateContent`), failing loudly in logs if `404`/`429` persists after backoff.
2. **UI Theme Regression Check**: Assert that `detectEducationTheme("biology_exam", <HCI answer_key.csv text>)` returns `"Science"` rather than `"Computer Science"`.
