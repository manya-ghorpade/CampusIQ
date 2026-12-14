# Agentic AI-Based Campus Placement Intelligence System

A local Streamlit application for placement data ingestion, versioned history, schema-aware analytics, student search, and Random Forest placement estimates. SQLite stores the working dataset. LangGraph is required for the application workflows; Ollama is optional, and deterministic analytics and search fallbacks remain available without a local LLM.

## Problem and objectives

Placement teams receive changing spreadsheets and need a reliable way to validate updates, preserve history, examine outcomes, search records, and assess placement patterns. This app provides transactional CSV/Excel imports, a durable student and upload history, automatic analytics after successful imports, safe natural-language filters, and an evaluated supervised model.

## Architecture

Streamlit submits upload, analytics, search, and prediction operations to `agents/supervisor.py`. Its compiled LangGraph has distinct supervisor, data-processing, autonomous-analytics, student-search, prediction, and response nodes. The supervisor routes explicit operations deterministically and returns a structured state with agent output, status, errors, and execution history. A successful upload runs the data transaction and snapshot first, then follows a conditional graph edge to analytics; a failed upload skips analytics. Analytics errors are reported separately because the import may already be committed. If LangGraph is unavailable, the workflow returns an orchestration error instead of silently bypassing the graph.

The nodes reuse the existing agent classes and services. Analytics first profiles the active schema, placement labels, missing values, duplicate IDs, numeric/categorical fields, and snapshot availability. Ollama receives that compact context and a registry containing only tools whose required fields exist. It returns a structured plan with an objective, analysis question, rationale, and priority; the service validates every selection before dispatching its application-owned Python/Pandas function. Available tools include placement summary, academic score comparisons, specialisation/work-experience/gender/degree-type comparisons, salary distribution, historical comparison, data-quality checks, and numerical outliers using the 1.5×IQR rule.

After execution, a separate Ollama review receives calculated aggregates and sample sizes and can request uncompleted allowlisted tools. Follow-up is bounded by `MAX_ANALYTICS_INVESTIGATIONS` (default 3), tool selection is capped, and completed tools cannot repeat. Planner or reviewer failures use deterministic schema-aware behavior and are recorded in the report. Final findings and recommendations are generated from calculated tool results; the LLM does not supply numerical results. Reports remain JSON in the existing `analytics_reports` table, with a versioned report body so older saved reports remain readable. The analytics UI separates planned analyses, executed analyses, follow-up investigations, review status, findings, recommendations, limitations, and whether Ollama or fallback logic was used.

Search asks Ollama to interpret natural language into validated field/operator/value filters when available, with the existing rules fallback offline. No LLM output is executed as SQL or Python. Prediction uses the existing Random Forest pipeline and excludes salary as a pre-placement feature.

## Agents and workflows

- **Central Supervisor:** LangGraph workflow that routes uploads, analytics, search, and prediction operations through separate nodes, collects results, tracks status, and captures agent errors.
- **Data Processing Agent:** upload parsing, validation, duplicate detection, transactional upsert, and snapshot creation (implemented as the ingestion service used by the UI).
- **Autonomous Analytics Agent:** schema-aware calculated summaries, optional Ollama plan, historical comparisons, report persistence, and upload-triggered execution.
- **Student Search Agent:** Llama 3.2 maps natural-language requests to validated field/operator/value filters; rule-based interpretation is the offline fallback. Structured filters stay deterministic.
- **Prediction Agent:** Random Forest pipeline with preprocessing, holdout metrics, confusion matrix, baseline, and feature importance.

## Technology

Python, Streamlit, SQLite, Pandas, NumPy, OpenPyXL, scikit-learn, Plotly, LangGraph, Ollama, and Llama 3.2. The Ollama planner uses JSON output and only chooses among existing analysis names. It does not calculate factual metrics.

## Dataset and fields

Initial dataset: [Kaggle Campus Recruitment dataset](https://www.kaggle.com/datasets/benroshan/factors-affecting-campus-placement). The Kaggle artifact itself is not bundled. Common published columns include `sl_no`, `gender`, `ssc_p`, `ssc_b`, `hsc_p`, `hsc_b`, `hsc_s`, `degree_p`, `degree_t`, `workex`, `etest_p`, `specialisation`, `mba_p`, `status`, and `salary`; the app inspects the uploaded file and only uses fields it actually finds. `sl_no` is treated as a dataset record identifier, not a verified institutional student number. Replace it with the institution's stable ID before operational use. Missing salaries for unplaced students remain missing.

Download `Placement_Data_Full_Class.csv` from Kaggle and place it in `data/raw/`. If Kaggle access is unavailable, download it manually after signing in. Never put private student information in Git. Sample update generation is explicitly labelled synthetic and requires a seed CSV.

## Structure

```text
app.py                    Streamlit dashboard (7 sections)
agents/                   Supervisor and agent entry points
config/                   Environment based settings
database/                 SQLite schema, initialization, access
services/                 Import, analytics, and search services
ml/                       Random Forest training and prediction
workflows/                Workflow entry points
utils/                    Synthetic update utility
tests/                    Automated service and model tests
data/raw/                 User supplied source data (ignored by Git)
data/models/               Trained model artifact (ignored by Git)
```

## Windows PowerShell setup

```powershell
cd C:\Users\User\OneDrive\Desktop\Campus_Recruitment_Data_Analysis
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
streamlit run app.py
```

The project was implemented and exercised with Python 3.13. Set `DATABASE_PATH`, `OLLAMA_BASE_URL`, `OLLAMA_MODEL`, `MAX_ANALYTICS_INVESTIGATIONS`, and `MAX_UPLOAD_MB` in `.env` as needed. SQLite initializes automatically.

### Ollama and Llama 3.2 (optional)

Install Ollama for Windows, then run:

```powershell
ollama pull llama3.2
ollama serve
```

The analytics workflow uses Ollama only to choose optional analyses from a strict allowlist. If Ollama is unavailable, deterministic analysis and reports continue, and the report records the fallback. The code does not rely on model tool calling.

### Train and use the model

Start the application, upload a dataset containing a placement target and supported pre-placement features, then open **Placement Prediction** and choose **Train / evaluate Random Forest**. Holdout evaluation is completed before a separate deployment pipeline is fitted on all eligible records and stored as an immutable version below `data/models/versions` (or the directory containing `PLACEMENT_MODEL_PATH`). New versions are candidates until explicitly activated in **Model Management**. The active pointer and registry are local JSON files; the latest five previous versions plus the active version are retained by default (`MODEL_RETAIN_PREVIOUS_VERSIONS`). Salary is never used as a placement feature because it is a post-outcome field. Displayed Random Forest model scores are uncalibrated outputs, not actual placement chances; predictions are estimates, not guarantees.

### Dashboard usage

Use **Data Upload** to inspect a file preview and validation errors before import. Incremental updates insert and revise matched IDs. Full snapshot marks rows absent from the supplied cohort as inactive while retaining their database and change history; only rows in the new file count as the current cohort. No student record is deleted. Successful imports create a snapshot and then route to analytics through the LangGraph supervisor. If analytics fails after the import commits, the UI reports that separately from upload status. **Student Search** uses the configured Ollama model (default `llama3.2`) to map natural-language requests into validated filters when available, then uses the constrained local rule parser if Ollama is offline. Other pages show current, historical, model, and report data.

In incremental uploads, a column omitted from the file preserves its existing value for matched students. A blank cell in a supplied optional column explicitly clears that value to `NULL`. Student IDs and placement status are required and cannot be blank. Percentage fields ending in `_p` must be numeric and between 0 and 100; supported salary columns must be numeric but have no imposed upper limit.

Upload history retains each validated attempt, including failures and their reasons. Student field changes and archive/reactivation events are recorded against the upload. Student changes and the aggregate snapshot commit together; only successful imports receive a snapshot. Analytics status is tracked separately because analytics runs after the import commits.

### Synthetic update utility

```powershell
python -m utils.generate_simulated_updates data\raw\Placement_Data_Full_Class.csv --output data\sample
```

Generated records are artificial demonstrations and must not be described as institutional outcomes.

### Tests

```powershell
pytest -q
```

## Database tables

`students` stores normalized fields, the full source row as JSON, and an active-cohort flag. `upload_history` records file, mode, status, and counts. `student_history` records created/changed rows per upload. `daily_analytics` records one snapshot per successful import. `analytics_reports` stores timestamped JSON findings. Foreign keys are enabled. SQLite FTS5 is initialized when available; search remains functional without the extension.

## Limitations and future work

No Kaggle data was bundled; the initial schema and model metrics depend on a real upload. The supplied public dataset is small and uses a serial number, not a real student identity. Natural-language search currently handles common constrained intents rather than arbitrary questions. FTS5 is optional. LLM agent planning depends on Ollama availability and does not replace calculated analysis. Full snapshot intentionally does not delete missing IDs. Future work can add institution-approved identity mapping, explicit reconciliation/retirement workflows, richer date-specific cohort models, access control, and stronger evaluation on representative institutional data.
