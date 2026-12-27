# CloudLog XAI — Source Code Submission v1.2.0

**Explainable AI-Based Anomaly Detection in Cloud Environments Using Isolation Forest and SHAP**  
Supervisor-review research prototype. This source package is separate from the 5.52 GB portable executable.

## 1. Start on Windows (recommended)

1. Extract the **whole ZIP**.
2. Install **64-bit Python 3.12** from https://www.python.org/downloads/ (the original was verified using 3.12.10).
3. Open the extracted CloudLog-XAI folder and double-click **START_WINDOWS.cmd**.

The script creates a new local .venv, installs the pinned root requirements.txt and starts the app. The dashboard opens in your browser automatically. First setup needs internet for Python packages; after this, the core demo runs without internet. Leave the command window open; Ctrl+C stops the server. No Docker, Node.js or cloud account is needed for this startup method because the compiled React frontend is also included.

Windows terminal alternative:
    py -3.12 run_project.py

Linux/macOS terminal alternative (not separately verified on those OSes):
    python3.12 run_project.py

Manual setup on Windows:
    py -3.12 -m venv .venv
    .venv\Scripts\python.exe -m pip install -r requirements.txt
    .venv\Scripts\python.exe run_project.py

For macOS/Linux use .venv/bin/python instead. Python 3.12 x86-64 with compatible binary wheels is the verified Windows target. The script selects another free local port if 8000 is busy; use the address printed. Only 127.0.0.1 is bound. A modern browser and approx. 4 GB free for packages are recommended; 16 GB RAM is recommended for optional local Qwen3.

## 2. What is included and excluded

Included:
- backend/app/ — FastAPI, parser, chronological features, Isolation Forest, SHAP, SQLite, CSV/PDF, evidence-based chatbot and optional local Qwen adapter; backend/tests/ contains the unit/integration tests.
- frontend/src/ — original React source, package.json and package-lock.json; frontend/dist/ is the ready-built React UI.
- data/ — generated labelled synthetic CloudTrail reference, validation and holdout data; labels separate.
- research/hdfs_module/ — original fitted IF models, NumPy LSTM inference weights, thresholds, original feature schema, 1,000 held-out blocks, expected predictions, historical metrics, 86,259 original held-out predictions, results chapter and figures.
- research_experiment/ and pipeline_v2/ — corrected original HDFS training/evaluation code, fixed split manifest, core held-out evidence, LSTM checkpoint and reports/metrics. See docs/HDFS_REPRODUCTION.md for the separate optional training environment.
- samples/Public_CloudTrail/ — 10 sanitized public files and matched known-normal reference with provenance, sample labels separate.
- docs/ — architecture, method, research/technical report, and dataset provenance.
- requirements.txt and requirements-lock.txt — exact resolved Python dependencies used for the app; package-lock.json — exact frontend npm resolution.
- verification/ — actual functional test evidence; SHA256SUMS.txt — package integrity manifest.

Deliberately excluded: .venv, node_modules, Ollama binaries, 2.5 GB Qwen weights, Docker images, SQLite databases, local credentials, original 125 MB HDFS trace file and live uploads. This keeps the submission small. The demo works immediately after dependency installation without the full raw HDFS dataset. The source package is a research prototype, not a new detector-performance experiment.

## 3. Use the dashboard

- **CloudTrail:** Run synthetic demo at 2% contamination. Expect 4,263 events, 327 flagged, 3,936 normal in the verified demo. Explain an event to inspect the 14 signed SHAP values; use Ask XAI and CSV/PDF exports.
- **HDFS:** choose Thesis Research, choose the original IF sequence/timing or LSTM model and validation threshold policy, run the 1,000-block holdout demo. Inspect SHAP for IF; LSTM diagnostics are reconstruction losses, not SHAP.
- **Research benchmarks:** original HDFS and synthetic CloudTrail results are separate. The demo flag count is not the same as the evaluation at a different calibrated threshold. A flag is not proof of an attack.
- Upload data/sample.json.gz or the bundled public sample. For public CloudTrail logs use the supplied Optional_Reference/Known_Normal_Reference.json; do not upload ground-truth labels. Using synthetic reference for those logs may cause many false flags. Provenance and full limitations in docs/.

## 4. Optional local generative Qwen3 chatbot

The deterministic, evidence-grounded chatbot is always available. The optional Qwen3 narrative is not part of either detection model. Model weights are omitted from this submission intentionally.

1. Install Ollama locally from https://ollama.com/download (verified native and Docker version 0.40.26). Enable its local-only/no-cloud option before starting the service. From PowerShell for a standalone server: set $env:OLLAMA_NO_CLOUD='1'; ollama serve (launch in another terminal if needed).
2. In another terminal run:
    ollama pull qwen3:4b-instruct-2507-q4_K_M
3. Double-click START_WITH_QWEN_WINDOWS.cmd, or run:
    py -3.12 run_project.py --qwen
   Linux/macOS: python3.12 run_project.py --qwen

The exact model is approximately 2.5 GB. Download once on the reviewer computer. Optional GPU, CPU supported. It must be running at loopback port 11434 (or pass --qwen-port with the chosen local port). The launcher checks the exact checkpoint; no automatic download, cloud API, API key or public server. The model receives only computed evidence cards (no raw log payload or identifiers), and the verified answer is preserved even if generation fails validation. First generation may be slower. The bundled portable release generated actual local CPU replies in both modules; its records are included in verification/. Qwen3 is not an accuracy claim or a causal explanation. Confirm semantic correctness independently.

## 5. Test, develop, and reproduce

    py -3.12 run_project.py --setup-only
    py -3.12 run_project.py --test
    py -3.12 run_project.py --verify

The --verify flag starts a temporary loopback instance and checks the built UI, analysis, 3,000 exact HDFS model decisions, SHAP, export, upload and chatbot fallback. It keeps test SQLite data outside the normal store. Use --verify --qwen to also exercise the local model.

To regenerate the frontend (not required for use), install Node.js 22 and run:
    cd frontend
    npm ci
    npm run build

To rerun synthetic CloudTrail experiments, open a terminal in the project root:
    cd backend
    ..\.venv\Scripts\python.exe -m app.evaluate This regenerates research results in that working copy; preserve the supplied original evidence. The full HDFS experiment is a separate optional workflow: docs/HDFS_REPRODUCTION.md.

### Optional Docker
Docker is not needed for the recommended Python setup. For a CPU core demo after installing Docker Desktop/Compose:
    docker compose up --build
Open http://127.0.0.1:5173. For the optional local Qwen service:
    docker compose -f docker-compose.yml -f docker-compose.qwen.yml up -d --build
    docker compose -f docker-compose.yml -f docker-compose.qwen.yml exec ollama ollama pull qwen3:4b-instruct-2507-q4_K_M
The model service is not published to the host; it has cloud inference disabled and uses the local model. Initial package/model downloads require network access. These source-package Compose files are optional; the native Python route is verified from a fresh archive. Original Docker configuration is preserved in docs/ as historical context.

## 6. Privacy and research integrity

Local analysis store: storage/. Never submit live SQLite databases or real sensitive logs. No credentials or external inference API included. The app binds to loopback only; it is a prototype with no production authentication, multi-user isolation or encryption at rest. Export data only within authorization. Original research evaluation distinguishes validation from holdout and labels from features. The synthetic CloudTrail data is a controlled demonstration, not real cloud-attack validation. Any added names and authorship arrangements require supervisor approval; review and reproduce all results before submission.

Source/provenance for the public sample: Ariel Cyber Innovation Center Cloud Log Sampling Dataset, https://github.com/ArielCyber/cloud_log_sampling. Exact data derivation and limits in samples/Public_CloudTrail/Provenance.json.

