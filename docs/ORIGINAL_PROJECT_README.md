# CloudLog XAI
Local research prototype for **Explainable AI-Based Anomaly Detection in Cloud Environments Using Isolation Forest and SHAP**.

## Run on Windows (local)
From PowerShell:
```powershell
cd C:\Thesis\CloudLog-XAI
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
cd frontend
npm ci
npm run build
cd ..\backend
..\.venv\Scripts\python.exe -m uvicorn app.api:app --host 127.0.0.1 --port 8000
```
Open http://127.0.0.1:8000. Portable Node is provided locally in .tools when installed; add its path to PATH if npm is not installed system-wide. The supplied start-local.ps1 starts the built dashboard and API.

## Docker Compose

First install the private Qwen3 runtime and weights (once): run `install-qwen3.ps1` with Docker Desktop running. For subsequent launches run `start-docker.ps1` or start the existing Compose containers in Docker Desktop.
With Docker Desktop running (verified on this PC with WSL 3.0.5, Docker 29.10.2 and Compose 5.8.1):
```sh
docker compose up --build
```
UI: http://127.0.0.1:5173; API docs: http://127.0.0.1:8000/docs. SQLite persists in a named volume. Ports are bound to loopback, not publicly deployed. Local Windows execution does not require Docker.

## Demo and reference
Use Run synthetic demo or upload data/sample.json.gz, data/sample.csv or data/final_test.json. A .json file may contain a CloudTrail Records object, array, or single object. CSV supports eventTime/eventName or timestamp/api and common flattened fields. Optional historical known-normal reference must have >=100 records ending before the scored file; it is split chronologically 80/20. Without it, the bundled synthetic reference is used. Do not use synthetic reference to assess real deployments. Upload cap: 60 MiB decompressed and 100,000 events. SQLite stores normalized metadata and computed explanations locally, not full raw payloads. Do not upload sensitive real logs without appropriate authorization. This prototype has no authentication, encryption-at-rest, multi-user separation, or production hardening.

## Reproduce tests/evaluation
From backend:
```powershell
..\.venv\Scripts\python.exe -m pytest -q
..\.venv\Scripts\python.exe -m app.sample ../data
..\.venv\Scripts\python.exe -m app.evaluate
..\.venv\Scripts\python.exe -m app.smoke
```
Generator is deterministic seed 42 (fresh final test seed 73); labels are separate CSVs and not parsed as features. Evaluation uses chronological normal-only warm-up profile, later training and separate validation, then a fresh independently seeded held-out final test with 4 labelled injected scenarios. Synthetic data uses documentation-only IP addresses. Metrics, predictions, figures, manifests and HDFS snapshot are in research/. Earlier demonstration results are preserved under research/pilot/ and are not the final benchmark.

## Explainability
Isolation Forest score = 2^(negative expected isolation path length / c(n)), higher = more anomalous. TreeExplainer produces additive raw path-length contributions; sign inversion yields risk-direction values. The code checks score reconstruction on every event to tolerance 1e-6. SHAP is not a causal statement. Global mean absolute SHAP and local cumulative waterfall use the verified risk scale, not probability. The authoritative explanation is deterministic, from observed features and SHAP contributions. Qwen3 optionally provides a separately labelled narrative; it does not change any score, threshold, attribution or prediction.

## Existing thesis integration
The original C:\Thesis\ThesisProject stays intact. Existing verified HDFS metrics are copied read-only into research/hdfs_verified_metrics.csv and displayed separately from CloudTrail. HDFS block traces and CloudTrail API events are different units; no pooled metrics. Existing HDFS LSTM sequence comparator remains in the thesis. CloudLog's new model is Isolation Forest, keeping the research scope focused on IF + SHAP.

## Limitations
Simulated attacks are patterns in offline records, not real attacks. The threshold targets validation contamination and actual test anomaly rate can differ. Rolling context resets for each analyzed batch; first event gets a capped prior-gap value. CloudTrail logs do not generally show bytes exfiltrated; burst reads are behavioral proxies. Unknown/missing metadata may affect detection. No external validation or model accuracy claims about real infrastructure. Azure/GCP can be added as adapters returning the normalized schema. For architecture see architecture.mmd.

## Verified Docker demo
The api, frontend and private Ollama containers were started successfully. The demo processed 4,263 synthetic events, flagged 327, returned all 14 SHAP contributions and valid CSV/PDF exports. See research/docker_demo_verification.json. Open http://127.0.0.1:5173/ after starting Compose. Use start-docker.ps1 from the project on Windows for a repeatable launch.

## Ask XAI chatbot

The Ask XAI panel now offers a local Qwen3-4B-Instruct-2507 Q4_K_M narrative in Docker, with the original deterministic conversational assistant retained as authoritative evidence and fallback. It takes an analysis run and an optional selected event, retrieves only stored evidence from that run, and formats answers from computed features, anomaly scores and signed SHAP contributions. No external APIs, credentials, or network transmission of logs. Try "Summarize this analysis", "Show the highest-risk event", "What does its score mean?", "Why is this event unusual?", or "What should I investigate?". Select Explain on a row then Ask XAI about this event to inspect its context. The interface attempts to decline unsupported questions and rejects invalid evidence citations or numeric literals; this does not guarantee that all model-generated text is semantically accurate. Suggested investigation steps are hypotheses to verify, not proof of compromise. Chat turns stay in browser session memory; the API runs locally.

## Separate Thesis Research (HDFS) module

In the sidebar choose **Thesis Research (HDFS)**. This module uses the original trained Isolation Forest artifacts copied from the verified thesis experiment 20261222T175312Z, the original feature extractor, and the original trained LSTM weights exported to a local NumPy inference implementation. All 3,000 predictions across three models on the same 1,000 randomly selected original holdout blocks matched the stored final predictions; see research/hdfs_module/replay_verification.json. Numerical LSTM score difference was below 5e-7. No model retraining and no changes to the original thesis.

Run HDFS holdout demo or upload a CSV with BlockId, Features, TimeInterval, Latency (up to 5,000 completed block traces, 60 MiB). Label and Type are excluded. Choose a verified validation-only threshold policy; primary 1% normal-validation FPR and validation-max-F1 are explicitly distinct. The demo joins 33 known failures only after inference and displays subset metrics, not full-thesis metrics. IF uses signed SHAP contributions, LSTM uses token-loss diagnostics (not SHAP). Ask Thesis XAI answers from computed local HDFS evidence. All HDFS runs are stored independently from CloudTrail in hdfs_module.sqlite3 inside the same Docker volume. Verified full metrics, holdout predictions, Word/PDF results, and figures are available in the module. No cloud service or credentials are required.

## Local Qwen3 chatbot upgrade

The Qwen3 service is private to the Compose network, with no published model port. Exact Ollama tag: qwen3:4b-instruct-2507-q4_K_M. Model inference uses 2048 context tokens, temperature 0, one parallel request and up to 256 generated tokens. The initial model download uses the official Ollama registry; the inference container has no Internet route. Both CloudTrail and HDFS chat endpoints keep the original answer and show a separately labelled generated interpretation and its cited facts when the model response passes validation; on any error they return the deterministic answer. Only computed evidence is sent to the local model, not raw log records or identifiers. Literal numeric values and cited fact IDs are checked, which does not prove semantic correctness. Qwen3 is a presentation layer, not a detector, not a causal explanation and not part of the verified detection benchmark. Keep thesis results unchanged.

For initial installation or a resumable setup, run install-qwen3.ps1 with Docker Desktop running. The setup helper downloads only the model, then stops; inference runs on the isolated model network. The existing dashboard remains available with verified fallback if the model is absent.


Hardware validation: Quadro T1000 (4 GB) / Core i7. CUDA graph compatibility setting is applied to the pinned official Ollama image. The first GPU warm-up can be much slower than later responses; the API allows up to 210 seconds and keeps the one local model loaded for 15 minutes. Original computed explanations remain available if generation fails.

## v1.2.0 release verification (27 December 2026)

The current deployment uses Ollama 0.40.26, qwen3:4b-instruct-2507-q4_K_M (model ID 0edcdef34593; 2.5 GB downloaded weights). CUDA graph compatibility setting is enabled; no real cloud account or external inference service is used. Warm generated dialogue checks took 14.55-17.27 seconds. Ollama reported 85% GPU / 15% CPU model placement, not GPU utilization. Five of eight scripted functional check requests returned a generated narrative; three retained the verified deterministic answer. A cold model probe took 158 seconds. These are local smoke checks, not a statistical evaluation. Exact outputs are in research/qwen3_live_verification_final.json.

## Public CloudTrail upload package

Open Downloads/CloudTrail_10_JSON/Upload_Logs and select one of CloudTrail_01.json through CloudTrail_10.json. Under Reference (optional), select Downloads/CloudTrail_10_JSON/Optional_Reference/Known_Normal_Reference.json. The source is Ariel Cyber Innovation Center's 2026 Cloud Log Sampling Dataset (https://github.com/ArielCyber/cloud_log_sampling). Ten chronological files contain 7,315 deduplicated post-reference events, 2,585 labelled anomalous and 4,730 benign; labels are stored separately. The known-normal reference contains 16,486 unique records. Identity and IP aliases preserve equality; raw payloads and credentials are excluded. All eleven files passed parser, disjoint-ID and time-order checks. They are a demonstration subset, not the full published test corpus. Do not claim new metrics from these files until an independent held-out evaluation is performed. Using the synthetic default on the public dataset can flag all records; use the matched reference and keep the original synthetic and HDFS benchmark results distinct.

## Documentation

See docs/v1.2.0 for the technical guide, versioned architecture, research report and verification evidence. The earlier documentation remains preserved under previous/.
