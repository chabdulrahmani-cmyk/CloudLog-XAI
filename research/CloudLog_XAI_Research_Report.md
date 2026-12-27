# CloudLog XAI - Research report v1.2.0 (review draft)
## Scope
Practical implementation of Explainable AI-Based Anomaly Detection in Cloud Environments Using Isolation Forest and SHAP. HDFS block benchmark and its LSTM comparison remain unchanged; CloudTrail is an independent synthetic event benchmark.
## Protocol
2,267 warm-up profile events, 9,072 model training events, 3,232 validation events, 4,263 independently seeded final test events (250 anomalies). Seed 42 pilot retained separately. Final test seed 73. No labels used by the model; preset normal validation target 2%.
## Metrics
|Model|Precision|Recall|F1|PR-AUC|ROC-AUC|FPR|
|---|---:|---:|---:|---:|---:|---:|
|Isolation Forest|0.7492|0.9800|0.8492|0.9604|0.9976|0.0204|
|Rule baseline|0.8369|0.7800|0.8075|0.8116|0.8859|0.0095|

## Limitations
Synthetic patterns are not real attacks, and metrics cannot be generalized to production. SHAP explains model risk, not causal evidence. No real accounts connected. Rule baseline precision is higher; IF recall and PR-AUC are higher. Reference behavior can drift. Separate HDFS metrics are not combined with CloudTrail.

## Local Qwen3 dialogue update (27 December 2026)
Qwen3-4B-Instruct-2507 Q4_K_M is a local explanation layer, not a detection algorithm. Ollama is isolated on an internal Docker network, no published port. The original deterministic answer remains authoritative; cited fact IDs and numeric literals are verified. Qwen3 receives only structured computed evidence and user questions, not raw log records or credentials. Validation cannot guarantee semantic fidelity. The model has no tools or ability to take action.

|Functional smoke check|Result|Elapsed seconds|
|---|---|---:|
|cloud event|generated|16.74|
|cloud follow-up|generated|17.27|
|cloud overview|not_used|14.16|
|unsupported question|not_used|4.28|
|local guardrail|blocked|0.01|
|HDFS IF block|generated|14.75|
|HDFS historical benchmark|generated|14.55|
|HDFS LSTM block|generated|15.20|

Five checks generated a narrative, three used verified fallback (including unsupported question and a blocked instruction). GPU/CPU placement 85%/15%; not utilization. The cold probe took 158 seconds after adapting CUDA graph settings. This small smoke test does not measure explanation accuracy, robustness or analyst usability. No benchmark models were retrained and no original HDFS or synthetic CloudTrail metrics changed.

## Public CloudTrail upload example
Ariel Cyber Innovation Center (2026), Cloud Log Sampling Dataset, https://github.com/ArielCyber/cloud_log_sampling. The derived upload package comprises 7,315 unique chronological post-reference records across ten files with separate source labels (2,585 anomalous; 4,730 benign), plus 16,486 benign reference records. Source labels are excluded from inputs, identities and IPs consistently aliased, unnecessary sensitive payloads discarded. Parser and time-order validation only; no new detector performance claims. Read accompanying provenance and ground-truth CSV.

## Sources and evidence
- https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507
- https://ollama.com/library/qwen3:4b-instruct-2507-q4_K_M
- https://github.com/ArielCyber/cloud_log_sampling
- research/qwen3_live_verification_final.json and original frozen benchmark files.

This release is for author/supervisor review. OpenAI ChatGPT assisted with the documentation, writing/formatting, integration code and extraction of smoke-check data; Qwen3 generated the recorded chatbot answers. Numerical evidence must be independently checked.
