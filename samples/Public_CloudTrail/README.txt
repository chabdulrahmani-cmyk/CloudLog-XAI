CLOUDTRAIL | 10 JSON upload files for CloudLog XAI

Source: Cloud Log Sampling Dataset, Ariel Cyber Innovation Center, 2026.
https://github.com/ArielCyber/cloud_log_sampling
The authors collected real CloudTrail traces in a controlled AWS research deployment with simulated benign and attack activity, then anonymized their release. This is not your own AWS data or a real-world production incident.

WHAT YOU GET
Upload_Logs/CloudTrail_01.json through CloudTrail_10.json: 7,315 events in 10 chronological batches, 2,585 source-labeled anomalies and 4,730 source-labeled benign events.
Optional_Reference/Known_Normal_Reference.json: 16,486 distinct source-labeled benign events.
File_manifest.csv gives counts and dates. Ground_truth_DO_NOT_UPLOAD.csv stores original dataset labels separately. Do not upload it into the detector; use only for later evaluation.
Provenance is in Provenance.json. Original source archives are saved locally in Source_archives, NOT included in the upload ZIP.

WHY A SUBSET?
Original test archive: 24,087 records, 24,079 unique IDs. Original base: 16,495 records, 16,486 unique IDs. Removed repeated event IDs. The test subset contains all unique test events strictly after the benign reference's end, 2026-02-20T14:28:53Z, because CloudLog XAI requires the known-normal reference to precede the uploaded events. Earlier test records are omitted from these ten practice files (the source archive is intact). This is a demonstration subset, not the full published benchmark. Label prevalence is not a real incident-rate estimate. Files partition a continuous dataset by chronological order, not ten independent attacks.

PRIVACY & FORMAT
Every upload is a JSON object with a Records array. The files retain observed times, event IDs, API names, service, region, read-only and error fields; known-principal equality and IP equality are preserved using deterministic aliases. All unnecessary payloads, account/resource identifiers, access key fields, credentials, raw request/response bodies and outcome labels are removed (only ConsoleLogin Success/Failure may be kept for the login feature). Source addresses use reserved benchmarking addresses, not actual original IPs. No invented events.
The app parser validated all 10 files plus the reference and checked chronological ordering and disjoint event IDs. Model detections are not guaranteed to match source labels; assess independently and do not present this subset as a new research result.

HOW TO USE
1. Open http://localhost:5173/ on your laptop.
2. Choose any one of the 10 JSON files under Log file.
3. Under Reference (optional), choose Known_Normal_Reference.json. Use the same reference for every upload. Without a reference, the application uses its bundled synthetic reference, which is not a matched domain baseline.
4. Select a contamination setting (e.g. the default 2% validation-normal target), click Analyze upload.
5. Click Explain on an event, then Ask XAI. Review actual SHAP contribution and score. An alert is not a confirmed attack.
6. Repeat for the remaining files. Rolling history resets per file; do not pool batch predictions as a validated continuous benchmark.
