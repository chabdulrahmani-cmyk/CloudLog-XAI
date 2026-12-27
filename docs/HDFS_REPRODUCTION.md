# Optional full HDFS experiment reproduction

The application demo is independent of this workflow; it already has original verified fitted models and a 1,000-block held-out replay. Do not train on that replay subset. Use the original HDFS trace data for a full replication.

Required dataset: original Event_traces.csv used for the verified HDFS_v1 project (575,061 rows, 16,838 Fail, SHA-256 68cd80eac007b28f5ca10d8acceb104d61067e74e1c4eef2c6c6015b2d769d3c). This full raw 125 MB file is deliberately not included in the code submission; obtain the exact authorized copy from the thesis researcher, verify SHA-256, and save it as data/Event_traces.csv. A different raw HDFS edition or a differently processed trace CSV is not the same input. The required schema is BlockId, Label, Features, TimeInterval, Latency (Type excluded from predictors). Do not upload Label into inference inputs. Full dataset provenance is the recorded manifest, not an unverified internet link.

Create a separate research virtual environment to preserve the original training versions (Python 3.12.10, scikit-learn 1.6.1, NumPy 1.26.4, joblib 1.4.2, SHAP 0.47.2):
    py -3.12 -m venv .venv-research
    .venv-research\Scripts\python.exe -m pip install -r pipeline_v2\requirements.txt
    .venv-research\Scripts\python.exe -m pytest pipeline_v2\test_pipeline.py -q
Optional exact CPU sequence LSTM and chapter regeneration (the LSTM inference in the web app does not require PyTorch):
    .venv-research\Scripts\python.exe -m pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
    .venv-research\Scripts\python.exe -m pip install python-docx==1.2.0
The training environment's original full lock is pipeline_v2/requirements-lock.txt. The CPU Torch wheel requires its official CPU package index and may not be available on all architectures.

Run a new full experiment under a distinct output directory:
    .venv-research\Scripts\python.exe -m pipeline_v2.run --data data\Event_traces.csv --reserve-pilot --output new_runs\hdfs_if
    .venv-research\Scripts\python.exe -m pipeline_v2.run_lstm_benchmark --data data\Event_traces.csv --baseline new_runs\hdfs_if --output new_runs\hdfs_if\lstm_comparison
    .venv-research\Scripts\python.exe -m pipeline_v2.finalize_results --experiment new_runs\hdfs_if\lstm_comparison

To reproduce the LSTM comparison against the exact existing isolation-forest split, use --baseline research_experiment\hdfs_locked and --output new_runs\lstm_from_locked. The script verifies original dataset SHA-256, split/order and labels. The locked split and original predictions/metrics are in research_experiment/hdfs_locked, fitted IF artifacts and exported LSTM inference weights in research/hdfs_module. The archived .pt is the original locally generated checkpoint. Do not load substituted or untrusted model files. Re-running training is not necessary for application inference and may differ numerically across platforms.

The original final result used a 70/15/15 split, reserved the previously examined 50,000 pilot blocks to training, fit on normal training only, selected thresholds on validation only, evaluated once on 86,259 held-out blocks, and reported separate primary validation-normal 1% FPR and validation-max-F1 policies. Preserve original experimental results; no pooled HDFS/CloudTrail metrics. This package bundles the original methods, not a newly trained model.

