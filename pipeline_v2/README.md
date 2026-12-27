# Corrected HDFS experimental pipeline (v2)

The original source, saved models, papers and charts have not been overwritten.

Run from C:\Thesis\ThesisProject with the new environment:
```powershell
.\.venv_v2\Scripts\python.exe -m pytest pipeline_v2\test_pipeline.py -q
.\.venv_v2\Scripts\python.exe -m pipeline_v2.run --max-rows 50000
.\.venv_v2\Scripts\python.exe -m pipeline_v2.run --reserve-pilot
```
Omit --max-rows for full-data experiments. The explicit 50,000-block pilot is stratified and is not a full-dataset result. Each run creates a new experiments_v2 directory with a timestamp, manifest, per-block split assignments, held-out scores, metrics, fitted models, and real plots. No old outputs are used. 
Optional sequence LSTM: install CPU PyTorch from the official PyTorch instructions in .venv_v2, then run --with-lstm. This trains normal block sequences only, reconstructs masked event tokens, and uses normal validation scores for calibration. It truncates long sequences to first/last 64 events and trains on at most 10,000 normal blocks; report these limits.
 
Method: unique BlockId used only for partition and provenance. Type, Label and ID never enter model features; Type absent for all Success and present for all Fail. Vocabulary learned on normal training blocks. 70/15/15 disjoint stratified split; train exclusively on normal; calibration on normal validation scores at preset 1% FPR; test evaluated once. Report anomaly precision/recall/F1, ROC-AUC, AP, confusion and FPR; compare always-normal, latency-only, sequence summaries and timing+sequence. Timing model is retrospective, not early warning. SHAP explains raw Isolation Forest tree path length, not probability. Test scores/predictions and plots are generated from actual output. Random block split is not temporal or external validation.

For the final experiment use --reserve-pilot, ensuring all 50,000 previously inspected pilot blocks are assigned to development/train, with entirely unseen validation and test blocks. Threshold tradeoffs use only validation data (normal FPR targets 1%, 5%, 10%, and max-validation-F1). Test results must not be used to choose a threshold.

For the independent LSTM on the existing locked final partition use:

```powershell
.\.venv_v2\Scripts\python.exe -m pipeline_v2.run_lstm_benchmark --baseline experiments_v2\20261222T175312Z
```
This generates the comparative results without rerunning Isolation Forest or changing the original experiment.

Exact environment: Python 3.12.10, torch 2.16.0+cpu, python-docx 1.2.0. The base requirements file covers the IF/SHAP benchmark. Install the exact CPU torch wheel with `python -m pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu` and `python-docx==1.2.0` from PyPI if regenerating the Word results. The final lock records all resolved packages.

Final verified run: experiments_v2/20261222T175312Z. Results chapter and PR/ROC curves, confusion matrices, verified metrics, LSTM checkpoint and per-block predictions are in its lstm_comparison subdirectory. SHAP outputs, split manifest and fitted forests are in the parent experiment. Rerun the report generator with `.\.venv_v2\Scripts\python.exe -m pipeline_v2.finalize_results --experiment experiments_v2\20261222T175312Z\lstm_comparison`.
