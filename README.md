# Facial video analysis demo

A student demo that predicts AVDD-TCMI dataset labels from facial action-unit measurements. The supported model is a gradient-boosted tree classifier. Its scores are experimental outputs, not validated personal probabilities of depression.

## Frontend setup on another computer

Pull `main`, use Python 3.12, and run:

```sh
python3.12 -m venv .venv-research
source .venv-research/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-frontend.txt
python -m unittest discover -s tests -v
```

Use `python3` for the first command if it already points to Python 3.12. On Ubuntu, install the matching `python3.12-venv` package if environment creation fails. On Apple Silicon, use a native arm64 Python installation.

The repository includes everything needed for model inference after OpenFace extracts a CSV:

- `models/gradient_boosting/gradient_boosting.joblib`: trained model, fitted median imputer, ordered 68-feature list, positive label, and saved decision threshold.
- `models/gradient_boosting/metadata.json`: artifact SHA-256, training settings, feature order, and exact dependency versions.
- `src/dataset.py`: the existing `summarize_visual(csv_path)` feature extractor.
- `requirements.txt`: pinned dependencies matching the saved model environment.
- `requirements-frontend.txt`: those dependencies plus Streamlit.

No dataset download, model training, virtual-environment copy, or separate model transfer is needed to build the frontend. OpenFace and its model files must be installed locally; the frontend plan preserves the verified Mac installation details from the teammate's commit.

Follow [FRONTEND_PLAN.md](docs/FRONTEND_PLAN.md), or give [FRONTEND_AGENT_BRIEF.md](docs/FRONTEND_AGENT_BRIEF.md) to the frontend agent. The remaining app work is upload, OpenFace invocation, prediction, and result display. `app.py` has not been implemented here. Once it exists, launch with `python -m streamlit run app.py`.

## Prediction interface

After OpenFace creates a CSV, use the trusted model included in this repository:

```python
from pathlib import Path
import joblib
import pandas as pd
from src.dataset import summarize_visual

# In root-level app.py, resolve relative to the app, not the shell directory.
root = Path(__file__).resolve().parent
artifact = joblib.load(root / "models/gradient_boosting/gradient_boosting.joblib")
features, quality = summarize_visual(csv_path)
if features is None or quality["successful_frames"] < 2:
    raise ValueError(quality["reason"] or "Not enough successfully tracked frames")
inputs = pd.DataFrame([features])[artifact["feature_columns"]]
score = float(artifact["pipeline"].predict_proba(inputs)[0, 1])
prediction = int(score >= artifact["threshold"])
```

Retain quality warnings in the app. Always use the artifact's threshold (currently `0.4261320515198112`); the classifier's default `predict()` cutoff is different. Never fit preprocessing or train a model from an upload. Load only trusted joblib files; uploads must be videos, not model artifacts.

## Results

The selected model scored **70.27% accuracy** and **67.07% balanced accuracy** on 185 test participants. It correctly classified 106 negative-labeled and 24 positive-labeled participants, with 40 false positives and 15 false negatives. The test set was inspected during earlier experiments, so the final selection is exploratory.

See [the model report](reports/gradient_boosting_results.md). Aggregate validation/test metrics and candidate comparisons are included under `results/gradient_boosting/`. Participant-level data and predictions remain local and are not needed for the frontend.

## Training and evaluation (optional; requires the dataset)

```sh
python src/download_data.py
python src/inspect_data.py
python src/split_data.py
python src/dataset.py
python src/train.py
```

Training uses the fixed participant splits: 861 train, 184 validation, 185 test. Each recording becomes 68 features: mean, population standard deviation, median, and IQR for 17 AU intensities, using successfully tracked frames. The imputer is fitted only on training participants. Three tree sizes are compared by validation average precision; the threshold is selected using validation balanced accuracy. Test data is used only after these settings are saved.

The committed metadata records input hashes; training and evaluation reject files that differ from the original processed data. Keep the same splits and feature extraction settings. Training overwrites the selected artifact, so it is unnecessary for frontend setup.

To reproduce evaluation of the saved artifact without fitting:

```sh
python src/test_model.py
```

`src/evaluate.py` also accepts an existing predictions CSV and an explicitly supplied frozen threshold. The synthetic tests and packaged-artifact smoke test work without the dataset:

```sh
python -m unittest discover -s tests -v
```

## Repository layout

```text
src/download_data.py     Download and extract visual/label CSVs
src/inspect_data.py      Build the participant manifest
src/split_data.py        Preserve fixed participant assignments
src/dataset.py           Extract AU summary features and validate split tables
src/train.py             Train and evaluate gradient-boosted trees
src/test_model.py        Evaluate the saved model without fitting
src/evaluate.py          Binary metrics and threshold selection
models/gradient_boosting/ Committed model and metadata
results/gradient_boosting/ Aggregate results; individual predictions ignored
```
