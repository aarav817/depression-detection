# Gradient-boosted model results

The model used 861 training participants, 184 validation participants, and 185 test participants. Each recording is represented by 68 summary features from 17 facial action-unit intensities. Median imputation was fitted on training participants only.

## Configuration and selection

`HistGradientBoostingClassifier` used 200 boosting iterations, learning rate 0.05, balanced class weights, minimum 20 samples per leaf, L2 regularization 1.0, seed 42, and no early stopping. Candidate maximum leaf counts were 7, 15, and 31; their validation average precision scores were 0.4497, 0.4139, and 0.3824 respectively.

The seven-leaf candidate was selected on validation average precision. Its threshold, 0.4261320515198112, was selected on validation balanced accuracy. Model settings and threshold were saved before scoring the test group. The test group had already been inspected during earlier model experiments, so final model selection remains exploratory. There was no test-based threshold adjustment.

## Test results

| Metric | Value |
| --- | ---: |
| Accuracy | 70.27% |
| Balanced accuracy | 67.07% |
| Precision | 37.50% |
| Recall | 61.54% |
| Specificity | 72.60% |
| F1 | 0.4660 |
| Average precision | 0.4628 |
| ROC-AUC | 0.7150 |

| Actual dataset label | Predicted 0 | Predicted 1 |
| --- | ---: | ---: |
| 0 | 106 | 40 |
| 1 | 15 | 24 |

The model found 24 of 39 positive-labeled participants and missed 15. It incorrectly flagged 40 of 146 negative-labeled participants. These point estimates have no confidence intervals or significance tests. They do not validate new webcam videos or personal probabilities of depression.

## Reproducibility and frontend handoff

The model and fitted imputer are committed at `models/gradient_boosting/gradient_boosting.joblib`. The artifact also stores its ordered feature list, positive label, threshold, and selected parameters. The accompanying `metadata.json` records the file checksum, training inputs' checksums, dependency versions, and training configuration. Requirements pin the model's runtime dependencies for installation on another device.

Aggregate results are committed under `results/gradient_boosting/`. Participant-level predictions and the training dataset remain ignored; neither is needed for frontend inference. The model has no custom Python estimator classes, so it loads using the pinned scikit-learn dependencies and joblib.

Run `python src/train.py` to reproduce training with the original local processed dataset. Run `python src/test_model.py` to evaluate the saved model without fitting. Frontend setup needs neither command: run the automated tests to verify the included artifact loads, then follow `docs/FRONTEND_PLAN.md` for OpenFace and Streamlit integration.
