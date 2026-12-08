# Facial video analysis tool

A machine learning project that predicts indicators of depression.

## Pipeline

1. **Facial Feature Extraction:** [OpenFace](https://github.com/TadasBaltrusaitis/OpenFace) processes raw video recorded by the user into frame-by-frame facial marker data.
2. **Aggregation & Quality Filtering:** `src/dataset.py` (`summarize_visual`) aggregates successfully tracked frames into 68 different participant level features - the mean, standard deviation, median, and IQR for 17 different AU intensities.
3. **Inference:** A packaged scikit-learn pipeline (`models/gradient_boosting/gradient_boosting.joblib`) applies median imputation and scores the participant using a tuned decision threshold (`0.426`)

## Project Structure
```
src/
├── download_data.py      # Download and extract visual/label CSVs
├── inspect_data.py       # Build the participant manifest
├── split_data.py         # Preserve fixed participant splits
├── dataset.py            # Extract 68 AU summary features & quality checks
├── train.py              # Train and select gradient-boosted trees
├── test_model.py         # Evaluate the saved artifact without refitting
└── evaluate.py           # Binary metrics and threshold selection
```
## Tech Stack
Python, scikit-learn, OpenFace, pandas, joblib

## Project Demo and Presentation
Demo Video: [Video](https://drive.google.com/file/d/1iO-s_D2muyli5KUmxbPRH1SV6CebYz7P/view?usp=sharing)

Presentation: [Presentation](https://docs.google.com/presentation/d/1-irAuvHfYzUQXHteivnCj917I4S7v_5j0rfUEN7aOGI/edit)
