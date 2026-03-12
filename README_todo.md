# Practical 1 (Simple Guide)

## 1. Setup

```powershell
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 2. Load Data

```python
import pandas as pd

df = pd.read_parquet("green_tripdata_2021-01.parquet")
```

## 3. Do EDA

- Check shape, missing values, data types
- Make simple plots (histogram, correlation heatmap)
- Save plots for report

## 4. Train 2 Models

- Regression model (target = continuous value)
- Classification model (target = class label)
- Use only 2, 3, or 4 features

## 5. Evaluate Models

Regression metrics:
- MAE
- RMSE
- R2

Classification metrics:
- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix

Explain in report what the metrics mean.

## 6. Save Models

- Save regression model in `models/regression_model.pkl`
- Save classification model in `models/classification_model.pkl`

## 7. Use Separate Branches

```powershell
git checkout -b regression-model
# add regression code, commit, push

git checkout main
git checkout -b classification-model
# add classification code, commit, push
```

## 8. Add One More Feature

- Add 1 new feature to initial feature set
- Retrain both models
- Compare old vs new metrics

In report, explain:
- How you avoided randomness/data leakage (fixed seed, cross-validation, no target leakage)
- Risk if this feature is not reliable in production (missing values, unstable prediction, pipeline failure)

## 9. Submission

Zip file should include:
- Code
- Report (PDF)
- README

Report must include:
- EDA results/plots
- 2 model results
- Metric explanations
- Feature addition comparison
- GitHub repo link

## 10. Explain All Files (Simple)

- `README.md`
	Project guide and assignment steps.

- `requirements.txt`
	Python packages needed to run this project.

- `green_tripdata_2021-01.parquet`
	Main dataset file used for EDA and model training.

- `.gitignore`
	Files/folders Git should not track (like `venv/`, `models/`, cache files).

- `src/eda.py`
	Runs basic data analysis and saves plots in `plots/`.

- `src/train_regression.py`
	Trains regression model (`LinearRegression`) and saves:
	`models/regression_model.pkl`

- `src/train_classification.py`
	Trains classification model (`LogisticRegression`) and saves:
	`models/classification_model.pkl`

- `src/compare_extra_feature.py`
	Compares model performance before and after adding one extra feature.

- `plots/`
	Contains generated EDA images (histograms, correlation heatmap).

- `models/`
	Contains saved trained model files (`.pkl`).

- `venv/` or `.venv/`
	Local Python virtual environment.

## 11. Run All Files (Simplest Way)

Open PowerShell in project folder, then run:

```powershell
.\venv\Scripts\Activate.ps1
.\venv\Scripts\python.exe src/eda.py
.\venv\Scripts\python.exe src/train_regression.py
.\venv\Scripts\python.exe src/train_classification.py
.\venv\Scripts\python.exe src/compare_extra_feature.py
```

What you get:
- EDA plots in `plots/`
- Saved models in `models/`
- Metrics printed in terminal
