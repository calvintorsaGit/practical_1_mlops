# Practical 2 Report: Model and Data Versioning

## Student Information
- Name: [Your Name]
- Course: MLOps Fundamentals
- Practice Session: Practical 2
- GitHub Repository Link: [Paste your repository URL]

## 1. Branch and Versioning Strategy

For this practice, I selected the **regression** workflow and used one branch for all versions.

- Selected branch: `regression-practical-2-v1`
- Version 1 (V1): first version of code, data, and model tracking setup
- Version 2 (V2): data + evaluation changed, model training code unchanged
- Version 3 (V3): model retrained on updated data

Important rule followed:
- Model artifacts and dataset files are tracked with DVC and stored in a local DVC remote (`.dvc-storage`) because Google Drive OAuth access was blocked.
- Model/data files are not committed directly into Git history.

## 2. Environment and Dependency Update

### 2.1 Install DVC

```powershell
.\.venv\Scripts\Activate.ps1
pip install dvc dvc-gdrive
```

### 2.2 Update Requirements

Add newly installed dependencies to `requirements.txt`.

Example:
- dvc
- dvc-gdrive

### 2.3 Configure DVC Remote (Local Fallback)

```powershell
dvc init
dvc remote add -d -f storage .dvc-storage
dvc remote list
```

Note: local remote was used as fallback because Google Drive OAuth access was blocked.

## 3. Version 1 (V1): Baseline

### 3.1 What is included
- Existing regression code from previous practice
- Existing baseline data split
- Existing trained regression model

### 3.2 DVC Tracking

Track data and model with DVC so they are stored in remote and not directly in Git.

```powershell
dvc add green_tripdata_2021-01.parquet
dvc add models\regression_model.pkl
git add green_tripdata_2021-01.parquet.dvc models\regression_model.pkl.dvc .gitignore .dvc\config requirements.txt
git commit -m "V1: baseline regression code/data/model with DVC tracking"
dvc push
git push
```

## 4. Version 2 (V2): New Data + Re-evaluation

### 4.1 Data Update
- Download new parquet data from course link.
- Run V2 merge + evaluation script (keeps model unchanged):

```powershell
.\.venv\Scripts\python.exe src\evaluate_v2.py --new-data green_tripdata_2021-02.parquet
```

- The script reads baseline data (`green_tripdata_2021-01.parquet`) and new data.
- In this run, the new file used was `green_tripdata_2021-02.parquet`.
- It merges both datasets and recreates train/test split with `random_state=42`.
- It saves merged data as `green_tripdata_2021-01_02.parquet` for V2/V3.

### 4.2 Constraints for V2
- Keep model training code unchanged.
- Keep trained model (from V1) unchanged.
- Change only data and evaluation logic.

### 4.3 Evaluation of Existing V1 Model on New Test Set

Report metrics here (example for regression):

| Metric | V1 Test (old split) | V2 Test (new split) |
|---|---:|---:|
| MAE | 2.0655 | 2.1044 |
| RMSE | 2.8428 | 2.9471 |
| R2 | 0.9718 | 0.9668 |

### 4.4 Result Explanation (What is happening)

Write your explanation using evidence from the metrics:
- If error increased and R2 decreased, likely the new data distribution differs from the original training distribution.
- If metrics improved, likely the new test set is easier or more aligned with the original training distribution.
- If changes are small, model generalization may be stable under the new split.

Add your final interpretation:
- Errors increased slightly and R2 dropped slightly after adding the new month.
- This indicates small distribution shift between the original and expanded dataset.
- The V1 model still generalizes well because performance degradation is limited.

### 4.5 DVC + Git for V2

```powershell
dvc add green_tripdata_2021-01_02.parquet
git add green_tripdata_2021-01_02.parquet.dvc src\evaluate_v2.py
# If evaluation code is in another file, add it too
git commit -m "V2: updated data and evaluation, model unchanged"
dvc push
git push
```

## 5. Version 3 (V3): Retrain Model on Updated Data

### 5.1 Scope for V3
- Data remains same as V2.
- Retrain regression model on updated training split.
- Save new model artifact as version 3.

Training command used for V3:

```powershell
.\.venv\Scripts\python.exe src\train_regression.py --data-path green_tripdata_2021-01_02.parquet
```

### 5.2 Training + Evaluation

Run training script and evaluate on the V2/V3 test set.

Report metrics:

| Metric | V2 (old model on new data) | V3 (retrained model) |
|---|---:|---:|
| MAE | [value] | [value] |
| RMSE | [value] | [value] |
| R2 | [value] | [value] |

Interpretation:
- [Explain whether retraining improved performance and why]

### 5.3 DVC + Git for V3

```powershell
dvc add models\regression_model.pkl
git add models\regression_model.pkl.dvc src\train_regression.py
git commit -m "V3: retrained regression model on updated data"
dvc push
git push
```

## 6. Production Monitoring Plan (Assume V3 is Deployed)

### 6.1 Data-related metric
- Example: Population Stability Index (PSI) on key input features.
- Why: detects data drift between training distribution and live production data.
- Threshold example: PSI > 0.2 triggers investigation.

### 6.2 Model-performance metric
- Example: RMSE (or MAE) on delayed ground-truth labels.
- Why: tracks prediction quality over time in production.
- Threshold example: RMSE degrades by >15% relative to V3 validation baseline.

### 6.3 System metric
- Example: P95 inference latency.
- Why: ensures prediction service still meets SLA.
- Threshold example: P95 latency > 300 ms for sustained period.

### 6.4 Retrain vs Rollback Decision
- Retrain when:
  - Data drift is present and enough fresh labeled data is available.
  - Performance degrades gradually, and retraining is expected to recover quality.
- Roll back when:
  - There is sudden severe performance drop after deployment.
  - System reliability issues appear (timeouts, errors, resource spikes).
  - A previous model version has proven stable and safer performance.

## 7. Reproducibility Commands (Summary)

```powershell
# Activate environment
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt

# Run project scripts
.\.venv\Scripts\python.exe src\eda.py
.\.venv\Scripts\python.exe src\train_regression.py

# DVC workflow
dvc remote list
dvc pull
dvc repro   # if dvc.yaml pipeline is added later
dvc push
```

## 8. Submission Checklist

- Report includes all requested sections and explanations.
- Code is included in the zip file.
- Report includes GitHub repository link.
- Data/model are tracked by DVC and stored in local remote `.dvc-storage`, not directly in Git.
- Commits clearly show V1, V2, V3 progression.

## 9. TA Reproduction Steps (Local DVC Remote)

If local remote is used, include both the repository and `.dvc-storage` folder in the submission zip.

```powershell
# 1) Extract zip and open project root
# 2) Activate environment
.\.venv\Scripts\Activate.ps1

# 3) Confirm remote and pull artifacts
dvc remote list
dvc pull

# 4) Run scripts
.\.venv\Scripts\python.exe src\eda.py
.\.venv\Scripts\python.exe src\train_regression.py
```

---

### Notes for Instructor
This report follows the required progression:
- V1: baseline code/data/model setup
- V2: changed data + evaluation only
- V3: same data, updated trained model
