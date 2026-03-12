## Setup

```powershell
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run All Files 

```powershell
.\venv\Scripts\Activate.ps1
.\venv\Scripts\python.exe src/eda.py
.\venv\Scripts\python.exe src/train_regression.py
.\venv\Scripts\python.exe src/train_classification.py
.\venv\Scripts\python.exe src/compare_extra_feature.py
```

## Output

- EDA plots: `plots/`
- Regression model: `models/regression_model.pkl`
- Classification model: `models/classification_model.pkl`
- Metrics: shown in terminal

## Files

- `src/eda.py`: basic EDA and plots
- `src/train_regression.py`: train and save regression model
- `src/train_classification.py`: train and save classification model
- `src/compare_extra_feature.py`: compare metrics after adding one feature

