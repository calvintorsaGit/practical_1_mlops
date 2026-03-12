# Results

## Features

- Initial: `trip_distance`, `passenger_count`, `fare_amount`
- Added: `tolls_amount`

## Regression (Better)

| Setup | MAE | RMSE | R2 |
|---|---:|---:|---:|
| Initial features | 2.0655 | 2.8428 | 0.9718 |
| + `tolls_amount` | 1.9586 | 2.6117 | 0.9762 |

Conclusion: regression improved after adding `tolls_amount`.

## Classification (Slightly Worse)

| Setup | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Initial features | 0.7109 | 0.5150 | 0.0948 | 0.1601 |
| + `tolls_amount` | 0.7088 | 0.4953 | 0.0888 | 0.1506 |

Conclusion: classification did not improve.

## Randomness and Leakage Check

1. Use fixed `random_state`. This keeps data split consistent,
	Example from code:
	`train_test_split(X, y, test_size=0.2, random_state=42)`
2. Keep same train/test split for fair comparison.
3. Use cross-validation.
4. Avoid target leakage and future-information features.so 
	Example leakage to avoid: using `total_amount` to predict `total_amount`, or using any column created from the target.

## Production Risk of Added Feature

1. Feature may be missing or delayed.
2. Predictions can become unstable.
3. Training data and production data may not match.
