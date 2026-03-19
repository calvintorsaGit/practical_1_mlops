import argparse
import os
import pickle

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


DATA_PATH = "green_tripdata_2021-01.parquet"
MODEL_PATH = "models/regression_model.pkl"

# Keep it simple: 3 initial features.
FEATURES = ["trip_distance", "passenger_count", "fare_amount"]
TARGET = "total_amount"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train regression model.")
    parser.add_argument(
        "--data-path",
        default=DATA_PATH,
        help="Path to parquet dataset used for training.",
    )
    parser.add_argument(
        "--model-path",
        default=MODEL_PATH,
        help="Path where trained model will be saved.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    df = pd.read_parquet(args.data_path)

    cols_needed = FEATURES + [TARGET]
    data = df[cols_needed].dropna().copy()

    X = data[FEATURES]
    y = data[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    mae = mean_absolute_error(y_test, preds)
    rmse = mean_squared_error(y_test, preds) ** 0.5
    r2 = r2_score(y_test, preds)

    print("Regression Evaluation")
    print(f"MAE:  {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2:   {r2:.4f}")

    os.makedirs("models", exist_ok=True)
    with open(args.model_path, "wb") as f:
        pickle.dump(model, f)

    print(f"Model saved: {args.model_path}")


if __name__ == "__main__":
    main()
