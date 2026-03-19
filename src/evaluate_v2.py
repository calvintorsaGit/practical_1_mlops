import argparse
import pickle

import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


FEATURES = ["trip_distance", "passenger_count", "fare_amount"]
TARGET = "total_amount"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate V1 model on merged old+new data split for V2."
    )
    parser.add_argument(
        "--old-data",
        default="green_tripdata_2021-01.parquet",
        help="Path to baseline parquet file.",
    )
    parser.add_argument(
        "--new-data",
        required=True,
        help="Path to newly downloaded parquet file.",
    )
    parser.add_argument(
        "--model-path",
        default="models/regression_model.pkl",
        help="Path to the existing trained regression model (V1).",
    )
    parser.add_argument(
        "--merged-output",
        default="green_tripdata_2021-01_02.parquet",
        help="Path to save merged parquet for V2/V3.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    df_old = pd.read_parquet(args.old_data)
    df_new = pd.read_parquet(args.new_data)
    df_all = pd.concat([df_old, df_new], ignore_index=True)

    cols_needed = FEATURES + [TARGET]
    data = df_all[cols_needed].dropna().copy()

    X = data[FEATURES]
    y = data[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    data.to_parquet(args.merged_output, index=False)
    print(f"Merged dataset saved: {args.merged_output}")
    print(f"Merged rows: {len(data)}")
    print(f"Train size: {len(X_train)} | Test size: {len(X_test)}")

    with open(args.model_path, "rb") as f:
        model = pickle.load(f)

    preds = model.predict(X_test)

    mae = mean_absolute_error(y_test, preds)
    rmse = mean_squared_error(y_test, preds) ** 0.5
    r2 = r2_score(y_test, preds)

    print("\nV2 Evaluation (V1 model on new split)")
    print(f"MAE:  {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2:   {r2:.4f}")


if __name__ == "__main__":
    main()
