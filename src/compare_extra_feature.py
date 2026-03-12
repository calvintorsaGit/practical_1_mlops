import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split


DATA_PATH = "green_tripdata_2021-01.parquet"

BASE_FEATURES = ["trip_distance", "passenger_count", "fare_amount"]
EXTRA_FEATURE = "tolls_amount"
REG_TARGET = "total_amount"
CLASS_SOURCE_TARGET = "tip_amount"


def eval_regression(df: pd.DataFrame, features: list[str]) -> tuple[float, float, float]:
    data = df[features + [REG_TARGET]].dropna().copy()
    X = data[features]
    y = data[REG_TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    mae = mean_absolute_error(y_test, preds)
    rmse = mean_squared_error(y_test, preds) ** 0.5
    r2 = r2_score(y_test, preds)
    return mae, rmse, r2


def eval_classification(df: pd.DataFrame, features: list[str]) -> tuple[float, float, float, float]:
    df2 = df.copy()
    df2["is_high_tip"] = (df2[CLASS_SOURCE_TARGET] > 2).astype(int)

    data = df2[features + ["is_high_tip"]].dropna().copy()
    X = data[features]
    y = data["is_high_tip"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds, zero_division=0)
    rec = recall_score(y_test, preds, zero_division=0)
    f1 = f1_score(y_test, preds, zero_division=0)
    return acc, prec, rec, f1


def main() -> None:
    df = pd.read_parquet(DATA_PATH)

    base_reg = eval_regression(df, BASE_FEATURES)
    plus_reg = eval_regression(df, BASE_FEATURES + [EXTRA_FEATURE])

    base_cls = eval_classification(df, BASE_FEATURES)
    plus_cls = eval_classification(df, BASE_FEATURES + [EXTRA_FEATURE])

    print("Regression Metrics (MAE, RMSE, R2)")
    print("Base features:       ", tuple(round(v, 4) for v in base_reg))
    print("With extra feature:  ", tuple(round(v, 4) for v in plus_reg))

    print("\nClassification Metrics (Accuracy, Precision, Recall, F1)")
    print("Base features:       ", tuple(round(v, 4) for v in base_cls))
    print("With extra feature:  ", tuple(round(v, 4) for v in plus_cls))


if __name__ == "__main__":
    main()
