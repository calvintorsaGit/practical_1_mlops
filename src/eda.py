import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


DATA_PATH = "green_tripdata_2021-01.parquet"
PLOTS_DIR = "plots"


def main() -> None:
    df = pd.read_parquet(DATA_PATH)

    print("Shape:", df.shape)
    print("\nData types:\n", df.dtypes)
    print("\nMissing values:\n", df.isna().sum().sort_values(ascending=False).head(10))

    os.makedirs(PLOTS_DIR, exist_ok=True)

    # Simple numeric histograms.
    numeric_cols = ["trip_distance", "fare_amount", "tip_amount", "total_amount", "passenger_count"]
    existing_numeric_cols = [c for c in numeric_cols if c in df.columns]

    for col in existing_numeric_cols:
        plt.figure(figsize=(6, 4))
        sns.histplot(df[col].dropna(), bins=40, kde=False)
        plt.title(f"Distribution of {col}")
        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, f"hist_{col}.png"))
        plt.close()

    # Correlation heatmap using selected numeric columns.
    if existing_numeric_cols:
        corr = df[existing_numeric_cols].corr(numeric_only=True)
        plt.figure(figsize=(8, 6))
        sns.heatmap(corr, annot=True, cmap="Blues", fmt=".2f")
        plt.title("Correlation Heatmap")
        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, "correlation_heatmap.png"))
        plt.close()

    print(f"\nEDA done. Plots saved in '{PLOTS_DIR}/'.")


if __name__ == "__main__":
    main()
