import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import os

RAW_DATA_PATH = "data/raw/household_power_consumption.txt"
PROCESSED_DATA_PATH = "data/processed/processed_hourly.csv"


def load_data():
    print("Loading raw dataset...")
    df = pd.read_csv(
        RAW_DATA_PATH,
        sep=";",
        parse_dates={"datetime": ["Date", "Time"]},
        infer_datetime_format=True,
        na_values=["?"],
        low_memory=False
    )
    df.set_index("datetime", inplace=True)
    return df


def handle_missing_values(df):
    print("Handling missing values...")
    return df.interpolate(method="time").ffill().bfill()


def resample_hourly(df):
    print("Resampling to hourly frequency...")
    return df.resample("H").mean()


def normalize_data(df):
    print("Normalizing features...")
    scaler = StandardScaler()
    scaled_values = scaler.fit_transform(df)
    df_scaled = pd.DataFrame(
        scaled_values,
        columns=df.columns,
        index=df.index
    )
    return df_scaled


def save_processed_data(df):
    os.makedirs("data/processed", exist_ok=True)
    df.to_csv(PROCESSED_DATA_PATH)
    print(f"Processed data saved to {PROCESSED_DATA_PATH}")


def main():
    df = load_data()
    df = handle_missing_values(df)
    df = resample_hourly(df)
    df = normalize_data(df)
    save_processed_data(df)


if __name__ == "__main__":
    main()
