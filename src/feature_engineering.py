import pandas as pd
import os

INPUT_PATH = "data/processed/processed_hourly.csv"
OUTPUT_PATH = "data/processed/features.csv"


def load_data():
    print("Loading processed data...")
    df = pd.read_csv(INPUT_PATH, parse_dates=["datetime"], index_col="datetime")
    return df


def add_calendar_features(df):
    print("Adding calendar features...")
    df["hour"] = df.index.hour
    df["day_of_week"] = df.index.dayofweek
    df["month"] = df.index.month
    return df


def add_lag_features(df, target="Global_active_power", lags=[1, 24, 168]):
    print("Adding lag features...")
    for lag in lags:
        df[f"{target}_lag_{lag}"] = df[target].shift(lag)
    return df


def add_rolling_features(df, target="Global_active_power", windows=[24, 168]):
    print("Adding rolling statistics...")
    for window in windows:
        df[f"{target}_roll_mean_{window}"] = df[target].rolling(window).mean()
        df[f"{target}_roll_std_{window}"] = df[target].rolling(window).std()
    return df


def clean_data(df):
    print("Dropping NaN values after feature creation...")
    return df.dropna()


def save_features(df):
    df.to_csv(OUTPUT_PATH)
    print(f"Feature dataset saved to {OUTPUT_PATH}")


def main():
    df = load_data()
    df = add_calendar_features(df)
    df = add_lag_features(df)
    df = add_rolling_features(df)
    df = clean_data(df)
    save_features(df)


if __name__ == "__main__":
    main()
