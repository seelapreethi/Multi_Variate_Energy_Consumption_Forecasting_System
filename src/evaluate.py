import pandas as pd
import numpy as np
import torch
import json
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error

from src.models import LSTMModel
from xgboost import XGBRegressor

DATA_PATH = "data/processed/features.csv"
TARGET = "Global_active_power"
SEQ_LEN = 24


def create_sequences(data, target, seq_len):
    X, y = [], []
    for i in range(len(data) - seq_len):
        X.append(data.iloc[i:i + seq_len].values)
        y.append(data.iloc[i + seq_len][target])
    return np.array(X), np.array(y)


def main():
    df = pd.read_csv(DATA_PATH, index_col=0)

    # Test split (last 15%)
    test_df = df[int(len(df) * 0.85):]

    X_test, y_test = create_sequences(test_df, TARGET, SEQ_LEN)

    # =====================
    # LSTM PREDICTION
    # =====================
    lstm = LSTMModel(input_size=X_test.shape[2])
    lstm.load_state_dict(torch.load("results/lstm_model.pt", map_location="cpu"))
    lstm.eval()

    with torch.no_grad():
        lstm_preds = lstm(torch.tensor(X_test).float()).squeeze().numpy()

    # =====================
    # XGBOOST PREDICTION
    # =====================
    xgb = XGBRegressor()
    xgb.load_model("results/xgboost_model.json")

    xgb_preds = xgb.predict(
        test_df.drop(TARGET, axis=1).iloc[SEQ_LEN:]
    )

    # =====================
    # METRICS
    # =====================
    metrics = {
        "lstm_rmse": float(np.sqrt(mean_squared_error(y_test, lstm_preds))),
        "xgb_rmse": float(np.sqrt(mean_squared_error(y_test, xgb_preds))),
        "lstm_mae": float(mean_absolute_error(y_test, lstm_preds)),
        "xgb_mae": float(mean_absolute_error(y_test, xgb_preds)),
    }

    with open("results/metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    # =====================
    # SAVE FORECASTS
    # =====================
    forecasts = pd.DataFrame({
        "actual": y_test,
        "lstm_forecast": lstm_preds,
        "xgb_forecast": xgb_preds
    })

    forecasts.to_csv("results/forecasts.csv", index=False)

    # =====================
    # VISUALIZATION
    # =====================
    plt.figure(figsize=(12, 6))
    plt.plot(y_test[:200], label="Actual")
    plt.plot(lstm_preds[:200], label="LSTM")
    plt.plot(xgb_preds[:200], label="XGBoost")
    plt.legend()
    plt.title("Forecast Comparison")
    plt.tight_layout()
    plt.savefig("results/forecast_visualization.png")
    plt.close()

    print("Evaluation completed successfully.")


if __name__ == "__main__":
    main()
