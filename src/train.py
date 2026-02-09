import os
import logging
import pandas as pd
import numpy as np
import torch

from torch.utils.data import DataLoader, TensorDataset
import pytorch_lightning as pl
from pytorch_lightning.loggers import WandbLogger

import wandb
import optuna

from src.models import LSTMModel, get_xgboost_model


# =========================
# DIRECTORY SETUP
# =========================
os.makedirs("logs", exist_ok=True)
os.makedirs("results", exist_ok=True)


# =========================
# LOGGING SETUP
# =========================
logging.basicConfig(
    filename="logs/training.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logging.info("Training pipeline started")


# =========================
# CONSTANTS
# =========================
DATA_PATH = "data/processed/features.csv"
TARGET = "Global_active_power"
SEQ_LEN = 24
BATCH_SIZE = 32


# =========================
# DATA PREPARATION
# =========================
def create_sequences(data, target, seq_len):
    X, y = [], []
    for i in range(len(data) - seq_len):
        X.append(data.iloc[i:i + seq_len].values)
        y.append(data.iloc[i + seq_len][target])
    return np.array(X), np.array(y)


def walk_forward_split(df, train_size=0.7, val_size=0.15):
    n = len(df)
    train_end = int(n * train_size)
    val_end = int(n * (train_size + val_size))
    return df[:train_end], df[train_end:val_end], df[val_end:]


# =========================
# OPTUNA OBJECTIVE (OPTIONAL)
# =========================
def objective(trial):
    hidden_size = trial.suggest_int("hidden_size", 32, 128)
    lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)

    df = pd.read_csv(DATA_PATH, index_col=0)
    train_df, val_df, _ = walk_forward_split(df)

    X_train, y_train = create_sequences(train_df, TARGET, SEQ_LEN)
    X_val, y_val = create_sequences(val_df, TARGET, SEQ_LEN)

    train_loader = DataLoader(
        TensorDataset(
            torch.tensor(X_train).float(),
            torch.tensor(y_train).float()
        ),
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_loader = DataLoader(
        TensorDataset(
            torch.tensor(X_val).float(),
            torch.tensor(y_val).float()
        ),
        batch_size=BATCH_SIZE
    )

    model = LSTMModel(
        input_size=X_train.shape[2],
        hidden_size=hidden_size,
        lr=lr
    )

    trainer = pl.Trainer(
        max_epochs=5,
        enable_progress_bar=False,
        logger=False
    )

    trainer.fit(model, train_loader, val_loader)

    val_loss = trainer.callback_metrics.get("val_loss")
    return val_loss.item() if val_loss is not None else float("inf")


# =========================
# MAIN TRAINING PIPELINE
# =========================
def main():
    logging.info("Loading dataset")

    df = pd.read_csv(DATA_PATH, index_col=0)
    train_df, val_df, test_df = walk_forward_split(df)

    # -------- LSTM DATA --------
    X_train, y_train = create_sequences(train_df, TARGET, SEQ_LEN)
    X_val, y_val = create_sequences(val_df, TARGET, SEQ_LEN)

    train_loader = DataLoader(
        TensorDataset(
            torch.tensor(X_train).float(),
            torch.tensor(y_train).float()
        ),
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_loader = DataLoader(
        TensorDataset(
            torch.tensor(X_val).float(),
            torch.tensor(y_val).float()
        ),
        batch_size=BATCH_SIZE
    )

    # -------- WANDB LOGGER --------
    wandb_logger = WandbLogger(project="time-series-forecasting")

    # -------- LSTM TRAINING --------
    logging.info("Starting LSTM training")

    model = LSTMModel(input_size=X_train.shape[2])

    trainer = pl.Trainer(
        max_epochs=10,
        logger=wandb_logger,
        log_every_n_steps=10
    )

    trainer.fit(model, train_loader, val_loader)

    torch.save(model.state_dict(), "results/lstm_model.pt")
    logging.info("LSTM model saved")

    # -------- XGBOOST BASELINE --------
    logging.info("Training XGBoost baseline")

    xgb = get_xgboost_model()
    xgb.fit(train_df.drop(TARGET, axis=1), train_df[TARGET])
    xgb.save_model("results/xgboost_model.json")

    logging.info("XGBoost model saved")

    wandb.finish()
    logging.info("Training pipeline completed successfully")


# =========================
# ENTRY POINT
# =========================
if __name__ == "__main__":
    main()
