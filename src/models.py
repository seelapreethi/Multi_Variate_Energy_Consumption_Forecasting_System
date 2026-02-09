import torch
import torch.nn as nn
import pytorch_lightning as pl
from xgboost import XGBRegressor


# =========================
# LSTM MODEL (Deep Learning)
# =========================
class LSTMModel(pl.LightningModule):
    def __init__(
        self,
        input_size,
        hidden_size=64,
        num_layers=2,
        lr=1e-3
    ):
        super().__init__()
        self.save_hyperparameters()

        self.lstm = nn.LSTM(
            input_size,
            hidden_size,
            num_layers,
            batch_first=True
        )
        self.fc = nn.Linear(hidden_size, 1)
        self.criterion = nn.MSELoss()

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        return self.fc(out)

    def training_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        loss = self.criterion(y_hat.squeeze(), y)
        self.log("train_loss", loss)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        loss = self.criterion(y_hat.squeeze(), y)
        self.log("val_loss", loss)

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr)


# =========================
# BASELINE MODEL (XGBOOST)
# =========================
def get_xgboost_model(params=None):
    default_params = {
        "n_estimators": 200,
        "learning_rate": 0.05,
        "max_depth": 5,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "objective": "reg:squarederror"
    }
    if params:
        default_params.update(params)

    return XGBRegressor(**default_params)
