import os
import warnings
import pandas as pd
import numpy as np
import torch
import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.data import GroupNormalizer
from pytorch_forecasting.metrics import QuantileLoss

warnings.filterwarnings("ignore")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..'))

INPUT_FILE = os.path.join(PROJECT_ROOT, 'Data_Preprocessing', 'driver_race_tft.csv')
MODEL_DIR = SCRIPT_DIR
LOG_DIR = os.path.join(SCRIPT_DIR, 'logs')

def train_tft() -> None:
    """Trains a Temporal Fusion Transformer model on PyTorch Lightning."""
    print("Loading data...")
    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(f"{INPUT_FILE} not found.")
    
    data = pd.read_csv(INPUT_FILE)

    data['time_idx'] = data['time_idx'].astype(int)
    data['series_id'] = data['series_id'].astype(str)
    data['finish_position'] = data['finish_position'].astype(float)
    data['dnf_flag'] = data['dnf_flag'].astype(str)
    data['rainfall_flag'] = data['rainfall_flag'].astype(str)
    data['finish_position'] = data['finish_position'].fillna(20.0)

    max_prediction_length = 1
    max_encoder_length = 10
    training_cutoff = data["time_idx"].max() - max_prediction_length

    print("Creating TimeSeriesDataSet...")
    training = TimeSeriesDataSet(
        data[lambda x: x.time_idx <= training_cutoff],
        time_idx="time_idx",
        target="finish_position",
        group_ids=["series_id"],
        min_encoder_length=1,
        max_encoder_length=max_encoder_length,
        min_prediction_length=1,
        max_prediction_length=max_prediction_length,
        static_categoricals=["Driver", "Team"],
        time_varying_known_reals=["grid_position", "Round", "Season"],
        time_varying_unknown_reals=[
            "finish_position", "avg_lap_time", "best_lap_time",
            "pit_count", "avg_tyre_life"
        ],
        time_varying_unknown_categoricals=["dnf_flag", "rainfall_flag"],
        target_normalizer=GroupNormalizer(groups=["series_id"], transformation="softplus"),
        add_relative_time_idx=True,
        add_target_scales=True,
        add_encoder_length=True,
    )

    validation = TimeSeriesDataSet.from_dataset(training, data, predict=True, stop_randomization=True)

    batch_size = 32
    train_dataloader = training.to_dataloader(train=True, batch_size=batch_size, num_workers=0)
    val_dataloader = validation.to_dataloader(train=False, batch_size=batch_size * 10, num_workers=0)

    print("Initializing TFT model...")
    tft = TemporalFusionTransformer.from_dataset(
        training, learning_rate=0.03, hidden_size=16, attention_head_size=1,
        dropout=0.1, hidden_continuous_size=8, output_size=7, loss=QuantileLoss(),
        log_interval=10, reduce_on_plateau_patience=4,
    )
    print(f"Number of parameters in network: {tft.size()/1e3:.1f}k")

    early_stop = EarlyStopping(monitor="val_loss", patience=10, mode="min")
    lr_logger = LearningRateMonitor()
    logger = TensorBoardLogger(LOG_DIR)

    checkpoint_callback = ModelCheckpoint(
        dirpath=MODEL_DIR,
        filename="best-model",
        save_top_k=1,
        monitor="val_loss",
        mode="min"
    )

    trainer = pl.Trainer(
        max_epochs=50,
        accelerator="auto",
        enable_model_summary=True,
        gradient_clip_val=0.1,
        callbacks=[early_stop, lr_logger, checkpoint_callback],
        logger=logger,
    )

    print("Starting training...")
    trainer.fit(tft, train_dataloaders=train_dataloader, val_dataloaders=val_dataloader)

    best_model_path = checkpoint_callback.best_model_path
    print(f"Best model saved at: {best_model_path}")

    # ---- FIXED MODEL LOADING ----
    best_tft = TemporalFusionTransformer.load_from_checkpoint(best_model_path, weights_only=False)

    actuals = torch.cat([y for x, (y, weight) in iter(val_dataloader)])
    predictions = best_tft.predict(val_dataloader)

    mae = (actuals - predictions).abs().mean()
    print(f"Validation MAE: {mae.item():.4f}")

if __name__ == "__main__":
    train_tft()
