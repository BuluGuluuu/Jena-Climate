import math
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset

DATA_PATH = Path("data/jena_climate_2009_2016.csv")
SEQ_LENGTH = 30
HORIZON = 24
BATCH_SIZE = 64
EPOCHS = 5
LEARNING_RATE = 1e-3


def synthesize_dataset(path: Path, rows: int = 24 * 180) -> None:
    """Create a small synthetic dataset when the real one is unavailable."""
    rng = np.random.default_rng(42)
    hours = pd.date_range("2015-01-01", periods=rows, freq="H")
    # Temperature follows a seasonal and daily pattern with noise
    annual = 10 + 10 * np.sin(2 * np.pi * hours.dayofyear / 365)
    daily = 5 * np.sin(2 * np.pi * hours.hour / 24)
    temperature = annual + daily + rng.normal(scale=0.6, size=len(hours))

    pressure = 1013 + rng.normal(scale=4, size=len(hours))
    rh = np.clip(60 + 20 * np.sin(2 * np.pi * hours.hour / 24 + 0.5) + rng.normal(scale=5, size=len(hours)), 0, 100)
    wind_speed = np.abs(rng.normal(loc=4, scale=1.2, size=len(hours)))
    wind_max = wind_speed + np.abs(rng.normal(scale=0.5, size=len(hours)))
    wind_dir = rng.uniform(0, 360, size=len(hours))

    df = pd.DataFrame(
        {
            "Date Time": hours,
            "p (mbar)": pressure,
            "T (degC)": temperature,
            "Tpot (K)": temperature + 273.15,
            "Tdew (degC)": temperature - 2,
            "rh (%)": rh,
            "VPmax (mbar)": 6 + temperature * 0.1,
            "VPact (mbar)": 5 + temperature * 0.08,
            "VPdef (mbar)": 1 + rng.normal(scale=0.1, size=len(hours)),
            "sh (g/kg)": 8 + rng.normal(scale=0.2, size=len(hours)),
            "H2OC (mmol/mol)": 13 + rng.normal(scale=0.5, size=len(hours)),
            "rho (g/m**3)": 1.2 + rng.normal(scale=0.02, size=len(hours)),
            "wv (m/s)": wind_speed,
            "max. wv (m/s)": wind_max,
            "wd (deg)": wind_dir,
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def load_dataset() -> pd.DataFrame:
    if not DATA_PATH.exists():
        synthesize_dataset(DATA_PATH)
    df = pd.read_csv(DATA_PATH)
    df["Date Time"] = pd.to_datetime(df["Date Time"])
    hourly = df.groupby(pd.Grouper(key="Date Time", freq="1H")).mean(numeric_only=True).dropna()
    return hourly.sort_index()


def split_data(df: pd.DataFrame, train_ratio: float = 0.7, val_ratio: float = 0.15) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    n = len(df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    train = df.iloc[:train_end]
    val = df.iloc[train_end:val_end]
    test = df.iloc[val_end:]
    return train, val, test


def create_scalers(train: pd.DataFrame, target_col: str) -> Tuple[StandardScaler, StandardScaler]:
    feature_scaler = StandardScaler()
    target_scaler = StandardScaler()
    feature_scaler.fit(train)
    target_scaler.fit(train[[target_col]])
    return feature_scaler, target_scaler


def transform_split(df_split: pd.DataFrame, scaler: StandardScaler) -> np.ndarray:
    return scaler.transform(df_split)


def create_sequences(features: np.ndarray, targets: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    X, y = [], []
    for i in range(len(features) - SEQ_LENGTH - HORIZON + 1):
        X.append(features[i : i + SEQ_LENGTH])
        y.append(targets[i + SEQ_LENGTH : i + SEQ_LENGTH + HORIZON, 0])
    return np.array(X), np.array(y)


class SequenceDataset(Dataset):
    def __init__(self, features: np.ndarray, targets: np.ndarray) -> None:
        self.features = torch.tensor(features, dtype=torch.float32)
        self.targets = torch.tensor(targets, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int):
        return self.features[idx], self.targets[idx]


class CNNForecaster(nn.Module):
    def __init__(self, num_features: int, horizon: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(num_features, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc = nn.Linear(64, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = x.squeeze(-1)
        return self.fc(x)


def train_model(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader, device: torch.device) -> Tuple[list, list]:
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    train_losses, val_losses = [], []

    for epoch in range(EPOCHS):
        model.train()
        epoch_train_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.permute(0, 2, 1).to(device)
            y_batch = y_batch.to(device)
            optimizer.zero_grad()
            preds = model(X_batch)
            loss = criterion(preds, y_batch)
            loss.backward()
            optimizer.step()
            epoch_train_loss += loss.item() * len(X_batch)
        epoch_train_loss /= len(train_loader.dataset)
        train_losses.append(epoch_train_loss)

        model.eval()
        epoch_val_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.permute(0, 2, 1).to(device)
                y_batch = y_batch.to(device)
                preds = model(X_batch)
                loss = criterion(preds, y_batch)
                epoch_val_loss += loss.item() * len(X_batch)
        epoch_val_loss /= len(val_loader.dataset)
        val_losses.append(epoch_val_loss)
        print(f"Epoch {epoch + 1}/{EPOCHS} - Train Loss: {epoch_train_loss:.4f} - Val Loss: {epoch_val_loss:.4f}")

    return train_losses, val_losses


def evaluate(model: nn.Module, data_loader: DataLoader, target_scaler: StandardScaler, device: torch.device) -> np.ndarray:
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for X_batch, y_batch in data_loader:
            X_batch = X_batch.permute(0, 2, 1).to(device)
            preds.append(model(X_batch).cpu().numpy())
            trues.append(y_batch.numpy())
    preds_arr = np.concatenate(preds, axis=0)
    trues_arr = np.concatenate(trues, axis=0)

    # inverse scale targets and predictions
    preds_inv = target_scaler.inverse_transform(preds_arr)
    trues_inv = target_scaler.inverse_transform(trues_arr)

    rmses = []
    for horizon_idx in range(HORIZON):
        rmses.append(math.sqrt(mean_squared_error(trues_inv[:, horizon_idx], preds_inv[:, horizon_idx])))
    return np.array(rmses)


def plot_losses(train_losses: list, val_losses: list, path: Path) -> None:
    """Persist a lightweight SVG plot without external plotting libraries."""
    path.parent.mkdir(parents=True, exist_ok=True)
    width, height, margin = 640, 480, 50
    max_loss = max(max(train_losses), max(val_losses))
    min_loss = min(min(train_losses), min(val_losses))
    span = max_loss - min_loss or 1.0

    def scale_y(value: float) -> float:
        return height - margin - ((value - min_loss) / span) * (height - 2 * margin)

    def scale_x(idx: int, total: int) -> float:
        return margin + (idx / max(total - 1, 1)) * (width - 2 * margin)

    def polyline(points: list[str], color: str) -> str:
        joined = " ".join(points)
        return f"<polyline fill='none' stroke='{color}' stroke-width='2' points='{joined}' />"

    train_points = [f"{scale_x(i, len(train_losses))},{scale_y(v)}" for i, v in enumerate(train_losses)]
    val_points = [f"{scale_x(i, len(val_losses))},{scale_y(v)}" for i, v in enumerate(val_losses)]

    svg_lines = [
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{width}' height='{height}'>",
        f"<rect x='0' y='0' width='{width}' height='{height}' fill='white' stroke='black'/>",
        polyline(train_points, "steelblue"),
        polyline(val_points, "tomato"),
        f"<text x='{margin}' y='{margin - 15}' font-size='14' fill='black'>Train (blue) vs Val (red) Loss</text>",
    ]
    for idx, val in enumerate(train_losses):
        if idx == 0 or idx == len(train_losses) - 1:
            svg_lines.append(
                f"<text x='{scale_x(idx, len(train_losses))}' y='{height - margin / 2}' font-size='12' fill='black'>Ep {idx + 1}</text>"
            )
    svg_lines.append("</svg>")

    path.write_text("\n".join(svg_lines))


def main() -> None:
    df = load_dataset()
    target_col = "T (degC)"
    train_df, val_df, test_df = split_data(df)
    feature_scaler, target_scaler = create_scalers(train_df, target_col)

    train_features = transform_split(train_df, feature_scaler)
    val_features = transform_split(val_df, feature_scaler)
    test_features = transform_split(test_df, feature_scaler)

    target_scaler_array_train = target_scaler.transform(train_df[[target_col]])
    target_scaler_array_val = target_scaler.transform(val_df[[target_col]])
    target_scaler_array_test = target_scaler.transform(test_df[[target_col]])

    X_train, y_train = create_sequences(train_features, target_scaler_array_train)
    X_val, y_val = create_sequences(val_features, target_scaler_array_val)
    X_test, y_test = create_sequences(test_features, target_scaler_array_test)

    print(f"Train sequences: {X_train.shape}, Validation sequences: {X_val.shape}, Test sequences: {X_test.shape}")

    train_loader = DataLoader(SequenceDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(SequenceDataset(X_val, y_val), batch_size=BATCH_SIZE)
    test_loader = DataLoader(SequenceDataset(X_test, y_test), batch_size=BATCH_SIZE)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CNNForecaster(num_features=train_df.shape[1], horizon=HORIZON).to(device)

    train_losses, val_losses = train_model(model, train_loader, val_loader, device)
    plot_losses(train_losses, val_losses, Path("artifacts/cnn_loss.svg"))

    test_rmses = evaluate(model, test_loader, target_scaler, device)
    for step, rmse in enumerate(test_rmses, start=1):
        print(f"Horizon {step:02d}h RMSE: {rmse:.3f}")


if __name__ == "__main__":
    main()
