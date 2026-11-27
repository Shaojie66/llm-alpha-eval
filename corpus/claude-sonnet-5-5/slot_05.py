from __future__ import annotations

import numpy as np
import pandas as pd

NAME: str = "slot_05"
THESIS: str = (
    "Rolling VWAP approximates the average cost basis of recent participants. A close above it "
    "by a buffer means recent buyers are in profit and unlikely to sell, while sellers "
    "who bought lower face pressure to capitulate. Late shorts anchored to old levels lose "
    "as the average cost basis keeps rising."
)
FAILS_WHEN: str = (
    "Fails in mean-reverting, range-bound regimes where price oscillates around VWAP and the "
    "buffer is repeatedly crossed. It also fails after sudden volume-driven spikes that inflate "
    "VWAP and then reverse."
)
GRID: dict[str, list[int | float]] = {
    "window": [24, 48, 72, 96, 120],
    "buffer": [0.0, 0.005, 0.01],
}


def signal(df: pd.DataFrame, window: int, buffer: float) -> np.ndarray:
    window = int(window)
    close = df["close"]
    typical = (df["high"] + df["low"] + close) / 3.0
    pv = (typical * df["volume"]).rolling(window).sum()
    vol = df["volume"].rolling(window).sum().replace(0.0, np.nan)
    vwap = pv / vol
    cond = (close > vwap * (1.0 + float(buffer))).to_numpy()
    warm = np.arange(len(df)) >= window
    return np.where(cond & warm, 1.0, 0.0).astype(np.float64)
