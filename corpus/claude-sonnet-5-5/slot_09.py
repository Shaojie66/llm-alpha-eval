from __future__ import annotations

import numpy as np
import pandas as pd

NAME: str = "slot_09"
THESIS: str = (
    "A close below the lower Bollinger band signals a statistically extreme short-term "
    "dislocation that tends to revert, but only when the broader trend is not falling. "
    "The slow-trend guard avoids catching dips inside structural downtrends. Impatient sellers "
    "in an otherwise healthy uptrend are on the losing side."
)
FAILS_WHEN: str = (
    "Fails when the slow average is still rising but a regime break has begun, so the guard "
    "lags and dips become crashes. It also fails in flat, noisy trends where band touches are "
    "followed by further decline."
)
GRID: dict[str, list[int | float]] = {
    "window": [24, 48, 72],
    "num_std": [1.5, 2.0, 2.5],
}


def signal(df: pd.DataFrame, window: int, num_std: float) -> np.ndarray:
    window = int(window)
    close = df["close"]
    mean = close.rolling(window).mean()
    std = close.rolling(window).std()
    lower = mean - float(num_std) * std
    slow = close.rolling(240).mean()
    guard = (slow - slow.shift(24)) >= 0.0
    entry = ((close < lower) & guard).to_numpy()
    exit_ = (close >= mean).to_numpy()
    state = np.full(len(df), np.nan)
    state[entry] = 1.0
    state[exit_] = 0.0
    out = pd.Series(state).ffill().fillna(0.0).to_numpy(dtype=np.float64)
    out[np.arange(len(df)) < 264] = 0.0
    return out
