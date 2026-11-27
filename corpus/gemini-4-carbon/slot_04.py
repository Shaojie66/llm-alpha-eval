from __future__ import annotations

import numpy as np
import pandas as pd

NAME: str = "slot_04"

THESIS: str = (
    "Requiring spot price to sit above a slow moving average while that moving "
    "average itself slopes upward filters out dead-cat bounces inside bear trends. "
    "Dual confirmation of price level and trend velocity aligns exposure with "
    "persistent institutional accumulation phases. "
    "Counter-trend dip buyers in structural downtrends and premature top-pickers "
    "in accelerating rallies sit on the losing side."
)

FAILS_WHEN: str = (
    "This hypothesis fails when markets transition into broad sawtooth trading "
    "ranges whose cycle period matches the slow moving-average window. "
    "Lagging slope confirmation enters late near range highs and exits after "
    "mean-reverting pullbacks erase unrealized gains."
)

GRID: dict[str, list[int | float]] = {
    "ma_win": [96, 144, 192, 240, 288],
    "slope_win": [12, 24, 36, 48],
}


def valid(**params: int | float) -> bool:
    return int(params["slope_win"]) < int(params["ma_win"])


def signal(df: pd.DataFrame, **params: int | float) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    ma_win = int(params["ma_win"])
    slope_win = int(params["slope_win"])
    warmup = ma_win + slope_win
    if n <= warmup:
        return np.zeros(n, dtype=np.float64)

    close = df["close"].astype(np.float64)
    sma = close.rolling(ma_win, min_periods=ma_win).mean()
    slope = sma - sma.shift(slope_win)

    enter = ((close > sma * 1.002) & (slope > 0.0)).fillna(False).to_numpy(dtype=bool)
    exit_cond = ((close < sma) | (slope <= 0.0)).fillna(False).to_numpy(dtype=bool)

    raw = np.full(n, np.nan, dtype=np.float64)
    raw[enter] = 1.0
    raw[exit_cond] = 0.0
    raw[:warmup] = 0.0

    pos = pd.Series(raw, dtype=np.float64).ffill().fillna(0.0).to_numpy(dtype=np.float64)
    return np.where(pos > 0.5, 1.0, 0.0).astype(np.float64)
