from __future__ import annotations

import numpy as np
import pandas as pd

NAME = "slot_02"
THESIS = (
    "Volatility expansion breaking beyond multi-day price ranges signals informed aggressive order flow "
    "overwhelming local passive depth. Traders positioning for structural continuation capture substantial "
    "tail moves, while passive market makers attempting to fade the breakout suffer severe adverse selection."
)
FAILS_WHEN = (
    "This hypothesis suffers significant drawdowns in wide, range-bound markets characterized by false breakouts. "
    "When price pierces the channel boundary before promptly snapping back, the strategy buys the local top "
    "and liquidates at the opposing band, suffering maximal whipsaw losses."
)
GRID: dict[str, list[int | float]] = {
    "lookback": [24, 48, 72, 96],
    "exit_lookback": [12, 24, 36],
}


def valid(lookback: int, exit_lookback: int) -> bool:
    return exit_lookback < lookback


def signal(df: pd.DataFrame, lookback: int = 48, exit_lookback: int = 24) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.empty(0, dtype=np.float64)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    upper_channel = high.shift(1).rolling(window=lookback, min_periods=lookback).max()
    lower_channel = low.shift(1).rolling(window=exit_lookback, min_periods=exit_lookback).min()

    entries = close > upper_channel
    exits = close < lower_channel

    pos_series = pd.Series(np.nan, index=df.index, dtype=np.float64)
    pos_series.loc[entries] = 1.0
    pos_series.loc[exits] = 0.0

    pos = pos_series.ffill().fillna(0.0).to_numpy(dtype=np.float64)

    warmup = min(lookback + 1, n)
    pos[:warmup] = 0.0

    return pos
