from __future__ import annotations

import numpy as np
import pandas as pd

NAME = "slot_19"
THESIS = (
    "Volume dry-up during price consolidation indicates selling exhaustion and lack of aggressive supply. "
    "When a directional bullish bar emerges out of this dry-up, the path of least resistance is upward, "
    "allowing early entry before broader market momentum participants jump in."
)
FAILS_WHEN = (
    "This hypothesis underperforms in persistent bear trends where volume declines during temporary dead-cat bounces. "
    "The apparent dry-up simply reflects buyer disinterest rather than seller exhaustion, leading to immediate roll-overs."
)
GRID: dict[str, list[int | float]] = {
    "dry_window": [12, 24, 36, 48],
    "hold_period": [4, 8, 12, 16],
}


def signal(df: pd.DataFrame, dry_window: int = 24, hold_period: int = 8) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.empty(0, dtype=np.float64)

    open_p = df["open"]
    close = df["close"]
    volume = df["volume"]

    long_window = dry_window * 2
    avg_vol = volume.rolling(window=long_window, min_periods=long_window).mean()
    recent_vol = volume.shift(1).rolling(window=dry_window, min_periods=dry_window).mean()

    dry_up = recent_vol < 0.75 * avg_vol.shift(1)
    bullish_bar = close > open_p

    entry = dry_up & bullish_bar
    sig_series = entry.rolling(window=hold_period, min_periods=1).max().fillna(0.0)

    pos = sig_series.to_numpy(dtype=np.float64)
    warmup = min(long_window + 1, n)
    pos[:warmup] = 0.0

    return pos
