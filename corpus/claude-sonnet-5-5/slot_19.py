from __future__ import annotations

import numpy as np
import pandas as pd

NAME: str = "slot_19"
THESIS: str = (
    "Abnormally quiet volume during consolidation indicates that sellers have been "
    "exhausted and supply is thin. The first positive directional bar after such a lull "
    "suggests demand returning into a market with little resting supply, which tends "
    "to produce a short continuation. Late sellers into a vacuum lose."
)
FAILS_WHEN: str = (
    "Fails when quiet volume precedes a breakdown rather than a breakout, and in "
    "persistently low-volume regimes where the quiet condition is always true. "
    "A lone positive bar then carries no information."
)
GRID: dict[str, list[int | float]] = {
    "quiet_frac": [0.4, 0.55, 0.7],
    "hold": [4, 8, 12],
}


def signal(df: pd.DataFrame, quiet_frac: float, hold: int) -> np.ndarray:
    hold = int(hold)
    close = df["close"]
    volume = df["volume"]
    recent = volume.rolling(6).mean().shift(1)
    baseline = volume.rolling(168).mean().shift(1)
    quiet = recent < float(quiet_frac) * baseline
    up_bar = (close > df["open"]) & (close > close.shift(1))
    trig = (quiet & up_bar).astype(float)
    pos = trig.rolling(hold, min_periods=1).max().fillna(0.0).to_numpy(dtype=np.float64)
    pos[np.arange(len(df)) < 170] = 0.0
    return pos
