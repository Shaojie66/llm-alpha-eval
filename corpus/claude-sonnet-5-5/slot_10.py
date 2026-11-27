from __future__ import annotations

import numpy as np
import pandas as pd

NAME: str = "slot_10"
THESIS: str = (
    "A long lower wick on an unusually wide bar that closes near its high shows sell stops "
    "were swept and absorbed by passive buyers. The rejection reveals latent demand that "
    "tends to produce a short-lived bounce. Stop-loss sellers triggered at the low and "
    "late breakdown traders are on the losing side."
)
FAILS_WHEN: str = (
    "Fails in persistent downtrends where wick rejections are quickly overrun by the next "
    "wave of selling. It also fails when wide-range bars come from macro news and the "
    "rejection is not repeated."
)
GRID: dict[str, list[int | float]] = {
    "wick_frac": [0.4, 0.5, 0.6, 0.7],
    "hold": [2, 4, 6, 8],
}


def signal(df: pd.DataFrame, wick_frac: float, hold: int) -> np.ndarray:
    hold = int(hold)
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    rng = (high - low).replace(0.0, np.nan)
    body_low = pd.concat([open_, close], axis=1).min(axis=1)
    lower_wick = (body_low - low) / rng
    close_pos = (close - low) / rng
    wide = rng > 1.5 * rng.rolling(48).mean().shift(1)
    trig = ((lower_wick >= float(wick_frac)) & (close_pos >= 0.7) & wide).astype(float)
    pos = trig.rolling(hold, min_periods=1).max().fillna(0.0).to_numpy(dtype=np.float64)
    pos[np.arange(len(df)) < 50] = 0.0
    return pos
