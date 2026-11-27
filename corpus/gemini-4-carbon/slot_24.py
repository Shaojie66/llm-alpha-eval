from __future__ import annotations

import numpy as np
import pandas as pd

NAME: str = "slot_24"

THESIS: str = (
    "Time-sliced institutional accumulation algorithms execute steady market and "
    "limit buys throughout each hour, producing a high frequency of positive "
    "open-to-close bars even without dramatic single-bar jumps. "
    "Tracking the rolling mean of intrabar close-versus-open return signs isolates "
    "persistent buying breadth while ignoring single-bar outlier noise. "
    "Discretionary sellers anchored to headline resistance levels supply liquidity "
    "against steady algorithmic accumulation on the losing side."
)

FAILS_WHEN: str = (
    "This strategy fails when slow stair-step upward drifts with frequent small "
    "green bars are punctuated by sudden multi-percent single-bar crash flushes. "
    "Sign-based averaging weights many tiny positive hours above a few catastrophic "
    "downward impulse bars and delays defensive exits."
)

GRID: dict[str, list[int | float]] = {
    "win": [72, 120, 168, 216],
    "drift_pct": [8, 12, 16, 20],
}


def signal(df: pd.DataFrame, **params: int | float) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    win = int(params["win"])
    drift_pct = float(params["drift_pct"])
    warmup = win
    if n <= warmup:
        return np.zeros(n, dtype=np.float64)

    open_ = df["open"].astype(np.float64)
    close = df["close"].astype(np.float64)

    co_sign = np.sign(close - open_)
    avg_sign = co_sign.rolling(win, min_periods=win).mean()

    enter = (avg_sign >= (drift_pct / 100.0)).fillna(False).to_numpy(dtype=bool)
    exit_cond = (avg_sign <= 0.0).fillna(False).to_numpy(dtype=bool)

    raw = np.full(n, np.nan, dtype=np.float64)
    raw[enter] = 1.0
    raw[exit_cond] = 0.0
    raw[:warmup] = 0.0

    pos = pd.Series(raw, dtype=np.float64).ffill().fillna(0.0).to_numpy(dtype=np.float64)
    return np.where(pos > 0.5, 1.0, 0.0).astype(np.float64)
