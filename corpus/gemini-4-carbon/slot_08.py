from __future__ import annotations

import numpy as np
import pandas as pd

NAME: str = "slot_08"

THESIS: str = (
    "Persistent one-sided selling pressure eventually exhausts aggressive seller "
    "inventory when exponentially smoothed down-moves heavily outweigh up-moves. "
    "Entering at deeply depressed relative-strength levels and holding past neutral "
    "equilibrium harvests the full mean-reverting relief rally after capitulation. "
    "Late momentum chasers and forced deleveraging sellers who hit bids after "
    "multi-bar declines take the losing side."
)

FAILS_WHEN: str = (
    "This hypothesis fails in relentless bear-market cascades where oversold "
    "oscillator readings remain pinned near floor levels while spot price collapses. "
    "Holding unhedged long exposure waiting for a neutral bounce incurs severe "
    "left-tail drawdowns during macro deleveraging waves."
)

GRID: dict[str, list[int | float]] = {
    "rsi_len": [12, 18, 24, 30],
    "entry_rsi": [20, 24, 28, 32],
}


def signal(df: pd.DataFrame, **params: int | float) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    rsi_len = int(params["rsi_len"])
    entry_rsi = float(params["entry_rsi"])
    warmup = rsi_len * 3
    if n <= warmup:
        return np.zeros(n, dtype=np.float64)

    close = df["close"].astype(np.float64)
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    alpha = 1.0 / float(rsi_len)
    avg_gain = gain.ewm(alpha=alpha, adjust=False, min_periods=rsi_len).mean()
    avg_loss = loss.ewm(alpha=alpha, adjust=False, min_periods=rsi_len).mean()
    total = avg_gain + avg_loss
    rsi = 100.0 * avg_gain / total.where(total > 1e-12, np.nan)

    enter = (rsi < entry_rsi).fillna(False).to_numpy(dtype=bool)
    exit_cond = (rsi > 55.0).fillna(False).to_numpy(dtype=bool)

    raw = np.full(n, np.nan, dtype=np.float64)
    raw[enter] = 1.0
    raw[exit_cond] = 0.0
    raw[:warmup] = 0.0

    pos = pd.Series(raw, dtype=np.float64).ffill().fillna(0.0).to_numpy(dtype=np.float64)
    return np.where(pos > 0.5, 1.0, 0.0).astype(np.float64)
