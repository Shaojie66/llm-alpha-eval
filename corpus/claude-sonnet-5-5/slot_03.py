from __future__ import annotations

import math

import numpy as np
import pandas as pd

NAME: str = "slot_03"
THESIS: str = (
    "Time-series momentum arises because trailing returns that are large relative to typical "
    "volatility reflect persistent order flow and slow institutional rebalancing. Scaling the "
    "threshold by realized volatility keeps the signal comparable across regimes. Counter-trend "
    "traders and anchored investors who sell strength lose as the move continues."
)
FAILS_WHEN: str = (
    "Fails when large trailing moves are reversed by liquidity-driven spikes or news "
    "overreaction, typical of V-shaped reversals. It also fails in low-volatility "
    "sideways markets where the threshold is crossed by noise."
)
GRID: dict[str, list[int | float]] = {
    "lookback": [24, 48, 72, 96, 120],
    "k": [0.0, 0.5, 1.0],
}


def signal(df: pd.DataFrame, lookback: int, k: float) -> np.ndarray:
    lookback = int(lookback)
    log_close = np.log(df["close"])
    sigma = log_close.diff().rolling(168).std()
    cum = log_close - log_close.shift(lookback)
    cond = (cum > float(k) * sigma * math.sqrt(lookback)).to_numpy()
    warm = np.arange(len(df)) >= max(lookback, 168) + 1
    return np.where(cond & warm, 1.0, 0.0).astype(np.float64)
