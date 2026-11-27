from __future__ import annotations

import numpy as np
import pandas as pd

NAME: str = "slot_29"
THESIS: str = (
    "The Kaufman efficiency ratio divides net price displacement by the total path length, "
    "so high values mean directional, low-friction trends and low values mean noise. "
    "Holding long only when the ratio is high and displacement is positive "
    "concentrates exposure in clean trends. Mean-reverting counterparties who fade "
    "a one-directional move lose."
)
FAILS_WHEN: str = (
    "Fails in noisy, choppy markets where the ratio rarely exceeds the threshold and the "
    "strategy sits in cash, and at the end of clean trends where reversal comes "
    "before the ratio decays."
)
GRID: dict[str, list[int | float]] = {
    "window": [24, 48, 72, 96],
    "min_er": [0.15, 0.25, 0.35],
}


def signal(df: pd.DataFrame, window: int, min_er: float) -> np.ndarray:
    window = int(window)
    close = df["close"]
    displacement = close - close.shift(window)
    path = close.diff().abs().rolling(window).sum().replace(0.0, np.nan)
    efficiency = displacement.abs() / path
    cond = ((efficiency > float(min_er)) & (displacement > 0.0)).to_numpy()
    warm = np.arange(len(df)) >= window + 1
    return np.where(cond & warm, 1.0, 0.0).astype(np.float64)
