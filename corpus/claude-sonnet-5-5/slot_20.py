from __future__ import annotations

import numpy as np
import pandas as pd

NAME: str = "slot_20"
THESIS: str = (
    "Extreme volume on unusually wide bars often marks climactic blow-off behavior, where "
    "the marginal buyer is exhausted and informed holders distribute into the surge. "
    "A trend strategy that steps to cash for a cooldown after such events avoids "
    "the reversal. Late momentum buyers who chase the climax lose."
)
FAILS_WHEN: str = (
    "Fails when climactic volume marks the start of a new leg up, such as a breakout "
    "from a long base, so the cash period forgoes gains. It also fails in "
    "regimes where volume spikes are routine."
)
GRID: dict[str, list[int | float]] = {
    "vol_mult": [3.0, 4.0, 5.0],
    "cooldown": [12, 24, 36],
}


def signal(df: pd.DataFrame, vol_mult: float, cooldown: int) -> np.ndarray:
    cooldown = int(cooldown)
    close = df["close"]
    volume = df["volume"]
    bar_range = df["high"] - df["low"]
    vol_base = volume.rolling(168).mean().shift(1)
    range_base = bar_range.rolling(168).mean().shift(1)
    blowoff = (volume > float(vol_mult) * vol_base) & (bar_range > 2.0 * range_base)
    in_cooldown = blowoff.astype(float).rolling(cooldown, min_periods=1).max() > 0.0
    trend = close > close.rolling(120).mean()
    cond = (trend & ~in_cooldown).to_numpy()
    warm = np.arange(len(df)) >= 170
    return np.where(cond & warm, 1.0, 0.0).astype(np.float64)
