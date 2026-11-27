from __future__ import annotations

import numpy as np
import pandas as pd

NAME: str = "slot_23"
THESIS: str = (
    "Recurrent daily positioning flows such as regional rebalancing, funding cycles and "
    "scheduled hedging make the return in a given hour of the day weakly persistent "
    "across days. If the same hour-slot earned a positive return on average over the "
    "last k days, holding through the next bar captures that recurrent flow. Counterparties "
    "who do not anticipate the daily pattern are on the losing side."
)
FAILS_WHEN: str = (
    "Fails when the flow patterns arbitrage away or shift and when hour-level returns "
    "are dominated by noise, so the average carries no information. The 10 bps cost "
    "overwhelms any thin edge."
)
GRID: dict[str, list[int | float]] = {
    "days": [3, 5, 7, 9],
    "threshold": [0.0, 0.0005, 0.001],
}


def signal(df: pd.DataFrame, days: int, threshold: float) -> np.ndarray:
    days = int(days)
    ret = df["close"].pct_change()
    total = ret.shift(23)
    for j in range(2, days + 1):
        total = total + ret.shift(24 * j - 1)
    avg = total / days
    cond = (avg > float(threshold)).to_numpy()
    warm = np.arange(len(df)) >= 24 * days
    return np.where(cond & warm, 1.0, 0.0).astype(np.float64)
