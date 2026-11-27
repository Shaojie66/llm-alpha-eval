from __future__ import annotations

import numpy as np
import pandas as pd

NAME: str = "slot_22"
THESIS: str = (
    "Liquidity and participant mix vary across the week: institutional desks are active on "
    "weekdays while weekends are dominated by retail flow and thin books. Exposure during "
    "a chosen window of weekdays combined with a trend overlay targets the periods "
    "when informed flow drives persistence. Weekend retail and thin-book liquidity "
    "providers are on the losing side."
)
FAILS_WHEN: str = (
    "Fails when the weekly participation pattern changes or when large moves occur "
    "outside the chosen days. It also fails when the trend overlay lags in a "
    "regime change."
)
GRID: dict[str, list[int | float]] = {
    "start_day": [0, 2, 4, 6],
    "num_days": [3, 4, 5],
}


def signal(df: pd.DataFrame, start_day: int, num_days: int) -> np.ndarray:
    dow = np.asarray(df.index.dayofweek, dtype=np.int64)
    in_window = ((dow - int(start_day)) % 7) < int(num_days)
    close = df["close"]
    trend = (close > close.rolling(120).mean()).to_numpy()
    warm = np.arange(len(df)) >= 120
    return np.where(in_window & trend & warm, 1.0, 0.0).astype(np.float64)
