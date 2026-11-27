from __future__ import annotations

import numpy as np
import pandas as pd

NAME: str = "slot_21"
THESIS: str = (
    "Trading activity in a 24/7 market concentrates in recurring UTC windows tied to "
    "regional session opens, when institutional order flow and information arrival "
    "are strongest. Holding only during an active window and only when the trailing "
    "trend is positive captures flow-driven continuation. Passive liquidity providers "
    "quoting stale prices during handoffs are on the losing side."
)
FAILS_WHEN: str = (
    "Fails when the session pattern shifts or fades, such as when participation moves "
    "to a different region or when macro events fall outside the window. It also fails "
    "when the trailing trend flips repeatedly inside the window."
)
GRID: dict[str, list[int | float]] = {
    "start_hour": [0, 6, 12, 18],
    "length": [4, 8, 12],
}


def signal(df: pd.DataFrame, start_hour: int, length: int) -> np.ndarray:
    hours = np.asarray(df.index.hour, dtype=np.int64)
    in_window = ((hours - int(start_hour)) % 24) < int(length)
    trend = (df["close"].pct_change(24) > 0.0).to_numpy()
    warm = np.arange(len(df)) >= 25
    return np.where(in_window & trend & warm, 1.0, 0.0).astype(np.float64)
