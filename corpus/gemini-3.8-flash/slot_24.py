from __future__ import annotations

import numpy as np
import pandas as pd

NAME = "slot_24"
THESIS = (
    "The proportion of bars closing higher than their open reflects persistent intrabar buyer aggression. "
    "When a high fraction of recent hourly bars close green, active buyers are continuously lifting offers, "
    "supporting a sustained upward price drift."
)
FAILS_WHEN = (
    "The hypothesis underperforms in environments where a few massive red bars wipe out many small green bars. "
    "High positive bar counts can occur in grinding distributional structures that mask imminent sharp liquidations."
)
GRID: dict[str, list[int | float]] = {
    "window": [12, 24, 36, 48],
    "min_pos_ratio": [0.50, 0.55, 0.60, 0.65],
}


def signal(df: pd.DataFrame, window: int = 24, min_pos_ratio: float = 0.55) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.empty(0, dtype=np.float64)

    open_p = df["open"]
    close = df["close"]

    up_bar = (close > open_p).astype(float)
    pos_ratio = up_bar.rolling(window=window, min_periods=window).mean()

    sig = np.where(pos_ratio >= min_pos_ratio, 1.0, 0.0)

    warmup = min(window, n)
    sig[:warmup] = 0.0

    return sig.astype(np.float64)
