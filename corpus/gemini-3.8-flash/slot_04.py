from __future__ import annotations

import numpy as np
import pandas as pd

NAME = "slot_04"
THESIS = (
    "A positive moving average slope coupled with spot price trading above the moving average reflects "
    "positive convexity and accelerating aggregate demand. Trend followers exploit this regime by aligning "
    "with expanding institutional volume, while short-term mean reversion traders attempting to short early "
    "are forced to cover at continuous premiums."
)
FAILS_WHEN = (
    "This strategy fails when the moving average flattens in oscillating, sideways markets. "
    "Lagging slope estimation leads to delayed entries near swing highs and late exits after sizable drawdowns, "
    "causing friction losses to erode capital."
)
GRID: dict[str, list[int | float]] = {
    "ma_window": [48, 72, 96, 120],
    "slope_window": [6, 12, 18, 24],
}


def signal(df: pd.DataFrame, ma_window: int = 72, slope_window: int = 12) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.empty(0, dtype=np.float64)

    close = df["close"]
    ma = close.rolling(window=ma_window, min_periods=ma_window).mean()
    slope = ma - ma.shift(slope_window)

    sig = np.where((close > ma) & (slope > 0.0), 1.0, 0.0)

    warmup = min(ma_window + slope_window, n)
    sig[:warmup] = 0.0

    return sig.astype(np.float64)
