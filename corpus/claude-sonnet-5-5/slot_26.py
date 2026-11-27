from __future__ import annotations

import numpy as np
import pandas as pd

NAME: str = "slot_26"
THESIS: str = (
    "Trend following earns its premium from persistent drift but suffers large "
    "drawdowns when trends break. A circuit breaker that cuts exposure when price falls a "
    "set fraction below its rolling peak limits the damage of crashes. Late holders "
    "who ignore crash signals and sell at the lows are on the losing side."
)
FAILS_WHEN: str = (
    "Fails in sharp V-shaped markets where the breaker exits near the bottom and the "
    "trend filter re-enters late. It also fails in choppy sideways ranges "
    "where drawdown triggers fire repeatedly without a trend."
)
GRID: dict[str, list[int | float]] = {
    "trend_window": [72, 120, 168, 216],
    "max_dd": [0.03, 0.06, 0.09],
}


def signal(df: pd.DataFrame, trend_window: int, max_dd: float) -> np.ndarray:
    trend_window = int(trend_window)
    close = df["close"]
    trend = close > close.rolling(trend_window).mean()
    peak = close.rolling(168).max()
    drawdown = close / peak - 1.0
    safe = drawdown > -float(max_dd)
    cond = (trend & safe).to_numpy()
    warm = np.arange(len(df)) >= max(trend_window, 168)
    return np.where(cond & warm, 1.0, 0.0).astype(np.float64)
