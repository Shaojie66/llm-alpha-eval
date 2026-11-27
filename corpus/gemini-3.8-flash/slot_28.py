from __future__ import annotations

import numpy as np
import pandas as pd

NAME = "slot_28"
THESIS = (
    "Hierarchical trend alignment requiring concordance across both short-term (intraday) and long-term (multi-day) "
    "moving averages filters out counter-trend noise. Taking exposure only when all time horizons agree minimizes "
    "false breakout entries and aligns capital with the overarching macro drift."
)
FAILS_WHEN = (
    "This strategy suffers from extended entry and exit lag at major turning points. "
    "Requiring multi-timeframe concordance means exiting late into major reversals and entering late into new trends, "
    "giving up substantial portions of the total move."
)
GRID: dict[str, list[int | float]] = {
    "fast_window": [12, 24, 36],
    "slow_window": [72, 120, 168, 216],
}


def valid(fast_window: int, slow_window: int) -> bool:
    return fast_window < slow_window


def signal(df: pd.DataFrame, fast_window: int = 24, slow_window: int = 120) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.empty(0, dtype=np.float64)

    close = df["close"]
    fast_ma = close.rolling(window=fast_window, min_periods=fast_window).mean()
    slow_ma = close.rolling(window=slow_window, min_periods=slow_window).mean()

    aligned = (close > fast_ma) & (close > slow_ma) & (fast_ma > slow_ma)
    sig = np.where(aligned, 1.0, 0.0)

    warmup = min(slow_window, n)
    sig[:warmup] = 0.0

    return sig.astype(np.float64)
