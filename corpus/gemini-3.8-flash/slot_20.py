from __future__ import annotations

import numpy as np
import pandas as pd

NAME = "slot_20"
THESIS = (
    "Climax volume spikes accompanied by wide-range bars often mark capitulation tops or aggressive liquidity exit events. "
    "Temporarily stepping aside to cash during such blow-off spikes shields trend capital from sharp distribution reversals "
    "and buyer exhaustion."
)
FAILS_WHEN = (
    "This strategy underperforms in explosive momentum breakouts where high volume heralds the start of an extended trend. "
    "Exiting on the initial expansion bar locks the strategy out of rapid compounding runs."
)
GRID: dict[str, list[int | float]] = {
    "trend_window": [48, 72, 96, 120],
    "volume_mult": [2.0, 2.5, 3.0, 3.5],
}


def signal(df: pd.DataFrame, trend_window: int = 72, volume_mult: float = 2.5) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.empty(0, dtype=np.float64)

    open_p = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    ma = close.rolling(window=trend_window, min_periods=trend_window).mean()
    trend = close > ma

    vol_ma = volume.rolling(window=trend_window, min_periods=trend_window).mean()
    bar_range = high - low
    range_ma = bar_range.rolling(window=trend_window, min_periods=trend_window).mean()

    climax = (volume > volume_mult * vol_ma) & (bar_range > 1.8 * range_ma) & (close > open_p)
    cooling = climax.rolling(window=12, min_periods=1).max().fillna(0.0) > 0.0

    sig = np.where(trend & (~cooling), 1.0, 0.0)

    warmup = min(trend_window, n)
    sig[:warmup] = 0.0

    return sig.astype(np.float64)
