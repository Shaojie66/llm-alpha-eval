"""Slot 29: Efficiency-Ratio Adaptive Trend.

Design a Kaufman-style efficiency ratio (net displacement / path length) filter
holding long only during clean directional trends.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

NAME = "slot_29"
THESIS = (
    "Persistent asset appreciation driven by sustained institutional accumulation "
    "exhibits high directional efficiency with minimal path friction. In contrast, "
    "choppy range-bound regimes burn capital through repeated whipsaws and slippage. "
    "By requiring Kaufman's efficiency ratio to exceed a hurdle during upward displacement, "
    "the strategy participates only in clean trends while noisy breakout traders suffer execution drag."
)
FAILS_WHEN = (
    "The hypothesis fails in volatile whipsaw regimes where sudden sharp reversals occur "
    "shortly after efficiency criteria are met. It also suffers lag and opportunity costs "
    "during aggressive V-shaped recoveries where noisy early bars suppress the efficiency ratio."
)

GRID: dict[str, list[int | float]] = {
    "window": [24, 48, 72, 96, 120],
    "min_er": [0.25, 0.35, 0.45, 0.55],
}


def valid(window: int = 48, min_er: float = 0.35, **params: Any) -> bool:
    """Validate grid parameter combinations."""
    return int(window) >= 3 and 0.0 < float(min_er) < 1.0


def signal(
    df: pd.DataFrame,
    window: int = 48,
    min_er: float = 0.35,
    **params: Any,
) -> np.ndarray:
    """Compute long-flat trading positions using Kaufman's Efficiency Ratio.

    Parameters
    ----------
    df : pd.DataFrame
        OHLCV dataframe with at least 'close' column.
    window : int
        Lookback window for net displacement and path length.
    min_er : float
        Minimum efficiency ratio required to trigger and hold a long position.

    Returns
    -------
    np.ndarray
        Binary float array (0.0 or 1.0) of length len(df).
    """
    n = len(df)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    w = int(window)
    thresh = float(min_er)

    if n <= w:
        return np.zeros(n, dtype=np.float64)

    close = df["close"]

    # Net directional displacement over the window
    net_diff = close - close.shift(w)

    # Total path length over the window
    step = (close - close.shift(1)).abs()
    path = step.rolling(window=w, min_periods=w).sum()

    # Directional efficiency ratio
    with np.errstate(divide="ignore", invalid="ignore"):
        er = np.where(path > 0.0, net_diff / path, 0.0)

    # Condition: positive net displacement and efficiency ratio >= threshold
    raw_sig = (net_diff > 0.0) & (er >= thresh)
    sig_array = raw_sig.fillna(False).to_numpy(dtype=bool)

    out = np.zeros(n, dtype=np.float64)
    out[sig_array] = 1.0

    # Guarantee zero position on warmup bars
    out[:w] = 0.0

    return out
