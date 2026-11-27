from __future__ import annotations

import numpy as np
import pandas as pd

NAME = "slot_15"
THESIS = (
    "Sudden volatility shocks indicate unexpected liquidity withdrawal and heightened downside skewness. "
    "Stepping aside to cash whenever short-horizon volatility expands abruptly relative to its trailing baseline "
    "insulates investors from destabilizing cascade events."
)
FAILS_WHEN = (
    "The hypothesis underperforms in strongly trending markets with high natural volatility swings. "
    "Frequent temporary volatility bursts trigger unnecessary defensive exits, forfeiting significant trend profits."
)
GRID: dict[str, list[int | float]] = {
    "short_vol_window": [12, 24, 36],
    "spike_ratio": [1.5, 2.0, 2.5, 3.0],
}


def signal(df: pd.DataFrame, short_vol_window: int = 24, spike_ratio: float = 2.0) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.empty(0, dtype=np.float64)

    close = df["close"]
    ret = close.pct_change()

    long_window = short_vol_window * 4
    vol_short = ret.rolling(window=short_vol_window, min_periods=short_vol_window).std()
    vol_long = ret.rolling(window=long_window, min_periods=long_window).std()

    vol_ratio = vol_short / (vol_long + 1e-8)
    ma = close.rolling(window=long_window, min_periods=long_window).mean()

    sig = np.where((close > ma) & (vol_ratio < spike_ratio), 1.0, 0.0)

    warmup = min(long_window + 1, n)
    sig[:warmup] = 0.0

    return sig.astype(np.float64)
