from __future__ import annotations

import numpy as np
import pandas as pd

NAME = "slot_10"
THESIS = (
    "A long lower candlestick shadow terminating near the bar high indicates aggressive intrabar liquidity "
    "absorption by large buyers who reject lower price levels. Short sellers caught leaning on breakdown stops "
    "are forced to cover, generating a fast, multi-bar relief bounce."
)
FAILS_WHEN = (
    "The hypothesis underperforms in low-liquidity environments with wide spreads, where single errant prints "
    "create artificial wicks without genuine underlying institutional demand. In continuous downtrends, lower wicks "
    "frequently turn into continuation flags rather than genuine reversal points."
)
GRID: dict[str, list[int | float]] = {
    "wick_ratio": [0.4, 0.5, 0.6, 0.7],
    "hold_bars": [2, 4, 6, 8],
}


def signal(df: pd.DataFrame, wick_ratio: float = 0.5, hold_bars: int = 4) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.empty(0, dtype=np.float64)

    open_p = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    candle_range = high - low
    body_low = np.minimum(open_p, close)
    lower_wick = body_low - low
    wick_frac = lower_wick / (candle_range + 1e-8)
    close_near_high = (high - close) / (candle_range + 1e-8) <= 0.25

    rejection = (wick_frac >= wick_ratio) & close_near_high & (candle_range > 0)
    sig_series = rejection.rolling(window=hold_bars, min_periods=1).max().fillna(0.0)

    pos = sig_series.to_numpy(dtype=np.float64)
    warmup = min(hold_bars, n)
    pos[:warmup] = 0.0

    return pos
