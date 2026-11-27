from __future__ import annotations

import numpy as np
import pandas as pd

NAME = "slot_17"
THESIS = (
    "On-balance volume (OBV) aggregates net signed volume, providing an early indicator of institutional accumulation. "
    "When OBV trends above its smoothed moving average alongside price, volume confirms price action, "
    "leading to robust directional continuation."
)
FAILS_WHEN = (
    "The hypothesis underperforms in choppy sideways markets where noisy alternating price ticks produce "
    "erratic OBV swings without genuine order flow conviction. In these conditions, moving average crossovers "
    "lead to frequent whipsaws."
)
GRID: dict[str, list[int | float]] = {
    "obv_ma_window": [24, 48, 72, 96],
    "price_ma_window": [24, 48, 72, 96],
}


def signal(df: pd.DataFrame, obv_ma_window: int = 48, price_ma_window: int = 48) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.empty(0, dtype=np.float64)

    close = df["close"]
    volume = df["volume"]

    price_diff = close.diff()
    direction = np.sign(price_diff).fillna(0.0)
    obv = (direction * volume).cumsum()

    obv_ma = obv.rolling(window=obv_ma_window, min_periods=obv_ma_window).mean()
    price_ma = close.rolling(window=price_ma_window, min_periods=price_ma_window).mean()

    sig = np.where((obv > obv_ma) & (close > price_ma), 1.0, 0.0)

    warmup = min(max(obv_ma_window, price_ma_window), n)
    sig[:warmup] = 0.0

    return sig.astype(np.float64)
