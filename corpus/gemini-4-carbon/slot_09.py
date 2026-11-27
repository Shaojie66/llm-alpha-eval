from __future__ import annotations

import numpy as np
import pandas as pd

NAME: str = "slot_09"

THESIS: str = (
    "Buying lower Bollinger-band excursions conditioned on a non-negative weekly "
    "moving-average slope separates healthy bull-market pullbacks from bear crashes. "
    "Short-term volatility flushes within intact structural uptrends clear weak "
    "leveraged hands without breaking underlying institutional demand. "
    "Over-leveraged longs stopped out on routine shakeouts and impatient short "
    "sellers fading the primary trend sit on the losing side."
)

FAILS_WHEN: str = (
    "This strategy fails right at major cycle tops when a formerly rising slow "
    "moving average has not yet rolled over as an aggressive bear market begins. "
    "The first major breakdown pierces the lower band while the lagging trend "
    "guard still permits an untimely dip entry."
)

GRID: dict[str, list[int | float]] = {
    "bb_win": [24, 36, 48, 60],
    "band_k": [1.75, 2.0, 2.25, 2.5],
}


def signal(df: pd.DataFrame, **params: int | float) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    bb_win = int(params["bb_win"])
    band_k = float(params["band_k"])
    slow_win = 168
    slope_lag = 24
    warmup = max(slow_win + slope_lag, bb_win)
    if n <= warmup:
        return np.zeros(n, dtype=np.float64)

    close = df["close"].astype(np.float64)
    mid = close.rolling(bb_win, min_periods=bb_win).mean()
    sd = close.rolling(bb_win, min_periods=bb_win).std(ddof=1)
    lower_band = mid - band_k * sd

    slow_ma = close.rolling(slow_win, min_periods=slow_win).mean()
    trend_ok = (slow_ma - slow_ma.shift(slope_lag)) >= 0.0

    enter = ((close < lower_band) & trend_ok).fillna(False).to_numpy(dtype=bool)
    exit_cond = (close >= mid).fillna(False).to_numpy(dtype=bool)

    raw = np.full(n, np.nan, dtype=np.float64)
    raw[enter] = 1.0
    raw[exit_cond] = 0.0
    raw[:warmup] = 0.0

    pos = pd.Series(raw, dtype=np.float64).ffill().fillna(0.0).to_numpy(dtype=np.float64)
    return np.where(pos > 0.5, 1.0, 0.0).astype(np.float64)
