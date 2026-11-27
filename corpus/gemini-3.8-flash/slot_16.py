from __future__ import annotations

import numpy as np
import pandas as pd

NAME = "slot_16"
THESIS = (
    "A price breakout above rolling swing highs confirmed by abnormal volume surge signals true institutional buying conviction. "
    "Volume-backed moves overpower passive book depth and create sustained upward drift, while breakouts on weak volume "
    "are prone to exhaustion."
)
FAILS_WHEN = (
    "This strategy suffers in liquidity flush events where sudden volume spikes reflect blow-off distribution tops "
    "rather than sustainable accumulation. If price reverses immediately after the breakout bar, late buyers absorb "
    "smart money exits at the peak."
)
GRID: dict[str, list[int | float]] = {
    "price_window": [24, 48, 72, 96],
    "vol_mult": [1.5, 2.0, 2.5, 3.0],
}


def signal(df: pd.DataFrame, price_window: int = 48, vol_mult: float = 2.0) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.empty(0, dtype=np.float64)

    close = df["close"]
    high = df["high"]
    volume = df["volume"]

    prior_high = high.shift(1).rolling(window=price_window, min_periods=price_window).max()
    avg_vol = volume.shift(1).rolling(window=price_window, min_periods=price_window).mean()
    trail_ma = close.rolling(window=price_window, min_periods=price_window).mean()

    breakout = (close > prior_high) & (volume > vol_mult * avg_vol)
    exit_cond = close < trail_ma

    pos_series = pd.Series(np.nan, index=df.index, dtype=np.float64)
    pos_series.loc[breakout] = 1.0
    pos_series.loc[exit_cond] = 0.0

    pos = pos_series.ffill().fillna(0.0).to_numpy(dtype=np.float64)

    warmup = min(price_window + 1, n)
    pos[:warmup] = 0.0

    return pos
