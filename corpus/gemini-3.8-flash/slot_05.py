from __future__ import annotations

import numpy as np
import pandas as pd

NAME = "slot_05"
THESIS = (
    "The volume-weighted average price (VWAP) represents the true institutional benchmark execution price. "
    "When price trades consistently above rolling VWAP with a positive buffer, buyers demonstrate willingness "
    "to pay a premium over average participant costs, putting aggressive short sellers at an inventory disadvantage."
)
FAILS_WHEN = (
    "The hypothesis fails in low-volume choppy regimes where price repeatedly oscillates across the VWAP line. "
    "Fixed buffer thresholds can cause late entries during erratic drift and false whipsaws around the volume anchor."
)
GRID: dict[str, list[int | float]] = {
    "window": [24, 48, 72, 96],
    "buffer_bps": [0.0, 10.0, 20.0, 30.0],
}


def signal(df: pd.DataFrame, window: int = 48, buffer_bps: float = 10.0) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.empty(0, dtype=np.float64)

    close = df["close"]
    volume = df["volume"]

    pv = close * volume
    rolling_pv = pv.rolling(window=window, min_periods=window).sum()
    rolling_vol = volume.rolling(window=window, min_periods=window).sum()
    vwap = rolling_pv / (rolling_vol + 1e-8)

    buffer_multiplier = 1.0 + (buffer_bps / 10000.0)
    sig = np.where(close > (vwap * buffer_multiplier), 1.0, 0.0)

    warmup = min(window, n)
    sig[:warmup] = 0.0

    return sig.astype(np.float64)
