from __future__ import annotations

import numpy as np
import pandas as pd

NAME: str = "slot_16"
THESIS: str = (
    "A breakout above a rolling high accompanied by a surge in relative volume shows real "
    "participation rather than a thin-liquidity poke. Volume confirmation indicates "
    "informed or committed buyers absorbing supply at resistance. Sellers who defended "
    "the range and breakout fade traders lose."
)
FAILS_WHEN: str = (
    "Fails when volume surges come from exhaustion or stop-run events at local tops, "
    "so confirmed breakouts reverse. It also fails in low-volume, range-bound regimes "
    "where qualifying breakouts are rare."
)
GRID: dict[str, list[int | float]] = {
    "window": [24, 48, 72, 96],
    "vol_mult": [1.5, 2.0, 2.5],
}


def signal(df: pd.DataFrame, window: int, vol_mult: float) -> np.ndarray:
    window = int(window)
    close = df["close"]
    volume = df["volume"]
    prior_high = close.rolling(window).max().shift(1)
    avg_vol = volume.rolling(window).mean().shift(1)
    entry = ((close > prior_high) & (volume > float(vol_mult) * avg_vol)).to_numpy()
    exit_ = (close < close.rolling(window).mean()).to_numpy()
    state = np.full(len(df), np.nan)
    state[entry] = 1.0
    state[exit_] = 0.0
    out = pd.Series(state).ffill().fillna(0.0).to_numpy(dtype=np.float64)
    out[np.arange(len(df)) < window + 1] = 0.0
    return out
