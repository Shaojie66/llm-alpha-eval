from __future__ import annotations

import numpy as np
import pandas as pd

NAME: str = "slot_06"
THESIS: str = (
    "Sharp multi-hour dips below a short rolling mean are often driven by forced sellers and "
    "transient liquidity shortages rather than information. Liquidity providers who buy the "
    "dip earn the snapback premium as prices revert to the mean. Panic sellers and stop-driven "
    "market-order flow are on the losing side."
)
FAILS_WHEN: str = (
    "Fails in persistent downtrends and crash regimes where a dip is the start of a larger "
    "informational move and price keeps falling. Averaging into a falling asset without a "
    "stop leads to large losses."
)
GRID: dict[str, list[int | float]] = {
    "window": [12, 24, 36, 48],
    "dip": [0.01, 0.02, 0.03],
}


def signal(df: pd.DataFrame, window: int, dip: float) -> np.ndarray:
    window = int(window)
    close = df["close"]
    mean = close.rolling(window).mean()
    deviation = close / mean - 1.0
    entry = (deviation < -float(dip)).to_numpy()
    exit_ = (close >= mean).to_numpy()
    state = np.full(len(df), np.nan)
    state[entry] = 1.0
    state[exit_] = 0.0
    out = pd.Series(state).ffill().fillna(0.0).to_numpy(dtype=np.float64)
    return out
