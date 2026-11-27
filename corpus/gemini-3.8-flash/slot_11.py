from __future__ import annotations

import numpy as np
import pandas as pd

NAME = "slot_11"
THESIS = (
    "Liquid spot assets accrue a structural positive drift during tranquil, low-volatility regimes "
    "where risk premia steadily compound without panic selling. Moving entirely to cash during turbulent periods "
    "protects capital from heavy left-tail drawdowns and liquidation cascades."
)
FAILS_WHEN = (
    "This hypothesis underperforms in volatile bull markets that experience rapid parabolic gains accompanied by high variance. "
    "Exiting to cash on rising volatility causes the strategy to miss the most explosive portions of market expansions."
)
GRID: dict[str, list[int | float]] = {
    "vol_window": [24, 48, 72, 96],
    "vol_threshold": [0.01, 0.02, 0.03, 0.04],
}


def signal(df: pd.DataFrame, vol_window: int = 48, vol_threshold: float = 0.02) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.empty(0, dtype=np.float64)

    close = df["close"]
    ret = close.pct_change()
    realized_vol = ret.rolling(window=vol_window, min_periods=vol_window).std()

    sig = np.where(realized_vol < vol_threshold, 1.0, 0.0)

    warmup = min(vol_window + 1, n)
    sig[:warmup] = 0.0

    return sig.astype(np.float64)
