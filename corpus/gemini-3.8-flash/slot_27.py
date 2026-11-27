from __future__ import annotations

import numpy as np
import pandas as pd

NAME = "slot_27"
THESIS = (
    "A rolling Sharpe-like metric (mean return divided by volatility) standardizes trend quality against noise. "
    "Entering long only when this risk-adjusted momentum metric clears a positive hurdle selects for smooth, "
    "high-conviction trends while avoiding volatile, unprofitable drift."
)
FAILS_WHEN = (
    "The hypothesis underperforms at the beginning of explosive trend turnarounds where volatility expands "
    "faster than mean returns. In these high-momentum phases, the denominator spikes, delaying participation "
    "until much of the move has elapsed."
)
GRID: dict[str, list[int | float]] = {
    "window": [24, 48, 72, 96],
    "hurdle": [0.05, 0.10, 0.15, 0.20],
}


def signal(df: pd.DataFrame, window: int = 48, hurdle: float = 0.10) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.empty(0, dtype=np.float64)

    close = df["close"]
    ret = close.pct_change()

    mean_ret = ret.rolling(window=window, min_periods=window).mean()
    std_ret = ret.rolling(window=window, min_periods=window).std()
    rolling_sharpe = mean_ret / (std_ret + 1e-8)

    sig = np.where(rolling_sharpe > hurdle, 1.0, 0.0)

    warmup = min(window + 1, n)
    sig[:warmup] = 0.0

    return sig.astype(np.float64)
