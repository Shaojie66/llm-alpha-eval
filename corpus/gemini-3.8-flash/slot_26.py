from __future__ import annotations

import numpy as np
import pandas as pd

NAME = "slot_26"
THESIS = (
    "Coupling a medium-horizon trend filter with an explicit trailing peak drawdown circuit breaker "
    "allows full participation during orderly bull markets while cutting exposure dynamically during market crashes. "
    "Discretionary investors paralyzed by disposition bias ride drawdowns to the bottom, whereas systematic exits preserve capital."
)
FAILS_WHEN = (
    "This strategy underperforms in high-volatility bull runs with frequent sharp intra-trend shakeouts. "
    "A tight drawdown threshold can trigger an exit near the bottom of a normal pullback, causing the strategy "
    "to miss the immediate trend resumption."
)
GRID: dict[str, list[int | float]] = {
    "trend_window": [48, 72, 96, 120],
    "max_dd": [0.03, 0.05, 0.07, 0.09],
}


def signal(df: pd.DataFrame, trend_window: int = 72, max_dd: float = 0.05) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.empty(0, dtype=np.float64)

    high = df["high"]
    close = df["close"]

    ma = close.rolling(window=trend_window, min_periods=trend_window).mean()
    trend = close > ma

    rolling_peak = high.rolling(window=trend_window, min_periods=trend_window).max()
    drawdown = (close - rolling_peak) / (rolling_peak + 1e-8)
    no_crash = drawdown > -max_dd

    sig = np.where(trend & no_crash, 1.0, 0.0)

    warmup = min(trend_window, n)
    sig[:warmup] = 0.0

    return sig.astype(np.float64)
