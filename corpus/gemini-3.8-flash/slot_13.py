from __future__ import annotations

import numpy as np
import pandas as pd

NAME = "slot_13"
THESIS = (
    "The Parkinson high-low range estimator provides a continuous, highly efficient measure of intrabar volatility. "
    "Restricting long spot exposure to regimes where Parkinson volatility remains capped ensures participation in steady "
    "trends while avoiding erratic, high-friction turbulence."
)
FAILS_WHEN = (
    "The hypothesis underperforms during sharp recovery rallies immediately following severe crashes. "
    "Because high-low range volatility remains elevated well after a market bottom, the strategy stays in cash during "
    "the most profitable initial recovery phase."
)
GRID: dict[str, list[int | float]] = {
    "window": [24, 48, 72, 96],
    "max_vol": [0.02, 0.03, 0.04, 0.05],
}


def signal(df: pd.DataFrame, window: int = 48, max_vol: float = 0.03) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.empty(0, dtype=np.float64)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    log_hl = np.log(high / low)
    parkinson_var = (log_hl ** 2).rolling(window=window, min_periods=window).mean() / (4.0 * np.log(2.0))
    parkinson_vol = np.sqrt(parkinson_var.clip(lower=0.0))

    ma = close.rolling(window=window, min_periods=window).mean()
    sig = np.where((close > ma) & (parkinson_vol <= max_vol), 1.0, 0.0)

    warmup = min(window, n)
    sig[:warmup] = 0.0

    return sig.astype(np.float64)
