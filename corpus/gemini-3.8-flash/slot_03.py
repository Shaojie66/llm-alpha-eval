from __future__ import annotations

import numpy as np
import pandas as pd

NAME = "slot_03"
THESIS = (
    "Trailing multi-hour returns that exceed local realized volatility indicate directional momentum driven by "
    "liquidity cascades and anchored under-reaction. Systematic trend capital extracts premium from slow-to-adjust "
    "discretionary market participants who underestimate the velocity and persistence of modern 24/7 asset repricing."
)
FAILS_WHEN = (
    "The hypothesis underperforms severely during sharp mean-reverting 'v-shaped' turns or episodic flash spikes. "
    "Entering after standardized price acceleration leaves the strategy vulnerable to immediate momentum exhaustion "
    "and elevated transaction slippage."
)
GRID: dict[str, list[int | float]] = {
    "window": [24, 48, 72, 96],
    "threshold_z": [0.5, 1.0, 1.5, 2.0],
}


def signal(df: pd.DataFrame, window: int = 48, threshold_z: float = 1.0) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.empty(0, dtype=np.float64)

    close = df["close"]
    log_ret = np.log(close / close.shift(1))
    cum_ret = np.log(close / close.shift(window))
    vol = log_ret.rolling(window=window, min_periods=window).std() * np.sqrt(window)

    z = cum_ret / (vol + 1e-8)
    sig = np.where(z > threshold_z, 1.0, 0.0)

    warmup = min(window + 1, n)
    sig[:warmup] = 0.0

    return sig.astype(np.float64)
