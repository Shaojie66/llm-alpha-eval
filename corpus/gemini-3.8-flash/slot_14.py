from __future__ import annotations

import numpy as np
import pandas as pd

NAME = "slot_14"
THESIS = (
    "Asymmetric volatility structure, where upside return dispersion exceeds downside semi-variance, "
    "characterizes organic demand-driven bull regimes. Systematic capital that allocates only when positive price changes "
    "dominate downside volatility reaps favorable risk-adjusted returns."
)
FAILS_WHEN = (
    "This strategy fails in slow, grinding downtrends where small, steady negative bars create low downside variance, "
    "or in choppy markets where intermittent upside spikes trick the asymmetry ratio into premature long positioning."
)
GRID: dict[str, list[int | float]] = {
    "window": [24, 48, 72, 96],
    "ratio_threshold": [1.0, 1.25, 1.5, 1.75],
}


def signal(df: pd.DataFrame, window: int = 48, ratio_threshold: float = 1.25) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.empty(0, dtype=np.float64)

    close = df["close"]
    ret = close.pct_change()

    up_ret = ret.clip(lower=0.0)
    down_ret = ret.clip(upper=0.0)

    up_var = (up_ret ** 2).rolling(window=window, min_periods=window).mean()
    down_var = (down_ret ** 2).rolling(window=window, min_periods=window).mean()

    ratio = up_var / (down_var + 1e-8)
    sig = np.where(ratio >= ratio_threshold, 1.0, 0.0)

    warmup = min(window + 1, n)
    sig[:warmup] = 0.0

    return sig.astype(np.float64)
