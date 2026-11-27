from __future__ import annotations

import numpy as np
import pandas as pd

NAME: str = "slot_14"
THESIS: str = (
    "When realized variance is dominated by upward moves rather than downward moves, "
    "buying pressure is persistent and downside risk is contained. Skewed semivariance "
    "tends to persist as flows are autocorrelated. Sellers who position against asymmetric "
    "up-variance lose."
)
FAILS_WHEN: str = (
    "Fails when upside variance comes from a few blow-off spikes that are followed by sharp "
    "reversals. It also fails in symmetric, noisy regimes where the variance ratio hovers "
    "near the threshold."
)
GRID: dict[str, list[int | float]] = {
    "window": [48, 96, 144, 192],
    "ratio": [1.0, 1.25, 1.5],
}


def signal(df: pd.DataFrame, window: int, ratio: float) -> np.ndarray:
    window = int(window)
    ret = df["close"].pct_change()
    up_sq = (ret.clip(lower=0.0) ** 2).where(ret.notna())
    down_sq = (ret.clip(upper=0.0) ** 2).where(ret.notna())
    up_var = up_sq.rolling(window).mean()
    down_var = down_sq.rolling(window).mean()
    cond = (up_var > float(ratio) * down_var).to_numpy()
    warm = np.arange(len(df)) >= window + 1
    return np.where(cond & warm, 1.0, 0.0).astype(np.float64)
