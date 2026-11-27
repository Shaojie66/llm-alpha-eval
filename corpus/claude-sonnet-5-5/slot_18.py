from __future__ import annotations

import numpy as np
import pandas as pd

NAME: str = "slot_18"
THESIS: str = (
    "The Amihud ratio of absolute return to dollar volume measures price impact per unit "
    "traded. When impact is elevated relative to its own history, the order book is thin "
    "and drawdown spikes become more likely. Holding only when impact is below a rolling "
    "quantile avoids illiquid air pockets. Holders who cannot exit thin books are on "
    "the losing side."
)
FAILS_WHEN: str = (
    "Fails when liquidity thins slowly while price keeps rising, so the filter sits out "
    "profitable trends, and when crashes occur from deep liquidity with no warning. "
    "It also fails when volume is noisy and distorts the ratio."
)
GRID: dict[str, list[int | float]] = {
    "window": [12, 24, 36, 48],
    "max_q": [0.6, 0.7, 0.8, 0.9],
}


def signal(df: pd.DataFrame, window: int, max_q: float) -> np.ndarray:
    window = int(window)
    close = df["close"]
    dollar_vol = (close * df["volume"]).replace(0.0, np.nan)
    impact = close.pct_change().abs() / dollar_vol
    illiq = impact.rolling(window).mean()
    thresh = illiq.rolling(720).quantile(float(max_q))
    cond = (illiq <= thresh).to_numpy()
    warm = np.arange(len(df)) >= 720 + window + 1
    return np.where(cond & warm, 1.0, 0.0).astype(np.float64)
