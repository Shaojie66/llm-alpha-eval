from __future__ import annotations

import numpy as np
import pandas as pd

NAME: str = "slot_27"
THESIS: str = (
    "A rolling mean return scaled by its standard deviation measures the quality of a trend, "
    "separating smooth persistent gains from noisy ones. Assets with high trailing "
    "risk-adjusted returns attract further inflows from performance-chasing allocators. "
    "Investors who sell smooth winners too early lose."
)
FAILS_WHEN: str = (
    "Fails when smooth gains end abruptly, since low realized volatility understates "
    "tail risk, and in regimes where hourly return noise gives random ratios above the hurdle."
)
GRID: dict[str, list[int | float]] = {
    "window": [48, 96, 144, 192],
    "hurdle": [0.0, 0.05, 0.1],
}


def signal(df: pd.DataFrame, window: int, hurdle: float) -> np.ndarray:
    window = int(window)
    ret = df["close"].pct_change()
    mean = ret.rolling(window).mean()
    std = ret.rolling(window).std().replace(0.0, np.nan)
    score = mean / std
    cond = (score > float(hurdle)).to_numpy()
    warm = np.arange(len(df)) >= window + 1
    return np.where(cond & warm, 1.0, 0.0).astype(np.float64)
