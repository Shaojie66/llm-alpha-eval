from __future__ import annotations

import math

import numpy as np
import pandas as pd

NAME: str = "slot_13"
THESIS: str = (
    "The Parkinson high-low estimator measures intrabar range volatility more efficiently "
    "than close-to-close returns. Uptrends persist more reliably when range volatility stays "
    "below a rolling upper bound, because excess range signals disorderly trading and "
    "forced flows. Leveraged longs who hold through volatile spikes are on the losing side."
)
FAILS_WHEN: str = (
    "Fails when strong rallies come with expanding ranges, which the cap excludes, and when "
    "calm uptrends end in abrupt gap-like drops. It also fails in sideways markets "
    "where the trend condition flips often."
)
GRID: dict[str, list[int | float]] = {
    "window": [12, 24, 36],
    "cap_q": [0.6, 0.75, 0.9],
}


def signal(df: pd.DataFrame, window: int, cap_q: float) -> np.ndarray:
    window = int(window)
    close = df["close"]
    hl = np.log(df["high"] / df["low"])
    park = np.sqrt((hl * hl).rolling(window).mean() / (4.0 * math.log(2.0)))
    cap = park.rolling(720).quantile(float(cap_q))
    trend = close > close.rolling(120).mean()
    cond = ((park <= cap) & trend).to_numpy()
    warm = np.arange(len(df)) >= 720 + window
    return np.where(cond & warm, 1.0, 0.0).astype(np.float64)
