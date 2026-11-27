from __future__ import annotations

import numpy as np
import pandas as pd

NAME: str = "slot_30"
THESIS: str = (
    "Durable advances combine positive drift, rising participation and orderly volatility. "
    "Requiring all three reduces false signals from drift without participation or from "
    "volatile spikes. Sellers who underestimate broad participation in a calm "
    "advance lose."
)
FAILS_WHEN: str = (
    "Fails when advances happen on thin volume or with elevated volatility, which the gate "
    "excludes, and when calm, high-volume periods precede reversals. The triple "
    "condition also leaves the strategy in cash during many valid trends."
)
GRID: dict[str, list[int | float]] = {
    "window": [24, 48, 72],
    "volume_mult": [0.8, 1.0, 1.2],
}


def signal(df: pd.DataFrame, window: int, volume_mult: float) -> np.ndarray:
    window = int(window)
    close = df["close"]
    ret = close.pct_change()
    drift = ret.rolling(window).mean() > 0.0
    volume = df["volume"]
    participation = volume.rolling(window).mean() > float(volume_mult) * volume.rolling(336).mean()
    calm = ret.rolling(window).std() < 1.25 * ret.rolling(336).std()
    cond = (drift & participation & calm).to_numpy()
    warm = np.arange(len(df)) >= 337
    return np.where(cond & warm, 1.0, 0.0).astype(np.float64)
