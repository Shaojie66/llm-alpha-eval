import numpy as np
import pandas as pd

NAME: str = "slot_05"
THESIS: str = (
    "A close persistently above the volume-weighted price of recent bars can indicate "
    "that buyers still accept higher prices after most recent trading took place. "
    "Sellers anchored to that earlier price may part with inventory before demand subsides."
)
FAILS_WHEN: str = (
    "In a balanced market, price repeatedly returns to the recent volume-weighted "
    "average and crosses the buffer without follow-through. A single exceptional "
    "volume bar can also anchor the average to a level that current traders no longer use."
)
GRID: dict[str, list[int | float]] = {
    "hours": [24, 48, 72, 96],
    "buffer_bps": [15, 30, 45, 60],
}


def signal(df: pd.DataFrame, **params) -> np.ndarray:
    hours = int(params["hours"])
    buffer = float(params["buffer_bps"]) / 10000.0
    volume = df["volume"]
    typical_price = (df["high"] + df["low"] + df["close"]) / 3.0
    weight = volume.rolling(hours).sum()
    vwap = (typical_price * volume).rolling(hours).sum() / weight
    return ((weight > 0.0) & (df["close"] > vwap * (1.0 + buffer))).to_numpy(dtype=float)
