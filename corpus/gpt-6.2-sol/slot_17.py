import numpy as np
import pandas as pd

NAME: str = "slot_17"
THESIS: str = (
    "On-balance volume above its moving average can indicate that more volume is "
    "concentrated on rising closes than falling closes. Traders who sell against "
    "that pattern can lose if it reflects accumulation that continues across hours."
)
FAILS_WHEN: str = (
    "When heavy volume on rising bars comes from sellers unloading into short-lived "
    "rallies, assigning the entire bar's volume to the close direction is misleading. "
    "A single high-volume print can also dominate the cumulative series for many bars."
)
GRID: dict[str, list[int | float]] = {
    "average_hours": [24, 36, 48, 60],
    "price_hours": [48, 72, 96, 120],
}


def signal(df: pd.DataFrame, **params) -> np.ndarray:
    average_hours = int(params["average_hours"])
    price_hours = int(params["price_hours"])
    close = df["close"]
    signed_volume = np.sign(close.diff()).fillna(0.0) * df["volume"]
    obv = signed_volume.cumsum()
    flow_up = obv > obv.rolling(average_hours).mean()
    price_up = close > close.rolling(price_hours).mean()
    return (flow_up & price_up).to_numpy(dtype=float)
