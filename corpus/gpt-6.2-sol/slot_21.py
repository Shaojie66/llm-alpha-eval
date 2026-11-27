import numpy as np
import pandas as pd

NAME: str = "slot_21"
THESIS: str = (
    "When participation increases around a UTC session handoff, incoming traders "
    "may extend a positive move started by participants in the earlier session. "
    "Traders who sell against the earlier trend before the handoff can lose "
    "if fresh buy orders sustain it."
)
FAILS_WHEN: str = (
    "Incoming traders can instead take profits or use the active window to sell "
    "against the earlier move. Seasonal shifts in trading hours can also leave "
    "the fixed UTC window outside the most active transition."
)
GRID: dict[str, list[int | float]] = {
    "start_hour": [6, 8, 10, 12],
    "trend_hours": [12, 24, 36, 48],
}


def signal(df: pd.DataFrame, **params) -> np.ndarray:
    start = int(params["start_hour"])
    trend_hours = int(params["trend_hours"])
    hour = df.index.hour
    active = (hour >= start) & (hour < start + 6)
    close = df["close"]
    uptrend = close > close.shift(trend_hours)
    return (uptrend & active).to_numpy(dtype=float)
