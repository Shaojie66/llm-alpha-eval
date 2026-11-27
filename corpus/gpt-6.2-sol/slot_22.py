import numpy as np
import pandas as pd

NAME: str = "slot_22"
THESIS: str = (
    "Weekday participation may let institutions continue positive order programs "
    "with less price impact from isolated sales than on weekends. Traders who "
    "fade a sustained weekday upswing can lose if those buy programs continue."
)
FAILS_WHEN: str = (
    "If material positive news is concentrated on weekends, the calendar rule "
    "forgoes those moves. In quiet weekday markets with repeated reversals, "
    "the trend overlay can switch exposure too often to cover costs."
)
GRID: dict[str, list[int | float]] = {
    "trend_hours": [48, 72, 96, 120],
    "buffer_bps": [0, 25, 50, 75],
}


def signal(df: pd.DataFrame, **params) -> np.ndarray:
    hours = int(params["trend_hours"])
    buffer = float(params["buffer_bps"]) / 10000.0
    close = df["close"]
    weekday = df.index.dayofweek < 5
    uptrend = close > close.rolling(hours).mean() * (1.0 + buffer)
    return (uptrend & weekday).to_numpy(dtype=float)
