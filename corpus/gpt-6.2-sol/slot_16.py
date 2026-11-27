import numpy as np
import pandas as pd

NAME: str = "slot_16"
THESIS: str = (
    "A close above prior highs with unusual trading volume can indicate that buyers "
    "have absorbed supply from several sellers at the old ceiling. Traders who "
    "sold the breakout can lose if the buyers still have orders to execute."
)
FAILS_WHEN: str = (
    "If the high-volume breakout comes from one-off short covering, demand can "
    "evaporate once those positions are closed. In a range-bound market the "
    "position can then lose as price falls back to its trailing average."
)
GRID: dict[str, list[int | float]] = {
    "breakout_hours": [24, 36, 48, 60],
    "volume_ratio": [1.25, 1.5, 1.75, 2.0],
}


def signal(df: pd.DataFrame, **params) -> np.ndarray:
    hours = int(params["breakout_hours"])
    volume_ratio = float(params["volume_ratio"])
    close = df["close"]
    volume = df["volume"]
    ceiling = df["high"].shift(1).rolling(hours).max()
    typical_volume = volume.shift(1).rolling(hours).mean()
    average = close.shift(1).rolling(hours).mean()
    entry = (close > ceiling) & (typical_volume > 0.0) & (
        volume > volume_ratio * typical_volume
    )
    exit_ = close <= average
    state = entry.astype(float).where(entry | exit_).ffill().fillna(0.0)
    return state.to_numpy(dtype=float)
