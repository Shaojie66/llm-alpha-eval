import numpy as np
import pandas as pd

NAME: str = "slot_20"
THESIS: str = (
    "An unusually wide rising bar with extreme volume can occur when late momentum "
    "buyers exhaust available demand. Those buyers can lose if earlier holders "
    "use the surge to sell inventory and follow-through stalls."
)
FAILS_WHEN: str = (
    "In a persistent repricing after positive news, wide high-volume up bars can "
    "mark the start of a sustained advance. The cooldown then removes exposure "
    "during the strongest part of the trend."
)
GRID: dict[str, list[int | float]] = {
    "volume_multiple": [2.0, 2.5, 3.0, 3.5],
    "cooldown_hours": [6, 12, 18, 24],
}


def signal(df: pd.DataFrame, **params) -> np.ndarray:
    volume_multiple = float(params["volume_multiple"])
    cooldown_hours = int(params["cooldown_hours"])
    close = df["close"]
    volume = df["volume"]
    bar_range = (df["high"] - df["low"]) / close
    typical_range = bar_range.shift(1).rolling(72).median()
    typical_volume = volume.shift(1).rolling(72).median()
    climax = (
        (close > df["open"])
        & (typical_volume > 0.0)
        & (volume > volume_multiple * typical_volume)
        & (bar_range > 2.0 * typical_range)
    )
    cooldown = climax.astype(float).rolling(cooldown_hours, min_periods=1).max()
    uptrend = close > close.rolling(96).mean()
    return (uptrend & (cooldown == 0.0)).to_numpy(dtype=float)
