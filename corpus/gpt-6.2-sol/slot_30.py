import numpy as np
import pandas as pd

NAME: str = "slot_30"
THESIS: str = (
    "Positive drift accompanied by broad trading participation and contained "
    "volatility can reflect persistent demand in a market that still has depth. "
    "Traders who fade that drift may lose as buyers continue to execute."
)
FAILS_WHEN: str = (
    "Heavy volume during a quiet advance can come from distribution into buying "
    "that is close to exhaustion. In sustained positive repricing with large "
    "hourly moves, the volatility cap can exclude most of the trend."
)
GRID: dict[str, list[int | float]] = {
    "hours": [12, 24, 36, 48],
    "volume_ratio": [1.0, 1.1, 1.2, 1.3],
}


def signal(df: pd.DataFrame, **params) -> np.ndarray:
    hours = int(params["hours"])
    volume_ratio = float(params["volume_ratio"])
    returns = np.log(df["close"]).diff()
    volume = df["volume"]
    recent = returns.rolling(hours)
    drift = recent.mean()
    volatility = recent.std(ddof=0)
    vol_baseline = returns.shift(hours).rolling(168).std(ddof=0)
    recent_volume = volume.rolling(hours).mean()
    volume_baseline = volume.shift(hours).rolling(168).mean()
    long = (
        (drift > 0.0)
        & (volume_baseline > 0.0)
        & (recent_volume > volume_ratio * volume_baseline)
        & (vol_baseline > 0.0)
        & (volatility <= 1.15 * vol_baseline)
    )
    return long.to_numpy(dtype=float)
