import numpy as np
import pandas as pd

NAME: str = "slot_11"
THESIS: str = (
    "Routine spot demand may accumulate more consistently during quiet periods when "
    "intermediaries can warehouse inventory. Traders who sell into that demand in "
    "anticipation of a volatility shock may give up the carry from the gradual rise."
)
FAILS_WHEN: str = (
    "Calm conditions can precede a sudden selloff that the filter can detect only "
    "after price falls. The strategy can also miss strong rallies sustained by "
    "large hourly returns."
)
GRID: dict[str, list[int | float]] = {
    "short_hours": [18, 24, 30, 36],
    "calm_ratio": [0.7, 0.8, 0.9, 1.0],
}


def signal(df: pd.DataFrame, **params) -> np.ndarray:
    short_hours = int(params["short_hours"])
    calm_ratio = float(params["calm_ratio"])
    returns = np.log(df["close"]).diff()
    recent_vol = returns.rolling(short_hours).std(ddof=0)
    baseline = returns.shift(short_hours).rolling(168).std(ddof=0)
    return ((baseline > 0.0) & (recent_vol < calm_ratio * baseline)).to_numpy(
        dtype=float
    )
