import numpy as np
import pandas as pd

NAME: str = "slot_10"
THESIS: str = (
    "A bar that breaks a recent low and closes near its high can indicate that buyers "
    "absorbed a burst of stop-driven selling. Traders who sold into the low may lose "
    "on a continued rebound over the following hour."
)
FAILS_WHEN: str = (
    "In a persistent selloff, an intrabar recovery can simply reflect temporary "
    "short covering before selling resumes. Very narrow rejected ranges may also "
    "offer too little next-bar movement to cover costs."
)
GRID: dict[str, list[int | float]] = {
    "lookback": [4, 8, 12, 16],
    "wick_share": [0.45, 0.55, 0.65],
}


def signal(df: pd.DataFrame, **params) -> np.ndarray:
    lookback = int(params["lookback"])
    wick_share = float(params["wick_share"])
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prior_low = low.shift(1).rolling(lookback).min()
    body_low = df["open"].where(df["open"] < close, close)
    bar_range = high - low
    rejection = (body_low - low) >= wick_share * bar_range
    strong_close = (high - close) <= 0.2 * bar_range
    return ((low < prior_low) & (bar_range > 0.0) & rejection & strong_close).to_numpy(
        dtype=float
    )
