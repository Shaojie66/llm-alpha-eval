import numpy as np
import pandas as pd

NAME: str = "slot_26"
THESIS: str = (
    "Trend signals can stay positive during the early stages of a liquidation. "
    "A sufficiently large drop from a recent peak can flag that change sooner, "
    "reducing exposure while trend holders who stay invested absorb continuing sales."
)
FAILS_WHEN: str = (
    "In a strong but volatile bull market, routine pullbacks can trip the breaker "
    "just before prices rebound. The rule also cannot avoid the portion of a crash "
    "that occurs before the first close beyond the threshold."
)
GRID: dict[str, list[int | float]] = {
    "trend_hours": [72, 96, 120, 144],
    "max_drawdown": [0.02, 0.03, 0.04, 0.05],
}


def signal(df: pd.DataFrame, **params) -> np.ndarray:
    hours = int(params["trend_hours"])
    max_drawdown = float(params["max_drawdown"])
    close = df["close"]
    peak = close.rolling(72).max()
    uptrend = close > close.rolling(hours).mean()
    within_limit = close >= peak * (1.0 - max_drawdown)
    return (uptrend & within_limit).to_numpy(dtype=float)
