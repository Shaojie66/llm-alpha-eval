import numpy as np
import pandas as pd

NAME: str = "slot_27"
THESIS: str = (
    "Positive mean returns relative to typical fluctuations may reflect a regular "
    "demand imbalance that is less dependent on individual large trades. Sellers "
    "who fade the resulting steady rise can lose as demand continues."
)
FAILS_WHEN: str = (
    "In a quiet market, small price changes can produce a high ratio without "
    "enough drift to cover trading costs. A stable uptrend can also end suddenly "
    "while its trailing ratio remains positive."
)
GRID: dict[str, list[int | float]] = {
    "hours": [36, 60, 84, 108],
    "hurdle": [0.1, 0.15, 0.2, 0.25],
}


def signal(df: pd.DataFrame, **params) -> np.ndarray:
    hours = int(params["hours"])
    hurdle = float(params["hurdle"])
    close = df["close"]
    returns = close / close.shift(1) - 1.0
    reference = returns.rolling(hours)
    mean_return = reference.mean()
    volatility = reference.std(ddof=0)
    return ((volatility > 0.0) & (mean_return > hurdle * volatility)).to_numpy(
        dtype=float
    )
