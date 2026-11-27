import math

import numpy as np
import pandas as pd

NAME: str = "slot_03"
THESIS: str = (
    "A positive multi-hour move that is large relative to typical hourly fluctuations "
    "can reveal persistent demand from traders who execute gradually. Sellers who "
    "assume the move is noise may have to buy back at higher prices."
)
FAILS_WHEN: str = (
    "In a range-bound market, large positive moves often exhaust demand and reverse. "
    "An isolated upward price jump can also clear the threshold without generating "
    "follow-through."
)
GRID: dict[str, list[int | float]] = {
    "hours": [12, 24, 36, 48],
    "hurdle": [0.5, 0.75, 1.0, 1.25],
}


def signal(df: pd.DataFrame, **params) -> np.ndarray:
    hours = int(params["hours"])
    hurdle = float(params["hurdle"])
    log_price = np.log(df["close"])
    displacement = log_price.diff(hours)
    volatility = log_price.diff().shift(1).rolling(3 * hours).std(ddof=0)
    threshold = hurdle * math.sqrt(hours) * volatility
    return ((volatility > 0.0) & (displacement > threshold)).to_numpy(dtype=float)
