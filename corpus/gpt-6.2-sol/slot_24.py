import numpy as np
import pandas as pd

NAME: str = "slot_24"
THESIS: str = (
    "A sustained excess of positive open-to-close bars can indicate that buyers "
    "repeatedly dominate during execution throughout the day. Sellers who "
    "supply inventory against that imbalance may miss the resulting drift."
)
FAILS_WHEN: str = (
    "If frequent small gains are offset by rare large losses, the sign average "
    "can look positive while cumulative returns are negative. The strategy can "
    "also lag abrupt shifts from buying to selling."
)
GRID: dict[str, list[int | float]] = {
    "hours": [24, 36, 48, 60],
    "sign_mean": [0.05, 0.1, 0.15, 0.2],
}


def signal(df: pd.DataFrame, **params) -> np.ndarray:
    hours = int(params["hours"])
    sign_mean = float(params["sign_mean"])
    intrabar_return = df["close"] / df["open"] - 1.0
    pressure = np.sign(intrabar_return).rolling(hours).mean()
    drift = intrabar_return.rolling(hours).mean()
    return ((pressure > sign_mean) & (drift > 0.0)).to_numpy(dtype=float)
