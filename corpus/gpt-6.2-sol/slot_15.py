import numpy as np
import pandas as pd

NAME: str = "slot_15"
THESIS: str = (
    "An abrupt jump in realized volatility can prompt liquidity providers to reduce "
    "exposure, increasing the price impact of further forced sales. Traders who "
    "hold through the transition can bear losses while the market adjusts."
)
FAILS_WHEN: str = (
    "If volatility rises because of durable positive news, the rule cuts exposure "
    "while prices continue higher. In a prolonged turbulent regime the baseline "
    "can catch up, permitting reentry even while absolute volatility remains high."
)
GRID: dict[str, list[int | float]] = {
    "vol_hours": [12, 18, 24, 30],
    "spike_z": [1.0, 1.5, 2.0, 2.5],
}


def signal(df: pd.DataFrame, **params) -> np.ndarray:
    vol_hours = int(params["vol_hours"])
    spike_z = float(params["spike_z"])
    returns = np.log(df["close"]).diff()
    volatility = returns.rolling(vol_hours).std(ddof=0)
    reference = volatility.shift(1).rolling(120)
    ceiling = reference.mean() + spike_z * reference.std(ddof=0)
    return (volatility <= ceiling).to_numpy(dtype=float)
