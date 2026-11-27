from __future__ import annotations

import numpy as np
import pandas as pd

NAME: str = "slot_07"

THESIS: str = (
    "Extreme negative rolling z-scores identify price dislocations that stretch "
    "far beyond prevailing local return dispersion due to transient sell imbalances. "
    "Normalizing price deviations by rolling volatility adapts entry depth "
    "automatically across quiet and turbulent market environments. "
    "Emotionally reactive sellers and margin-constrained accounts dumping inventory "
    "at multi-sigma extremes transfer value to patient liquidity providers."
)

FAILS_WHEN: str = (
    "This strategy fails during structural regime breaks where volatility expands "
    "from a compressed base into a sustained directional selloff. "
    "Early entries triggered against low prior standard deviation suffer extended "
    "drawdowns before the rolling mean catches down to the lower price plateau."
)

GRID: dict[str, list[int | float]] = {
    "z_win": [24, 48, 72, 96],
    "entry_z": [2.0, 2.25, 2.5, 2.75],
}


def signal(df: pd.DataFrame, **params: int | float) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    z_win = int(params["z_win"])
    entry_z = float(params["entry_z"])
    warmup = z_win
    if n <= warmup:
        return np.zeros(n, dtype=np.float64)

    close = df["close"].astype(np.float64)
    mu = close.rolling(z_win, min_periods=z_win).mean()
    sd = close.rolling(z_win, min_periods=z_win).std(ddof=1)
    z_score = (close - mu) / sd.where(sd > 1e-12, np.nan)

    enter = (z_score < -entry_z).fillna(False).to_numpy(dtype=bool)
    exit_cond = (z_score >= 0.0).fillna(False).to_numpy(dtype=bool)

    raw = np.full(n, np.nan, dtype=np.float64)
    raw[enter] = 1.0
    raw[exit_cond] = 0.0
    raw[:warmup] = 0.0

    pos = pd.Series(raw, dtype=np.float64).ffill().fillna(0.0).to_numpy(dtype=np.float64)
    return np.where(pos > 0.5, 1.0, 0.0).astype(np.float64)
