from __future__ import annotations

import numpy as np
import pandas as pd

NAME: str = "slot_15"

THESIS: str = (
    "Abrupt spikes in realized volatility relative to its own trailing distribution "
    "signal market-maker spread widening and systemic margin-call cascades. "
    "Stepping to cash when volatility-of-volatility surges sidesteps secondary "
    "liquidation waves before returning once dispersion stabilizes near baseline. "
    "Slow-moving leveraged funds bound by lagged risk models liquidate into the "
    "turbulence on the losing side."
)

FAILS_WHEN: str = (
    "This hypothesis fails during grinding low-volatility bear markets where "
    "prices bleed steadily downward without triggering abrupt volatility spikes. "
    "Staying invested across calm downward drift accumulates steady losses while "
    "the regime-stability filter remains inactive."
)

GRID: dict[str, list[int | float]] = {
    "base_win": [120, 192, 264, 336],
    "spike_z": [1.5, 2.0, 2.5, 3.0],
}


def signal(df: pd.DataFrame, **params: int | float) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    base_win = int(params["base_win"])
    spike_z = float(params["spike_z"])
    rv_win = 24
    warmup = rv_win + base_win + 1
    if n <= warmup:
        return np.zeros(n, dtype=np.float64)

    close = df["close"].astype(np.float64).clip(lower=1e-12)
    log_ret = np.log(close).diff()

    rv = log_ret.rolling(rv_win, min_periods=rv_win).std(ddof=1)
    rv_mean = rv.rolling(base_win, min_periods=base_win).mean()
    rv_std = rv.rolling(base_win, min_periods=base_win).std(ddof=1)
    vov_z = (rv - rv_mean) / rv_std.where(rv_std > 1e-12, np.nan)

    enter = (vov_z <= 0.5).fillna(False).to_numpy(dtype=bool)
    exit_cond = (vov_z > spike_z).fillna(False).to_numpy(dtype=bool)

    raw = np.full(n, np.nan, dtype=np.float64)
    raw[enter] = 1.0
    raw[exit_cond] = 0.0
    raw[:warmup] = 0.0

    pos = pd.Series(raw, dtype=np.float64).ffill().fillna(0.0).to_numpy(dtype=np.float64)
    return np.where(pos > 0.5, 1.0, 0.0).astype(np.float64)
