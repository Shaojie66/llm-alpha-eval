from __future__ import annotations

import numpy as np
import pandas as pd

NAME: str = "slot_11"

THESIS: str = (
    "Liquid risky assets earn steady positive risk premia during calm volatility "
    "regimes when leverage constraints and value-at-risk limits remain slack. "
    "Volatility clustering ensures that transitions into high realized turbulence "
    "persist and coincide with forced institutional de-risking and negative drift. "
    "Static buy-and-hold participants and risk-insensitive leveraged longs who "
    "absorb liquidation drawdowns during volatility spikes sit on the losing side."
)

FAILS_WHEN: str = (
    "This strategy fails during explosive V-bottom recoveries and high-volatility "
    "melt-up rallies where outsized upside returns materialize while realized "
    "volatility remains elevated. Sitting in cash during turbulent rebounds "
    "sacrifices the steepest early recovery legs."
)

GRID: dict[str, list[int | float]] = {
    "vol_win": [24, 48, 72, 96],
    "vol_mult": [0.875, 1.0, 1.125, 1.25],
}


def signal(df: pd.DataFrame, **params: int | float) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    vol_win = int(params["vol_win"])
    vol_mult = float(params["vol_mult"])
    base_win = 288
    warmup = vol_win + base_win + 1
    if n <= warmup:
        return np.zeros(n, dtype=np.float64)

    close = df["close"].astype(np.float64).clip(lower=1e-12)
    log_ret = np.log(close).diff()

    rv_fast = log_ret.rolling(vol_win, min_periods=vol_win).std(ddof=1)
    rv_base = rv_fast.rolling(base_win, min_periods=base_win).mean()

    enter_cond = (rv_fast <= vol_mult * rv_base) & (rv_base > 1e-12)
    enter = enter_cond.fillna(False).to_numpy(dtype=bool)
    exit_cond = (
        (rv_fast > (vol_mult + 0.125) * rv_base).fillna(False).to_numpy(dtype=bool)
    )

    raw = np.full(n, np.nan, dtype=np.float64)
    raw[enter] = 1.0
    raw[exit_cond] = 0.0
    raw[:warmup] = 0.0

    pos = pd.Series(raw, dtype=np.float64).ffill().fillna(0.0).to_numpy(dtype=np.float64)
    return np.where(pos > 0.5, 1.0, 0.0).astype(np.float64)
