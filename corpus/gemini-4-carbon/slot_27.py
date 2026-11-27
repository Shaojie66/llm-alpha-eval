from __future__ import annotations

import math

import numpy as np
import pandas as pd

NAME: str = "slot_27"

THESIS: str = (
    "Allocating capital when annualized trailing return-to-volatility exceeds a "
    "strict positive hurdle aligns spot exposure with risk-parity and CTA inflows. "
    "High realized Sharpe regimes reflect orderly institutional accumulation "
    "where positive drift comfortably compensates for unit return variance. "
    "Unconditional momentum buyers who chase raw returns without penalizing "
    "explosive variance suffer poor risk-adjusted payoffs on the losing side."
)

FAILS_WHEN: str = (
    "This hypothesis fails when quiet low-volatility uptrends suddenly gap down "
    "on exogenous shocks after pushing trailing Sharpe ratios above the entry bar. "
    "Noisy sideways regimes with occasional drift bursts also generate late "
    "entries that unwind back to zero before covering transaction costs."
)

GRID: dict[str, list[int | float]] = {
    "sharpe_win": [96, 168, 240, 312],
    "hurdle_sharpe": [1.0, 1.5, 2.0, 2.5],
}


def signal(df: pd.DataFrame, **params: int | float) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    sharpe_win = int(params["sharpe_win"])
    hurdle_sharpe = float(params["hurdle_sharpe"])
    warmup = sharpe_win + 1
    if n <= warmup:
        return np.zeros(n, dtype=np.float64)

    close = df["close"].astype(np.float64)
    ret = close.pct_change()

    mu = ret.rolling(sharpe_win, min_periods=sharpe_win).mean()
    sd = ret.rolling(sharpe_win, min_periods=sharpe_win).std(ddof=1)
    ann_sharpe = (mu / sd.where(sd > 1e-12, np.nan)) * math.sqrt(8760.0)

    enter = (ann_sharpe > hurdle_sharpe).fillna(False).to_numpy(dtype=bool)
    exit_cond = (ann_sharpe <= 0.0).fillna(False).to_numpy(dtype=bool)

    raw = np.full(n, np.nan, dtype=np.float64)
    raw[enter] = 1.0
    raw[exit_cond] = 0.0
    raw[:warmup] = 0.0

    pos = pd.Series(raw, dtype=np.float64).ffill().fillna(0.0).to_numpy(dtype=np.float64)
    return np.where(pos > 0.5, 1.0, 0.0).astype(np.float64)
