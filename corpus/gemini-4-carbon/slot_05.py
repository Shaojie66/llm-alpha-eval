from __future__ import annotations

import numpy as np
import pandas as pd

NAME: str = "slot_05"

THESIS: str = (
    "Rolling volume-weighted average price represents the true average execution "
    "cost basis of active volume participants over the lookback horizon. "
    "When spot price holds comfortably above rolling VWAP by a safety buffer, "
    "recent buyers sit in profit and face minimal behavioral pressure to liquidate. "
    "Short-horizon liquidity suppliers fading order-flow imbalances against "
    "benchmark-pegged execution algorithms absorb the losses."
)

FAILS_WHEN: str = (
    "This strategy fails during high-volume distribution tops where heavy turnover "
    "pins rolling VWAP near cycle highs just prior to an air-pocket breakdown. "
    "Rotational chop around volume nodes also triggers costly entries and exits "
    "across the VWAP buffer zone."
)

GRID: dict[str, list[int | float]] = {
    "vwap_win": [72, 120, 168, 216, 264],
    "buffer_bps": [20, 40, 60, 80],
}


def signal(df: pd.DataFrame, **params: int | float) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    vwap_win = int(params["vwap_win"])
    buffer_bps = float(params["buffer_bps"])
    warmup = vwap_win
    if n <= warmup:
        return np.zeros(n, dtype=np.float64)

    close = df["close"].astype(np.float64)
    volume = df["volume"].astype(np.float64).clip(lower=0.0)

    pv_sum = (close * volume).rolling(vwap_win, min_periods=vwap_win).sum()
    vol_sum = volume.rolling(vwap_win, min_periods=vwap_win).sum()
    vwap = pv_sum / vol_sum.where(vol_sum > 1e-12, np.nan)

    buf = buffer_bps * 1e-4
    enter = (close > vwap * (1.0 + buf)).fillna(False).to_numpy(dtype=bool)
    exit_cond = (close < vwap * (1.0 + 0.5 * buf)).fillna(False).to_numpy(dtype=bool)

    raw = np.full(n, np.nan, dtype=np.float64)
    raw[enter] = 1.0
    raw[exit_cond] = 0.0
    raw[:warmup] = 0.0

    pos = pd.Series(raw, dtype=np.float64).ffill().fillna(0.0).to_numpy(dtype=np.float64)
    return np.where(pos > 0.5, 1.0, 0.0).astype(np.float64)
