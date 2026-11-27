"""OHLCV permutation generators for null-hypothesis testing.

`permute_bars`:
    Decomposes each bar from index `start` onward into four log-relative increments:
        gap = log(open[t] / close[t-1])
        hi  = log(high[t] / open[t])
        lo  = log(low[t]  / open[t])
        co  = log(close[t] / open[t])
    together with volume, then permutes intact bar tuples strictly within
    `(calendar_block, UTC hour:minute)` strata.

    Preserved under the null:
      - Exact single-bar OHLC geometry and valid high/low bounds.
      - Exact cumulative drift across every `block_days`-day calendar block
        (preventing permabull drift from being mistaken for directional alpha).
      - Multi-week volatility regimes and intraday UTC session seasonality.

    Destroyed under the null:
      - Intra-block bar ordering and short-horizon directional serial correlation.

`permute_bars_naive`:
    Global i.i.d. shuffle of relative bars across the entire suffix (`start:`).
    Included strictly as a negative control in `scripts/calibrate_null.py` to demonstrate
    how destroying volatility regimes inflates Type-I error on volatility-timing strategies.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _reconstruct_ohlcv(
    df: pd.DataFrame,
    start: int,
    c0: float,
    rel: np.ndarray,
    src: np.ndarray,
) -> pd.DataFrame:
    log_c = c0 + np.cumsum(rel[:, 0] + rel[:, 3])
    log_o = np.r_[c0, log_c[:-1]] + rel[:, 0]

    out = df.copy()
    tail = out.index[start:]
    out.loc[tail, "open"] = np.exp(log_o)
    out.loc[tail, "high"] = np.exp(log_o + rel[:, 1])
    out.loc[tail, "low"] = np.exp(log_o + rel[:, 2])
    out.loc[tail, "close"] = np.exp(log_c)
    out.loc[tail, "volume"] = df["volume"].to_numpy()[start:][src]
    return out


def permute_bars(
    df: pd.DataFrame,
    start: int,
    rng: np.random.Generator,
    block_days: int = 7,
) -> pd.DataFrame:
    """Permute OHLCV bars from `start` onward within `(block_days calendar block x UTC clock)` strata."""
    if not 1 <= start < len(df):
        raise ValueError(f"start must be in [1, {len(df)}), received {start}")
    o, h, lo, c = (np.log(df[k].to_numpy(dtype=float)[start - 1 :]) for k in ("open", "high", "low", "close"))
    rel = np.column_stack([o[1:] - c[:-1], h[1:] - o[1:], lo[1:] - o[1:], c[1:] - o[1:]])

    ts = pd.DatetimeIndex(df.index[start:])
    block = ((ts - ts[0]) // pd.Timedelta(days=block_days)).to_numpy()
    group = block * 10_000 + ts.hour.to_numpy() * 60 + ts.minute.to_numpy()

    src = np.arange(len(rel))
    order = np.argsort(group, kind="stable")
    bounds = np.flatnonzero(np.diff(group[order])) + 1
    for members in np.split(order, bounds):
        src[members] = rng.permutation(members)

    return _reconstruct_ohlcv(df, start, float(c[0]), rel[src], src)


def permute_bars_naive(
    df: pd.DataFrame,
    start: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Global i.i.d. shuffle of OHLCV relative bars from `start` onward (negative control baseline)."""
    if not 1 <= start < len(df):
        raise ValueError(f"start must be in [1, {len(df)}), received {start}")
    o, h, lo, c = (np.log(df[k].to_numpy(dtype=float)[start - 1 :]) for k in ("open", "high", "low", "close"))
    rel = np.column_stack([o[1:] - c[:-1], h[1:] - o[1:], lo[1:] - o[1:], c[1:] - o[1:]])
    src = rng.permutation(len(rel))
    return _reconstruct_ohlcv(df, start, float(c[0]), rel[src], src)
