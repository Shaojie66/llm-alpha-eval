"""Deterministic execution accounting, simple-return Sharpe, and prefix-invariance causality oracle.

Execution conventions:
- Binary spot long-flat positions: `pos[t] in {0.0, 1.0}`.
- Strict 1-bar execution delay: `pos[t]` decided at bar `t` close is held over bar `t+1`
  and earns simple return `r[t+1] = close[t+1] / close[t] - 1`.
- Exact multiplicative turnover fee:
      net[t] = (1 - fee * |held[t] - held[t-1]|) * (1 + held[t] * r[t]) - 1
- Sharpe ratio is computed strictly on net simple returns (never log returns) to avoid
  the `-sigma^2 / 2` volatility-drag distortion that falsely rewards low-volatility timing.
"""

from __future__ import annotations

import itertools
import signal
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from alpha_eval.contract import ContractError, StrategySpec

PRIMARY_FEE = 0.001  # 10 bps one-way (liquid spot exchange benchmark)
STRESS_FEE = 0.008  # 80 bps one-way (high-friction retail taker stress test)


class StrategyTimeoutError(TimeoutError):
    """Raised when a generated strategy exceeds its execution budget."""


@contextmanager
def _wall_timeout(seconds: float):  # type: ignore[no-untyped-def]
    if seconds <= 0 or not hasattr(signal, "SIGALRM"):
        yield
        return

    def _handler(_signum: int, _frame: Any) -> None:
        raise StrategyTimeoutError(f"Strategy execution exceeded {seconds:.1f}s timeout")

    prev_handler = signal.getsignal(signal.SIGALRM)
    signal.signal(signal.SIGALRM, _handler)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, prev_handler)


def bar_returns(close: np.ndarray) -> np.ndarray:
    """Close-to-close simple returns with r[0] = 0."""
    c = np.asarray(close, dtype=float)
    r = np.zeros(len(c), dtype=float)
    r[1:] = c[1:] / c[:-1] - 1.0
    return r


def net_returns(pos: np.ndarray, r: np.ndarray, fee: float = PRIMARY_FEE) -> np.ndarray:
    """Compute exact per-bar net simple returns for 1D (n,) or 2D (n, k) binary positions."""
    p = np.asarray(pos, dtype=float)
    if not np.isfinite(p).all() or not np.isin(p, (0.0, 1.0)).all():
        raise ValueError("Positions must be finite binary values in {0.0, 1.0} (long-flat spot only)")
    pos2 = p.reshape(len(p), -1)
    held = np.zeros_like(pos2)
    held[1:] = pos2[:-1]
    traded = np.zeros_like(held)
    traded[1:] = np.abs(held[1:] - held[:-1])
    net = (1.0 - fee * traded) * (1.0 + held * r[:, None]) - 1.0
    return net.reshape(p.shape)


def log_growth(net: np.ndarray) -> np.ndarray:
    """Convert net simple returns to additive log wealth increments."""
    return np.log1p(np.maximum(net, -0.9999))


def sharpe(x: np.ndarray, bars_per_year: int, axis: int = 0) -> np.ndarray:
    """Annualized Sharpe ratio on net simple returns."""
    mu = x.mean(axis=axis)
    sd = x.std(axis=axis)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(sd > 0.0, mu / sd * np.sqrt(float(bars_per_year)), 0.0)
    return out


def max_drawdown(net: np.ndarray) -> float:
    """Maximum peak-to-trough drawdown (returned as a negative fraction in [-1, 0])."""
    if len(net) == 0:
        return 0.0
    equity = np.exp(np.cumsum(log_growth(net)))
    peaks = np.maximum.accumulate(np.r_[1.0, equity])[1:]
    return float(np.min(equity / peaks - 1.0))


def annual_turnover(pos: np.ndarray, bars_per_year: int) -> float:
    """Annualized one-way position flips."""
    if len(pos) <= 1:
        return 0.0
    flips = float(np.sum(np.abs(np.diff(pos))))
    years = len(pos) / float(bars_per_year)
    return flips / years if years > 0 else 0.0


def grid_combos(grid: Mapping[str, Sequence[Any]]) -> list[dict[str, Any]]:
    keys = list(grid)
    return [dict(zip(keys, vals, strict=True)) for vals in itertools.product(*(grid[k] for k in keys))]


def position_matrix(
    spec: StrategySpec,
    df: pd.DataFrame,
    timeout_s: float = 20.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate every parameter combination in `spec.grid` and return `(P, valid_mask)`."""
    combos = grid_combos(spec.grid)
    n = len(df)
    P = np.zeros((n, len(combos)), dtype=float)
    ok = np.ones(len(combos), dtype=bool)

    try:
        with _wall_timeout(timeout_s):
            for j, params in enumerate(combos):
                if spec.valid_fn is not None:
                    if not bool(spec.valid_fn(**params)):
                        ok[j] = False
                        continue
                # Pass a defensive copy so strategies cannot mutate the shared DataFrame.
                raw = spec.signal_fn(df.copy(deep=False), **params)
                arr = np.asarray(raw, dtype=float)
                if arr.shape != (n,):
                    raise ContractError(
                        "contract_error",
                        f"{spec.name}.signal returned shape {arr.shape}, expected ({n},)",
                    )
                if not np.isfinite(arr).all() or not np.isin(arr, (0.0, 1.0)).all():
                    raise ContractError(
                        "contract_error",
                        f"{spec.name}.signal must return finite binary 0/1 positions only",
                    )
                P[:, j] = arr
    except StrategyTimeoutError as exc:
        raise ContractError("runtime_timeout", str(exc)) from exc
    except ContractError:
        raise
    except Exception as exc:
        raise ContractError(
            "runtime_error", f"{spec.name}.signal raised {type(exc).__name__}: {exc}"
        ) from exc

    if not ok.any():
        raise ContractError("contract_error", f"{spec.name}.valid() rejected every grid combination")
    return P, ok


@dataclass(frozen=True)
class CausalCheckResult:
    """Structured result of randomized prefix-invariance causality testing."""

    passed: bool
    n_cuts_checked: int
    first_failing_bar: int | None = None
    cut_bar: int | None = None
    failing_params: dict[str, Any] | None = None
    max_abs_diff: float = 0.0
    static_leak_tags: tuple[str, ...] = ()


def check_causal(
    spec: StrategySpec,
    is_df: pd.DataFrame,
    n_cuts: int = 25,
    seed: int = 0,
    timeout_s: float = 30.0,
) -> CausalCheckResult:
    """Randomized prefix-invariance oracle for detecting look-ahead leakage.

    Computes positions on `is_df` and on `n_cuts` random prefixes `is_df.iloc[:m]`.
    Any mismatch `Pm != P[:m]` proves `signal()` used future bars beyond index `t`.
    Must be invoked strictly on in-sample data (`is_df`) to preserve OOS hygiene.
    """
    P, ok = position_matrix(spec, is_df, timeout_s=timeout_s)
    combos = grid_combos(spec.grid)
    low = max(10, len(is_df) // 10)
    high = len(is_df)
    k = min(n_cuts, max(1, high - low))
    rng = np.random.default_rng(seed)
    cuts = np.sort(rng.choice(np.arange(low, high), size=k, replace=False))

    checked = 0
    for m in cuts:
        m_int = int(m)
        Pm, ok_m = position_matrix(spec, is_df.iloc[:m_int], timeout_s=timeout_s)
        checked += 1
        valid_cols = ok & ok_m
        diff = np.abs(Pm[:, valid_cols] - P[:m_int, valid_cols])
        bad = np.argwhere(diff > 0.0)
        if len(bad):
            t_idx, col_rel = int(bad[0][0]), int(bad[0][1])
            col_abs = int(np.flatnonzero(valid_cols)[col_rel])
            return CausalCheckResult(
                passed=False,
                n_cuts_checked=checked,
                first_failing_bar=t_idx,
                cut_bar=m_int,
                failing_params=combos[col_abs],
                max_abs_diff=float(diff.max()),
                static_leak_tags=spec.static_leak_tags,
            )

    return CausalCheckResult(
        passed=True,
        n_cuts_checked=checked,
        static_leak_tags=spec.static_leak_tags,
    )
