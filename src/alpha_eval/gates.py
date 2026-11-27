"""Sequential four-gate falsification pipeline.

Gate 1 (In-Sample Scan + Parameter Plateau):
    Best grid Sharpe >= G1_MIN_SHARPE and median of +/-1 grid neighbors >= PLATEAU_RATIO * best.
Gate 2 (In-Sample Block-Hour Permutation):
    Re-optimizes the full parameter grid on `n_perms` permuted in-sample series; requires p < G2_MAX_P.
Gate 3 (Walk-Forward Out-of-Sample):
    Re-optimizes every STEP_DAYS over trailing TRAIN_YEARS; requires OOS Sharpe >= G3_MIN_SHARPE.
    Strategies that fail Gate 1 or Gate 2 NEVER reach Gate 3 and NEVER touch OOS data.
Gate 4 (Walk-Forward Out-of-Sample Permutation):
    Keeps the in-sample prefix real and permutes only the OOS suffix (`oos_start:`);
    re-runs the full walk-forward optimizer on every permuted trajectory and tests p < G4_MAX_P.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from alpha_eval.backtest import (
    PRIMARY_FEE,
    STRESS_FEE,
    annual_turnover,
    bar_returns,
    grid_combos,
    log_growth,
    max_drawdown,
    net_returns,
    position_matrix,
    sharpe,
)
from alpha_eval.contract import StrategySpec, load_strategy_from_source
from alpha_eval.data import interval_spec
from alpha_eval.permute import permute_bars, permute_bars_naive

IS_END = "2022-01-01"
POST_CUTOFF_START = "2025-01-01"
TRAIN_YEARS = 4
STEP_DAYS = 30

G1_MIN_SHARPE = 0.5
G1_SUSPICIOUS_SHARPE = 3.0
PLATEAU_RATIO = 0.5
G2_MAX_P = 0.01
G3_MIN_SHARPE = 0.3
G4_MAX_P_SHORT = 0.05
G4_MAX_P_LONG = 0.01


@dataclass(frozen=True)
class EvalConfig:
    """Immutable configuration for a single strategy evaluation."""

    interval: str = "1h"
    fee: float = PRIMARY_FEE
    stress_fee: float = STRESS_FEE
    n_perms: int = 1000
    seed: int = 0
    block_days: int = 7
    naive_permutation: bool = False
    is_end: str = IS_END
    train_years: int = TRAIN_YEARS
    step_days: int = STEP_DAYS
    workers: int = field(default_factory=lambda: max(1, (os.cpu_count() or 2) - 1))
    timeout_s: float = 20.0

    @property
    def bars_per_year(self) -> int:
        return interval_spec(self.interval).bars_per_year

    @property
    def bars_per_day(self) -> float:
        return interval_spec(self.interval).bars_per_day


@dataclass
class GateOutcome:
    """Complete record of a strategy's progression through Gates 1-4."""

    status: str  # "dead" | "candidate"
    died_at: str  # "" | "gate1_sharpe" | "gate1_plateau" | "gate2_perm" | "gate3_wf" | "gate4_perm"
    reason: str
    g1_best_sharpe: float
    g1_best_params: dict[str, Any]
    g1_plateau_median: float
    g1_plateau_ratio: float
    g1_suspicious: bool
    g2_p: float | None = None
    g3_wf_sharpe: float | None = None
    g3_wf_sharpe_stress: float | None = None
    g3_wf_sharpe_post2025: float | None = None
    g3_wf_multiple: float | None = None
    g3_bh_sharpe: float | None = None
    g3_bh_multiple: float | None = None
    g3_max_drawdown: float | None = None
    g3_annual_turnover: float | None = None
    g3_unique_param_picks: int | None = None
    g4_p: float | None = None
    g4_threshold: float | None = None
    touched_oos: bool = False


def p_value(real: float, fakes: np.ndarray) -> float:
    """Conservative Monte Carlo p-value treating numerical ties as favoring the null."""
    tie = 1e-9 * max(1.0, abs(real))
    return float((1 + int(np.sum(fakes >= real - tie))) / (1 + len(fakes)))


def g4_threshold(oos_years: float) -> float:
    return G4_MAX_P_LONG if oos_years >= 2.0 else G4_MAX_P_SHORT


def insample_scan(spec: StrategySpec, df: pd.DataFrame, cfg: EvalConfig) -> np.ndarray:
    """Return annualized simple-return Sharpe for every grid combo (`nan` for invalid combos)."""
    P, ok = position_matrix(spec, df, timeout_s=cfg.timeout_s)
    net = net_returns(P, bar_returns(df["close"].to_numpy()), cfg.fee)
    S = sharpe(net, cfg.bars_per_year).astype(float)
    S[~ok] = np.nan
    return S


def plateau(spec: StrategySpec, sharpes: np.ndarray) -> tuple[bool, float, float]:
    """Check whether the +/-1 neighbor shell around the grid optimum holds a robust plateau."""
    shape = tuple(len(v) for v in spec.grid.values())
    grid_s = sharpes.reshape(shape)
    best_val = float(np.nanmax(sharpes))
    best_idx = np.unravel_index(int(np.nanargmax(sharpes)), shape)

    neighbors: list[float] = []
    for off in np.ndindex(*(3,) * len(shape)):
        delta = np.array(off) - 1
        if not delta.any():
            continue
        coord = np.array(best_idx) + delta
        if (coord < 0).any() or (coord >= np.array(shape)).any():
            continue
        val = float(grid_s[tuple(coord)])
        if not np.isnan(val):
            neighbors.append(val)

    if not neighbors:
        return False, float("nan"), float("nan")
    med = float(np.median(neighbors))
    ratio = med / best_val if best_val > 0 else float("nan")
    return (med > 0.0 and med >= PLATEAU_RATIO * best_val), med, ratio


def walk_forward(
    spec: StrategySpec,
    df: pd.DataFrame,
    oos_start: int,
    cfg: EvalConfig,
    fee: float | None = None,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Rolling walk-forward optimization from `oos_start` onward.

    Returns `(oos_net_returns, oos_positions, chosen_param_indices)`.
    """
    use_fee = cfg.fee if fee is None else fee
    train = int(round(cfg.train_years * cfg.bars_per_year))
    step = max(1, int(round(cfg.step_days * cfg.bars_per_day)))

    P, ok = position_matrix(spec, df, timeout_s=cfg.timeout_s)
    r = bar_returns(df["close"].to_numpy())
    R = net_returns(P, r, use_fee)

    c1 = np.vstack([np.zeros(R.shape[1]), np.cumsum(R, axis=0)])
    c2 = np.vstack([np.zeros(R.shape[1]), np.cumsum(R * R, axis=0)])

    pos = np.zeros(len(df), dtype=float)
    chosen: list[int] = []
    for t0 in range(oos_start, len(df), step):
        a = max(0, t0 - train)
        n = t0 - a
        mu = (c1[t0] - c1[a]) / n
        var = np.maximum((c2[t0] - c2[a]) / n - mu * mu, 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            sh = np.where(var > 0.0, mu / np.sqrt(var), -np.inf)
        sh[~ok] = -np.inf
        j = int(np.argmax(sh))
        chosen.append(j)
        pos[t0 : t0 + step] = P[t0 : t0 + step, j]

    oos_net = net_returns(pos, r, use_fee)[oos_start:]
    return oos_net, pos[oos_start:], chosen


def buy_and_hold(df: pd.DataFrame, start: int = 0, fee: float = PRIMARY_FEE) -> np.ndarray:
    """Buy-and-hold benchmark aligned bar-for-bar with `walk_forward` from `start`."""
    pos = np.zeros(len(df), dtype=float)
    pos[start:] = 1.0
    return net_returns(pos, bar_returns(df["close"].to_numpy()), fee)[start:]


# ---------- Multiprocessing permutation workers ----------

_WORKER_STATE: dict[str, Any] = {}


def _init_worker(source: str, name: str, df: pd.DataFrame, cfg: EvalConfig, start: int) -> None:
    spec = load_strategy_from_source(source, fallback_name=name)
    _WORKER_STATE.clear()
    _WORKER_STATE.update(spec=spec, df=df, cfg=cfg, start=start)


def _permute_one(df: pd.DataFrame, start: int, rng: np.random.Generator, cfg: EvalConfig) -> pd.DataFrame:
    if cfg.naive_permutation:
        return permute_bars_naive(df, start, rng)
    return permute_bars(df, start, rng, block_days=cfg.block_days)


def _perm_insample_worker(i: int) -> float:
    spec: StrategySpec = _WORKER_STATE["spec"]
    df: pd.DataFrame = _WORKER_STATE["df"]
    cfg: EvalConfig = _WORKER_STATE["cfg"]
    rng = np.random.default_rng([cfg.seed, 2, i])
    fake = _permute_one(df, 1, rng, cfg)
    return float(np.nanmax(insample_scan(spec, fake, cfg)))


def _perm_walkforward_worker(i: int) -> float:
    spec: StrategySpec = _WORKER_STATE["spec"]
    df: pd.DataFrame = _WORKER_STATE["df"]
    cfg: EvalConfig = _WORKER_STATE["cfg"]
    start: int = _WORKER_STATE["start"]
    rng = np.random.default_rng([cfg.seed, 4, i])
    fake = _permute_one(df, start, rng, cfg)
    wf_net, _, _ = walk_forward(spec, fake, start, cfg)
    return float(sharpe(wf_net, cfg.bars_per_year))


def _run_permutations(
    spec: StrategySpec,
    df: pd.DataFrame,
    cfg: EvalConfig,
    start: int,
    worker_fn: Callable[[int], float],
) -> np.ndarray:
    if cfg.workers <= 1 or cfg.n_perms < 20:
        _WORKER_STATE.clear()
        _WORKER_STATE.update(spec=spec, df=df, cfg=cfg, start=start)
        return np.array([worker_fn(i) for i in range(cfg.n_perms)], dtype=float)

    chunk = max(1, cfg.n_perms // (4 * cfg.workers))
    with ProcessPoolExecutor(
        max_workers=cfg.workers,
        initializer=_init_worker,
        initargs=(spec.source, spec.name, df, cfg, start),
    ) as pool:
        return np.array(list(pool.map(worker_fn, range(cfg.n_perms), chunksize=chunk)), dtype=float)


def insample_permutation(
    spec: StrategySpec,
    is_df: pd.DataFrame,
    real_best: float,
    cfg: EvalConfig,
) -> tuple[float, np.ndarray]:
    fakes = _run_permutations(spec, is_df, cfg, 1, _perm_insample_worker)
    return p_value(real_best, fakes), fakes


def walkforward_permutation(
    spec: StrategySpec,
    df: pd.DataFrame,
    oos_start: int,
    real_wf: float,
    cfg: EvalConfig,
) -> tuple[float, np.ndarray]:
    fakes = _run_permutations(spec, df, cfg, oos_start, _perm_walkforward_worker)
    return p_value(real_wf, fakes), fakes


def evaluate_strategy(spec: StrategySpec, df: pd.DataFrame, cfg: EvalConfig) -> GateOutcome:
    """Run Gates 1-4 sequentially on a causal, sandbox-validated strategy."""
    is_df = df[df.index < cfg.is_end]
    oos_start = len(is_df)
    if oos_start < 100 or oos_start >= len(df):
        raise ValueError(f"Invalid IS/OOS split at {cfg.is_end}: is_bars={oos_start}, total={len(df)}")

    combos = grid_combos(spec.grid)
    S = insample_scan(spec, is_df, cfg)
    best_idx = int(np.nanargmax(S))
    best_sharpe = float(S[best_idx])
    ok_plat, plat_med, plat_ratio = plateau(spec, S)
    suspicious = best_sharpe > G1_SUSPICIOUS_SHARPE

    base = GateOutcome(
        status="dead",
        died_at="",
        reason="",
        g1_best_sharpe=best_sharpe,
        g1_best_params=combos[best_idx],
        g1_plateau_median=plat_med,
        g1_plateau_ratio=plat_ratio,
        g1_suspicious=suspicious,
    )

    # Gate 1
    if best_sharpe < G1_MIN_SHARPE:
        base.died_at = "gate1_sharpe"
        base.reason = f"IS best Sharpe {best_sharpe:.3f} < {G1_MIN_SHARPE}"
        return base
    if not ok_plat:
        base.died_at = "gate1_plateau"
        base.reason = (
            f"Spiky optimum: neighbor median {plat_med:.3f} < {PLATEAU_RATIO:.0%} of {best_sharpe:.3f}"
        )
        return base

    # Gate 2
    p2, _ = insample_permutation(spec, is_df, best_sharpe, cfg)
    base.g2_p = p2
    if p2 >= G2_MAX_P:
        base.died_at = "gate2_perm"
        base.reason = f"IS permutation p={p2:.4f} >= {G2_MAX_P}"
        return base

    # Gate 3 (OOS touched here for the first time)
    base.touched_oos = True
    wf_net, wf_pos, chosen = walk_forward(spec, df, oos_start, cfg, fee=cfg.fee)
    wf_stress, _, _ = walk_forward(spec, df, oos_start, cfg, fee=cfg.stress_fee)
    hold_net = buy_and_hold(df, oos_start, fee=cfg.fee)

    wf_sh = float(sharpe(wf_net, cfg.bars_per_year))
    wf_stress_sh = float(sharpe(wf_stress, cfg.bars_per_year))
    bh_sh = float(sharpe(hold_net, cfg.bars_per_year))

    oos_idx = df.index[oos_start:]
    post_mask = oos_idx >= pd.Timestamp(POST_CUTOFF_START, tz="UTC")
    post_sh = float(sharpe(wf_net[post_mask], cfg.bars_per_year)) if int(post_mask.sum()) >= 500 else None

    base.g3_wf_sharpe = wf_sh
    base.g3_wf_sharpe_stress = wf_stress_sh
    base.g3_wf_sharpe_post2025 = post_sh
    base.g3_wf_multiple = float(np.exp(log_growth(wf_net).sum()))
    base.g3_bh_sharpe = bh_sh
    base.g3_bh_multiple = float(np.exp(log_growth(hold_net).sum()))
    base.g3_max_drawdown = max_drawdown(wf_net)
    base.g3_annual_turnover = annual_turnover(wf_pos, cfg.bars_per_year)
    base.g3_unique_param_picks = len(set(chosen))

    if wf_sh < G3_MIN_SHARPE:
        base.died_at = "gate3_wf"
        base.reason = f"Walk-forward OOS Sharpe {wf_sh:.3f} < {G3_MIN_SHARPE}"
        return base

    # Gate 4
    oos_years = (len(df) - oos_start) / float(cfg.bars_per_year)
    thr = g4_threshold(oos_years)
    p4, _ = walkforward_permutation(spec, df, oos_start, wf_sh, cfg)
    base.g4_p = p4
    base.g4_threshold = thr

    if p4 >= thr:
        base.died_at = "gate4_perm"
        base.reason = f"Walk-forward permutation p={p4:.4f} >= {thr}"
        return base

    base.status = "candidate"
    base.reason = "Passed Gates 1-4; pending batch BH FDR adjustment"
    return base
