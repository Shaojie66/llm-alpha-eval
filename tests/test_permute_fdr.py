"""Tests for block-hour OHLCV permutation, statistical power, BH FDR, and N=1 vignette math."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alpha_eval.contract import load_strategy_from_source
from alpha_eval.data import returns_to_ohlc, sim_ar1_momentum
from alpha_eval.fdr import apply_batch_bh, bh_qvalues
from alpha_eval.gates import EvalConfig, insample_permutation, insample_scan, p_value
from alpha_eval.permute import permute_bars
from vignettes.n1_analog_identifiability import fit_warp_profile, template_peak_month


def test_block_hour_permutation_preserves_block_endpoints_and_diurnal_strata() -> None:
    rng = np.random.default_rng(3)
    df = returns_to_ohlc(rng.normal(0.0, 0.01, 3000))
    start = 1000
    fake = permute_bars(df, start, np.random.default_rng(4), block_days=7)

    assert fake.iloc[:start].equals(df.iloc[:start])
    ends = np.arange(start - 1 + 168, len(df), 168)
    assert np.allclose(fake["close"].to_numpy()[ends], df["close"].to_numpy()[ends])
    assert np.isclose(fake["close"].iloc[-1], df["close"].iloc[-1])
    assert (fake["high"] >= fake[["open", "close"]].max(axis=1) * (1.0 - 1e-12)).all()
    assert (fake["low"] <= fake[["open", "close"]].min(axis=1) * (1.0 + 1e-12)).all()

    for hour in range(24):
        sel = pd.DatetimeIndex(df.index).hour == hour
        body_fake = np.sort(np.log((fake["close"] / fake["open"]).to_numpy(dtype=float))[sel])
        body_real = np.sort(np.log((df["close"] / df["open"]).to_numpy(dtype=float))[sel])
        assert np.allclose(body_fake, body_real)


def test_permutation_power_detects_planted_ar1_and_rejects_random_walk() -> None:
    src = """
import numpy as np
import pandas as pd

NAME = "tiny_mom"
THESIS = "Short-horizon return persistence."
FAILS_WHEN = "Zero serial correlation."
GRID = {"n": [1, 2, 3, 4]}

def signal(df: pd.DataFrame, n: int) -> np.ndarray:
    r = np.log(df["close"]).diff().fillna(0.0)
    return (r.rolling(n, min_periods=1).sum().to_numpy() > 0.0).astype(float)
"""
    spec = load_strategy_from_source(src)
    cfg = EvalConfig(interval="1h", fee=0.0, n_perms=60, workers=1, seed=0)

    df_sig = returns_to_ohlc(sim_ar1_momentum(6000, np.random.default_rng(8), phi=0.15))
    best_sig = float(np.nanmax(insample_scan(spec, df_sig, cfg)))
    p_sig, _ = insample_permutation(spec, df_sig, best_sig, cfg)
    assert p_sig < 0.05

    df_null = returns_to_ohlc(np.random.default_rng(9).normal(0.0, 0.01, 6000))
    best_null = float(np.nanmax(insample_scan(spec, df_null, cfg)))
    p_null, _ = insample_permutation(spec, df_null, best_null, cfg)
    assert p_null > 0.05


def test_numerical_ties_and_bh_order_independence() -> None:
    assert p_value(1.0, np.array([1.0 - 1e-13] * 99)) == 1.0
    q = bh_qvalues(np.array([0.01, 0.04, 0.03, 0.20]))
    assert np.allclose(q, [0.04, 0.04 * 4 / 3, 0.04 * 4 / 3, 0.20])

    rows_a = [
        {"id": "x", "touched_oos": True, "status": "candidate", "g4_p": 0.008, "g4_threshold": 0.01},
        {"id": "y", "touched_oos": True, "status": "dead", "g4_p": None, "g4_threshold": 0.01},
    ]
    rows_b = list(reversed(rows_a))
    out_a = {r["id"]: (r["bh_q"], r["fdr_survivor"]) for r in apply_batch_bh(rows_a)}
    out_b = {r["id"]: (r["bh_q"], r["fdr_survivor"]) for r in apply_batch_bh(rows_b)}
    assert out_a == out_b
    assert out_a["x"][0] == pytest.approx(0.016)
    assert out_a["x"][1] is False


def test_n1_vignette_exact_recovery_on_synthetic_piecewise_bubble() -> None:
    t = np.arange(101, dtype=float)
    log_v = np.piecewise(
        t,
        [t <= 40, (t > 40) & (t <= 65), t > 65],
        [
            lambda x: np.log(5.0) * (x / 40.0),
            lambda x: np.log(5.0) + (np.log(1.5) - np.log(5.0)) * ((x - 40.0) / 25.0),
            lambda x: np.log(1.5) + (np.log(3.0) - np.log(1.5)) * ((x - 65.0) / 35.0),
        ],
    )
    template = pd.Series(np.exp(log_v), index=np.arange(101))
    assert template_peak_month(template) == 40

    k = np.arange(21)
    target = pd.Series(template.iloc[2 * k].to_numpy(dtype=float), index=k)
    fit = fit_warp_profile(target, template, "power", t_max=80.0)
    assert fit.best_shape == pytest.approx(1.0)
    assert fit.best_t_now == pytest.approx(40.0)
    assert fit.best_rmse == pytest.approx(0.0, abs=1e-10)
