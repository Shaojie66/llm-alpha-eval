"""Methodological Appendix: Scale-Warp Non-Identifiability in N = 1 Macro Historical Analogies.

While high-frequency strategies (N ~ 10^4 bars) can be falsified via block-hour permutation
and Benjamini-Hochberg FDR controls, macro regime narratives (e.g., fitting the 2022-2026
AI equity cycle onto the 1995-2000 Dot-Com Nasdaq template) have an effective sample size
of N = 1 episode.

This standalone vignette proves two mathematical failure modes of N = 1 time-warped overlays:
  1. Profile-RMSE non-identifiability: under smooth 2-parameter monotone time warps
     t(k) = t_now * g(k; theta) / g(K; theta), a wide flat RMSE valley spans BOTH
     pre-peak and post-peak template dates, yielding opposite forward crash trajectories
     from nearly indistinguishable historical fits.
  2. Rolling-cutoff stopping-time drift: truncating the observed prefix at K in [30..48]
     months flips the implied "current template position" across the historical peak.

Usage:
    uv run python vignettes/n1_analog_identifiability.py
"""

from __future__ import annotations

import argparse
import io
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FRED_NASDAQ_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=NASDAQCOM"
DEFAULT_CACHE = ROOT / "data" / "vignette" / "NASDAQCOM.csv"

TEMPLATE_ANCHOR = "1995-08"
TARGET_ANCHOR = "2022-11"
TEMPLATE_BUBBLE_END = "2005-12"

WarpFn = Callable[[np.ndarray | float, float], np.ndarray]


def _linear_warp(k: np.ndarray | float, _shape: float) -> np.ndarray:
    return np.asarray(k, dtype=float)


def _power_warp(k: np.ndarray | float, power: float) -> np.ndarray:
    return np.asarray(k, dtype=float) ** power


def _exp_warp(k: np.ndarray | float, tau: float) -> np.ndarray:
    return np.expm1(np.asarray(k, dtype=float) / tau)


def _log_warp(k: np.ndarray | float, tau: float) -> np.ndarray:
    return np.log1p(np.asarray(k, dtype=float) / tau)


WARP_FAMILIES: dict[str, tuple[WarpFn, np.ndarray]] = {
    "linear": (_linear_warp, np.array([1.0])),
    "power": (_power_warp, np.round(np.arange(0.5, 2.501, 0.05), 2)),
    "exp_accel": (_exp_warp, np.array([6, 9, 12, 18, 24, 36, 48, 72, 96, 144, 240.0])),
    "log_decel": (_log_warp, np.array([1, 2, 3, 6, 9, 12, 18, 24, 36, 48, 72, 96, 144, 240.0])),
}


@dataclass(frozen=True)
class WarpFit:
    family: str
    best_shape: float
    best_t_now: float
    best_rmse: float
    t_grid: np.ndarray
    profile_rmse: np.ndarray
    band_low_t: float
    band_high_t: float


def load_fred_nasdaq(cache_path: Path = DEFAULT_CACHE, refresh: bool = False) -> pd.Series:
    """Download and cache public daily FRED NASDAQCOM index series."""
    if refresh or not cache_path.exists():
        proc = subprocess.run(
            ["curl", "-4", "-fsSL", "--max-time", "25", FRED_NASDAQ_URL],
            check=True,
            capture_output=True,
        )
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_bytes(proc.stdout)
    raw = pd.read_csv(io.BytesIO(cache_path.read_bytes()), na_values=["."])
    vals = pd.to_numeric(raw.iloc[:, 1], errors="coerce")
    s = pd.Series(vals.to_numpy(dtype=float), index=pd.to_datetime(raw.iloc[:, 0])).dropna()
    return s.sort_index()


def monthly_close(daily: pd.Series) -> pd.Series:
    return daily.groupby(pd.DatetimeIndex(daily.index).to_period("M")).last()


def normalized_monthly_path(monthly: pd.Series, anchor: str) -> pd.Series:
    """Normalize monthly series to 1.0 at `anchor`; enforce continuous monthly periods."""
    anchor_p = pd.Period(anchor, "M")
    sub = monthly[monthly.index >= anchor_p]
    if len(sub) == 0 or sub.index[0] != anchor_p:
        raise ValueError(f"Missing anchor month {anchor}")
    idx = pd.PeriodIndex(sub.index, freq="M")
    if len(idx) > 1:
        steps = np.array([(b - a).n for a, b in zip(idx[:-1], idx[1:], strict=True)])
        if np.any(steps != 1):
            raise ValueError(f"Discontinuous monthly series starting at {anchor}")
    offsets = np.array([(p - anchor_p).n for p in idx], dtype=int)
    return pd.Series(sub.to_numpy(dtype=float) / float(sub.iloc[0]), index=offsets)


def template_interp(template: pd.Series, t: np.ndarray) -> np.ndarray:
    return np.exp(np.interp(t, template.index.to_numpy(dtype=float), np.log(template.to_numpy(dtype=float))))


def template_peak_month(template: pd.Series, anchor: str = TEMPLATE_ANCHOR) -> int:
    end_k = (pd.Period(TEMPLATE_BUBBLE_END, "M") - pd.Period(anchor, "M")).n
    w = template[template.index <= end_k]
    return int(w.index[int(np.argmax(w.to_numpy(dtype=float)))])


def warp_log_rmse(target: pd.Series, template: pd.Series, g: WarpFn, shape: float, t_now: float) -> float:
    k = target.index.to_numpy(dtype=float)
    K = float(k[-1])
    t_mapped = t_now * g(k, shape) / float(g(K, shape))
    err = np.log(target.to_numpy(dtype=float)) - np.log(template_interp(template, t_mapped))
    return float(np.sqrt(np.mean(err * err)))


def fit_warp_profile(
    target: pd.Series,
    template: pd.Series,
    family: str,
    t_max: float = 160.0,
    band_factor: float = 1.5,
) -> WarpFit:
    """Compute full 2D grid fit and 1D profile RMSE over implied current template month `t_now`."""
    g, shapes = WARP_FAMILIES[family]
    t_cap = min(t_max, float(template.index[-1]))
    t_grid = np.arange(6.0, t_cap + 0.001, 1.0)
    E = np.array(
        [[warp_log_rmse(target, template, g, float(sh), float(tn)) for tn in t_grid] for sh in shapes]
    )
    i_best, j_best = np.unravel_index(int(np.argmin(E)), E.shape)
    profile = E.min(axis=0)
    best_err = float(E[i_best, j_best])
    in_band = t_grid[profile <= best_err * band_factor]
    return WarpFit(
        family=family,
        best_shape=float(shapes[i_best]),
        best_t_now=float(t_grid[j_best]),
        best_rmse=best_err,
        t_grid=t_grid,
        profile_rmse=profile,
        band_low_t=float(np.min(in_band)),
        band_high_t=float(np.max(in_band)),
    )


def rolling_cutoff_drift(
    target: pd.Series,
    template: pd.Series,
    cutoffs: list[int],
) -> pd.DataFrame:
    """Measure how implied `t_now` relative to template peak drifts as prefix length K grows."""
    peak_k = template_peak_month(template)
    rows: list[dict[str, object]] = []
    for K in cutoffs:
        if K > int(target.index[-1]):
            continue
        sub = target[target.index <= K]
        for fam in WARP_FAMILIES:
            fit = fit_warp_profile(sub, template, fam)
            rows.append(
                {
                    "cutoff_months": K,
                    "family": fam,
                    "best_t_now": fit.best_t_now,
                    "rel_to_peak_months": fit.best_t_now - peak_k,
                    "rmse": round(fit.best_rmse, 4),
                    "band_width_months": round(fit.band_high_t - fit.band_low_t, 1),
                }
            )
    return pd.DataFrame(rows)


def render_vignette_figure(
    target: pd.Series,
    template: pd.Series,
    fits: list[WarpFit],
    drift_df: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Plot 2-panel proof of profile-RMSE flatness and rolling-cutoff regime reversal."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.facecolor": "white",
        }
    )
    peak_k = template_peak_month(template)
    colors = {"linear": "#1b4965", "power": "#e76f51", "exp_accel": "#2a9d8f", "log_decel": "#8f5d9e"}
    labels = {
        "linear": "Linear (t = s*k)",
        "power": "Power (t ~ k^p)",
        "exp_accel": "Exp Accel (e^(k/tau)-1)",
        "log_decel": "Log Decel (ln(1+k/tau))",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.8))
    for fit in fits:
        ax1.plot(
            fit.t_grid,
            fit.profile_rmse,
            lw=2.1,
            color=colors[fit.family],
            label=f"{labels[fit.family]} (min={fit.best_rmse:.2f}, t*={fit.best_t_now:.0f}m)",
        )
    ax1.axvline(peak_k, color="#d62828", ls="--", lw=1.4, label=f"2000-03 Template Peak ({peak_k}m)")
    ax1.set_xlim(10, 150)
    ax1.set_ylim(0.0, 0.85)
    ax1.set_xlabel("Implied Current Template Month t_now (months since 1995-08)")
    ax1.set_ylabel("Best Log-Path Profile RMSE")
    ax1.set_title("A. Profile-RMSE Non-Identifiability Across Time Warps (N = 1)")
    ax1.legend(frameon=False, fontsize=8.0, loc="upper right")

    for fam in WARP_FAMILIES:
        sub = drift_df[drift_df["family"] == fam]
        ax2.plot(
            sub["cutoff_months"],
            sub["rel_to_peak_months"],
            marker="o",
            ms=4.5,
            lw=2.0,
            color=colors[fam],
            label=labels[fam],
        )
    ax2.axhline(0.0, color="#d62828", ls="--", lw=1.4, label="Template Peak Boundary (0 = Peak)")
    ax2.set_ylim(-27.0, 2.5)
    ax2.set_xlabel("Observed Prefix Length K (months since 2022-11)")
    ax2.set_ylabel("Implied Position Relative to Peak (months; <0 pre-peak, >0 post-peak)")
    ax2.set_title("B. Rolling-Cutoff Stopping-Time Drift")
    ax2.legend(frameon=False, fontsize=8.0, loc="lower right")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description="N=1 macro historical analog identifiability vignette.")
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument(
        "--out-fig", type=Path, default=ROOT / "results" / "figures" / "fig5_n1_identifiability.png"
    )
    ap.add_argument("--out-csv", type=Path, default=ROOT / "results" / "n1_cutoff_drift.csv")
    args = ap.parse_args()

    daily = load_fred_nasdaq(refresh=args.refresh)
    m = monthly_close(daily)
    template = normalized_monthly_path(m, TEMPLATE_ANCHOR)
    target = normalized_monthly_path(m, TARGET_ANCHOR)
    max_k = int(target.index[-1])
    peak_k = template_peak_month(template)

    fits = [fit_warp_profile(target, template, fam) for fam in WARP_FAMILIES]
    cutoffs = [k for k in range(24, max_k + 1, 3)]
    if max_k not in cutoffs:
        cutoffs.append(max_k)
    drift_df = rolling_cutoff_drift(target, template, cutoffs)

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    drift_df.to_csv(args.out_csv, index=False)
    render_vignette_figure(target, template, fits, drift_df, args.out_fig)

    print(
        f"NASDAQCOM monthly series: {len(target)} months since {TARGET_ANCHOR}, template peak at {peak_k}m."
    )
    for fit in fits:
        rel_pk = fit.best_t_now - peak_k
        print(
            f"  {fit.family:10s} | best_t_now={fit.best_t_now:5.1f}m (rel peak {rel_pk:+5.1f}m) | "
            f"RMSE={fit.best_rmse:.3f} | 1.5x RMSE band=[{fit.band_low_t:.0f}m, {fit.band_high_t:.0f}m]"
        )
    print(f"Saved CSV -> {args.out_csv}")
    print(f"Saved Fig -> {args.out_fig}")


if __name__ == "__main__":
    main()
