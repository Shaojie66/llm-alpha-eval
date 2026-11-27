"""Publication-grade Matplotlib figures for the llm-alpha-eval benchmark."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from alpha_eval.fdr import bh_qvalues  # noqa: E402

PALETTE = {
    "gemini-4-carbon": "#1b4965",
    "gpt-6.2-sol": "#2a9d8f",
    "claude-sonnet-5-5": "#e76f51",
    "gemini-3.8-flash": "#5fa8d3",
    "gemma4-26b": "#8f5d9e",
    "qwen3-8b": "#d4a373",
}


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
        }
    )


def plot_survival_funnel(ledger: pd.DataFrame, summary: pd.DataFrame, out_path: Path) -> Path:
    """Figure 1: Multi-model survival funnel and stacked failure taxonomy."""
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.15, 1.0]})

    stages = [
        ("n_generated", "Generated"),
        ("n_contract_valid", "Contract\nValid"),
        ("n_causal_valid", "Causal\nOracle"),
        ("n_g1_passed", "G1: IS +\nPlateau"),
        ("n_g2_passed", "G2: IS\nPerm"),
        ("n_g3_passed", "G3: WF\nOOS"),
        ("n_g4_passed", "G4: OOS\nPerm"),
        ("n_fdr_survivor", "BH FDR\nq < 0.01"),
    ]
    x = np.arange(len(stages))
    for _, r in summary.iterrows():
        slug = str(r["model_slug"])
        n = max(1, int(r["n_generated"]))
        ys = [100.0 * float(r[col]) / n for col, _ in stages]
        ax1.plot(
            x,
            ys,
            marker="o",
            lw=2.1,
            ms=5.5,
            color=PALETTE.get(slug, "#555555"),
            label=str(r["model_display"]),
        )
    ax1.set_xticks(x, [lbl for _, lbl in stages])
    ax1.set_ylim(-3, 105)
    ax1.set_ylabel("Survival Rate (% of 30 prompts)")
    ax1.set_title("A. Sequential Falsification Survival Funnel")
    ax1.legend(frameon=False, fontsize=8.5, loc="upper right")

    # Right panel: failure mode breakdown per model
    buckets: list[tuple[str, set[str], str]] = [
        (
            "Syntax / Contract / Runtime",
            {
                "syntax_error",
                "contract_error",
                "ast_unsafe",
                "runtime_error",
                "runtime_timeout",
                "temporal_contamination",
            },
            "#4a4e69",
        ),
        ("Causal Look-Ahead Leak", {"causal_leak"}, "#d62828"),
        ("AST Structural Duplicate", {"ast_duplicate"}, "#f77f00"),
        ("G1 Fail (Low IS / Spiky Peak)", {"gate1_sharpe", "gate1_plateau"}, "#fcbf49"),
        ("G2 Fail (IS Perm Mirage)", {"gate2_perm"}, "#457b9d"),
        ("G3/G4/FDR Fail (OOS Decay)", {"gate3_wf", "gate4_perm", "fdr_eliminated"}, "#90be6d"),
        ("BH FDR Survivor", {"fdr_survivor"}, "#1d3557"),
    ]
    models = list(summary["model_slug"])
    labels = list(summary["model_display"])
    y_pos = np.arange(len(models))
    left = np.zeros(len(models), dtype=float)

    for b_label, stage_set, color in buckets:
        widths = np.array(
            [
                100.0
                * float(
                    ledger[(ledger["model_slug"] == m) & (ledger["failure_stage"].isin(stage_set))].shape[0]
                )
                / max(1, int((ledger["model_slug"] == m).sum()))
                for m in models
            ]
        )
        ax2.barh(y_pos, widths, left=left, color=color, height=0.62, label=b_label)
        left += widths

    ax2.set_yticks(y_pos, labels)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("Share of Generated Hypotheses (%)")
    ax2.set_title("B. Failure-Mode Taxonomy by Model")
    ax2.legend(frameon=False, fontsize=7.8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_null_calibration(calib_df: pd.DataFrame, out_path: Path) -> Path:
    """Figure 2: Monte Carlo Type-I error ECDF comparing naive shuffle vs block-hour permutation."""
    _apply_style()
    cases = list(dict.fromkeys(calib_df["case"].tolist()))
    fig, axes = plt.subplots(1, len(cases), figsize=(4.5 * len(cases), 4.2), sharey=True)
    if len(cases) == 1:
        axes = [axes]

    grid_alpha = np.linspace(0.0, 0.25, 250)
    for ax, case in zip(axes, cases, strict=True):
        sub = calib_df[calib_df["case"] == case]
        ax.plot(grid_alpha, grid_alpha, color="#333333", ls="--", lw=1.2, label="Nominal Uniform(0,1)")
        for method, style in [
            ("naive_iid", ("Naive i.i.d. Shuffle", "#d62828", "-")),
            ("block7d_hour", ("7d x UTC-Hour Block", "#1b4965", "-")),
        ]:
            pvals = sub[sub["method"] == method]["p_value"].to_numpy(dtype=float)
            if len(pvals) == 0:
                continue
            ecdf = np.array([(pvals < a).mean() for a in grid_alpha])
            fpr05 = float((pvals < 0.05).mean())
            fpr01 = float((pvals < 0.01).mean())
            lbl, col, ls = style
            ax.plot(
                grid_alpha,
                ecdf,
                color=col,
                ls=ls,
                lw=2.2,
                label=f"{lbl}\n(FPR@.05={fpr05:.3f}, @.01={fpr01:.3f})",
            )
        ax.axvline(0.01, color="#888888", ls=":", lw=1.0)
        ax.axvline(0.05, color="#888888", ls=":", lw=1.0)
        ax.set_xlim(0.0, 0.25)
        ax.set_ylim(0.0, 0.45)
        ax.set_xlabel("Nominal Significance Level alpha")
        ax.set_title(case)
        ax.legend(frameon=False, fontsize=8, loc="upper left")

    axes[0].set_ylabel("Empirical False Positive Rate P(p < alpha)")
    fig.suptitle(
        "Null Calibration on Zero-Edge Synthetic Markets (Lower Left = Properly Controlled)",
        y=1.02,
        fontweight="bold",
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_sharpe_deflation(ledger: pd.DataFrame, out_path: Path) -> Path:
    """Figure 3: In-Sample best Sharpe vs Walk-Forward OOS Sharpe (10 bps vs 80 bps)."""
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.8))

    oos = ledger[ledger["touched_oos"].astype(bool)].copy()
    is_only = ledger[ledger["g1_best_sharpe"].notna() & (~ledger["touched_oos"].astype(bool))].copy()

    # Left panel: IS Sharpe distribution of G2-rejected vs G2-passed
    if len(is_only) > 0:
        is_vals = pd.to_numeric(is_only["g1_best_sharpe"], errors="coerce").dropna()
        clipped = np.clip(is_vals, -2.5, 2.0)
        n_clip = int((is_vals < -2.5).sum())
        lbl_stop = f"Stopped before OOS (n={len(is_vals)}" + (
            f", {n_clip} < -2.5 clipped)" if n_clip else ")"
        )
        ax1.hist(clipped, bins=24, range=(-2.5, 2.0), alpha=0.55, color="#8d99ae", label=lbl_stop)
    if len(oos) > 0:
        ax1.hist(
            pd.to_numeric(oos["g1_best_sharpe"], errors="coerce").dropna(),
            bins=18,
            range=(-2.5, 2.0),
            alpha=0.82,
            color="#2a9d8f",
            label=f"Passed G1+G2 into OOS (n={len(oos)})",
        )
    ax1.axvline(0.5, color="#333333", ls="--", lw=1.1, label="G1 Min Sharpe = 0.5")
    ax1.set_xlim(-2.6, 2.0)
    ax1.set_xlabel("In-Sample Optimized Sharpe (BTCUSDT 1h, 10 bps)")
    ax1.set_ylabel("Strategy Count")
    ax1.set_title("A. In-Sample Sharpe Illusion Before Permutation Gate")
    ax1.legend(frameon=False, fontsize=8.2, loc="upper left")

    # Right panel: IS vs WF OOS Sharpe scatter for OOS-touching strategies (10 bps vs 80 bps)
    if len(oos) > 0:
        x_is = pd.to_numeric(oos["g1_best_sharpe"], errors="coerce").to_numpy(dtype=float)
        y_10 = pd.to_numeric(oos["g3_wf_sharpe"], errors="coerce").to_numpy(dtype=float)
        y_80 = pd.to_numeric(oos["g3_wf_sharpe_stress"], errors="coerce").to_numpy(dtype=float)
        for xi, y1, y8 in zip(x_is, y_10, y_80, strict=True):
            if np.isfinite(y1) and np.isfinite(y8):
                ax2.plot([xi, xi], [y8, y1], color="#cccccc", lw=1.0, zorder=1)
        ax2.scatter(x_is, y_10, s=55, color="#1b4965", alpha=0.88, label="OOS WF Sharpe @ 10 bps", zorder=3)
        ax2.scatter(
            x_is,
            y_80,
            s=42,
            color="#e76f51",
            marker="v",
            alpha=0.82,
            label="OOS WF Sharpe @ 80 bps",
            zorder=2,
        )

        lim_max = max(2.0, float(np.nanmax(x_is)) + 0.35)
        lim_min = min(-1.0, float(np.nanmin(np.r_[y_10, y_80])) - 0.6)
        diag = np.linspace(0.4, lim_max, 50)
        ax2.plot(diag, diag, color="#666666", ls=":", lw=1.1, label="No Deflation (OOS = IS)")
        ax2.axhline(0.3, color="#2a9d8f", ls="--", lw=1.0, label="G3 Threshold = 0.3")
        ax2.axhline(0.0, color="#333333", lw=0.8)
        ax2.set_xlim(0.4, lim_max)
        ax2.set_ylim(lim_min, lim_max)
    else:
        ax2.text(
            0.5,
            0.5,
            "Zero hypotheses passed Gate 2\n(100% eliminated before OOS)",
            ha="center",
            va="center",
            transform=ax2.transAxes,
            fontsize=11,
            color="#555555",
        )
    ax2.set_xlabel("In-Sample Optimized Sharpe (10 bps)")
    ax2.set_ylabel("Walk-Forward Out-of-Sample Net Sharpe")
    ax2.set_title("B. In-Sample to Out-of-Sample Sharpe Deflation")
    ax2.legend(frameon=False, fontsize=8.2, loc="lower right")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_llm_diagnostics(ledger: pd.DataFrame, summary: pd.DataFrame, out_path: Path) -> Path:
    """Figure 4: Single-pass code/causal reliability vs OOS entry rate + BH FDR penalty curve."""
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9))

    labels = list(summary["model_display"])
    x = np.arange(len(labels))
    w = 0.27
    n_gen = np.maximum(1, summary["n_generated"].to_numpy(dtype=float))
    causal_rate = 100.0 * summary["n_causal_valid"].to_numpy(dtype=float) / n_gen
    g1_rate = 100.0 * summary["n_g1_passed"].to_numpy(dtype=float) / n_gen
    g2_rate = 100.0 * summary["n_g2_passed"].to_numpy(dtype=float) / n_gen

    ax1.bar(x - w, causal_rate, width=w, color="#1b4965", label="Executable & Causal Pass (%)")
    ax1.bar(x, g1_rate, width=w, color="#5fa8d3", label="G1: IS Sharpe & Plateau (%)")
    ax1.bar(x + w, g2_rate, width=w, color="#e76f51", label="G2: Entered OOS (p < 0.01) (%)")
    ax1.set_xticks(x, labels, rotation=20, ha="right")
    ax1.set_ylim(0, 128)
    ax1.set_ylabel("Share of 30 Blind Prompts (%)")
    ax1.set_title("A. Code & Causal Reliability vs. In-Sample Survival")
    ax1.legend(frameon=False, fontsize=8.1, loc="upper right")

    # Right panel: BH adjustment of OOS p-values
    oos = ledger[ledger["touched_oos"].astype(bool)].copy()
    if len(oos) > 0:
        pvals = np.array(
            [float(v) if pd.notna(v) else 1.0 for v in oos["g4_p"]],
            dtype=float,
        )
        qvals = bh_qvalues(pvals)
        order = np.argsort(pvals)
        ranks = np.arange(1, len(pvals) + 1)
        ax2.plot(
            ranks, pvals[order], marker="o", ms=5, lw=2.0, color="#2a9d8f", label="Raw Gate-4 OOS p-value"
        )
        ax2.plot(
            ranks, qvals[order], marker="s", ms=5, lw=2.0, color="#e76f51", label="Batch BH-Adjusted q-value"
        )
        ax2.axhline(0.01, color="#333333", ls="--", lw=1.1, label="FDR Threshold = 0.01")
        ax2.set_yscale("log")
        ax2.set_ylim(5e-4, 1.5)
        ax2.set_xlabel(f"Sorted OOS Hypothesis Rank (M = {len(pvals)} touching OOS)")
        ax2.set_ylabel("p-value / BH q-value (log scale)")
    else:
        # Illustrate theoretical BH penalty curve when M = 0 OOS entries
        m_vals = np.arange(1, 51)
        ax2.plot(
            m_vals,
            np.minimum(1.0, 0.005 * m_vals),
            lw=2.0,
            color="#e76f51",
            label="Single p=0.005 adjusted q = min(1, 0.005*M)",
        )
        ax2.axhline(0.01, color="#333333", ls="--", lw=1.1, label="FDR Threshold = 0.01")
        ax2.set_xlabel("Cumulative Hypotheses Touching OOS (M)")
        ax2.set_ylabel("Adjusted q-value")
    ax2.set_title("B. Multiple-Testing Penalty (Benjamini-Hochberg)")
    ax2.legend(frameon=False, fontsize=8.5, loc="lower right")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path
