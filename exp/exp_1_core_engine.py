"""exp_1_core_engine.py — Core Computational Engine for General Lambda-Quantiles

Demonstrates exact computation of Q^-_Lambda(F) and Q^+_Lambda(F) for a
library of Lambda functions and CDFs.  Verifies ordering, classical-quantile
equivalence, and property flags.  Produces a structured text report and a
plot of selected (F, Lambda) crossings.
"""

import math
import os
import sys
from fractions import Fraction

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.lambda_function import ConstantLambda, PiecewiseConstantLambda, SinusoidalLambda
from src.cdf import DiracCDF, ShiftedBernoulliCDF, UniformCDF, DiscreteCDF
from src.quantiles import compute_left_quantile, compute_right_quantile, classical_left_quantile
from src.properties import (
    is_right_lsc, is_lsc, is_monotone_decreasing, is_right_continuous,
    compute_N0, total_variation, is_bounded_variation,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
RESULTS_FILE = os.path.join(RESULTS_DIR, "exp_1_results.txt")
PLOT_FILE = os.path.join(RESULTS_DIR, "exp_1_crossings.png")


# ---------------------------------------------------------------------------
# Lambda library
# ---------------------------------------------------------------------------

def build_lambdas():
    constant_half = ConstantLambda(Fraction(1, 2))

    # Increasing step: 0.3 for x < 0, 0.7 for x >= 0
    two_level_step = PiecewiseConstantLambda(
        breakpoints=[Fraction(0)],
        bp_values=[Fraction(7, 10)],
        interval_values=[Fraction(3, 10), Fraction(7, 10)],
        left_ext=Fraction(3, 10),
        right_ext=Fraction(7, 10),
    )

    # Decreasing step: 0.7 for x < 0, 0.3 for x >= 0
    decreasing_step = PiecewiseConstantLambda(
        breakpoints=[Fraction(0)],
        bp_values=[Fraction(3, 10)],
        interval_values=[Fraction(7, 10), Fraction(3, 10)],
        left_ext=Fraction(7, 10),
        right_ext=Fraction(3, 10),
    )

    # Increasing step at 1/2: 0.2 for x < 1/2, 0.8 for x >= 1/2
    increasing_step = PiecewiseConstantLambda(
        breakpoints=[Fraction(1, 2)],
        bp_values=[Fraction(8, 10)],
        interval_values=[Fraction(2, 10), Fraction(8, 10)],
        left_ext=Fraction(2, 10),
        right_ext=Fraction(8, 10),
    )

    # Non-monotone: 0.3 on (-inf,-1), 0.8 on [-1,1), 0.2 on [1,+inf)
    non_monotone = PiecewiseConstantLambda(
        breakpoints=[Fraction(-1), Fraction(1)],
        bp_values=[Fraction(8, 10), Fraction(2, 10)],
        interval_values=[Fraction(3, 10), Fraction(8, 10), Fraction(2, 10)],
        left_ext=Fraction(3, 10),
        right_ext=Fraction(2, 10),
    )

    periodic = SinusoidalLambda()

    return {
        "constant_half":  constant_half,
        "two_level_step": two_level_step,
        "decreasing_step": decreasing_step,
        "increasing_step": increasing_step,
        "non_monotone":   non_monotone,
        "periodic":       periodic,
    }


# ---------------------------------------------------------------------------
# CDF library
# ---------------------------------------------------------------------------

def build_cdfs():
    dirac_0  = DiracCDF(Fraction(0))
    dirac_1  = DiracCDF(Fraction(1))
    bernoulli = ShiftedBernoulliCDF(Fraction(0), Fraction(1, 2))
    uniform_01 = UniformCDF(Fraction(0), Fraction(1))
    discrete_cdf = DiscreteCDF(
        [Fraction(-1), Fraction(0), Fraction(1)],
        [Fraction(1, 4), Fraction(1, 2), Fraction(1, 4)],
    )
    return {
        "dirac_0":     dirac_0,
        "dirac_1":     dirac_1,
        "bernoulli":   bernoulli,
        "uniform_01":  uniform_01,
        "discrete_cdf": discrete_cdf,
    }


# ---------------------------------------------------------------------------
# One-sided limit diagnostics
# ---------------------------------------------------------------------------

def one_sided_diagnostics(Lambda, name, lines):
    bps = Lambda.breakpoints()
    lines.append(f"  Lambda '{name}' — one-sided limit diagnostics:")
    if not bps:
        lines.append("    (no breakpoints)")
        return
    for bp in bps:
        lv = Lambda.left_limit(bp)
        av = Lambda.evaluate(bp)
        rv = Lambda.right_limit(bp)
        lines.append(f"    bp={bp}: left={lv}, at={av}, right={rv}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    lines = []
    lines.append("=" * 72)
    lines.append("EXPERIMENT 1 — Core Computational Engine for General Lambda-Quantiles")
    lines.append("=" * 72)

    lambdas = build_lambdas()
    cdfs    = build_cdfs()

    # ------------------------------------------------------------------
    # Section 1: Q^- and Q^+ for all (Lambda, F) pairs
    # ------------------------------------------------------------------
    lines.append("\n[Section 1] Q^- and Q^+ for all (Lambda, F) pairs\n")
    header = f"{'Lambda':20s}  {'CDF':15s}  {'Q^-':>20}  {'Q^+':>20}  {'Q^-<=Q^+'}"
    lines.append(header)
    lines.append("-" * len(header))

    all_ordered = True
    for lname, lam in lambdas.items():
        for fname, F in cdfs.items():
            qm = compute_left_quantile(F, lam)
            qp = compute_right_quantile(F, lam)
            # ordering check
            if math.isinf(qm) and math.isinf(qp):
                ordered = (qm <= qp)
            elif math.isinf(qm):
                ordered = (qm == -math.inf) or (qm <= qp)
            elif math.isinf(qp):
                ordered = (qp == math.inf) or (qm <= qp)
            else:
                ordered = Fraction(qm) <= Fraction(qp)
            if not ordered:
                all_ordered = False
            qm_str = str(qm) if math.isinf(qm) else str(Fraction(qm))
            qp_str = str(qp) if math.isinf(qp) else str(Fraction(qp))
            lines.append(
                f"{lname:20s}  {fname:15s}  {qm_str:>20}  {qp_str:>20}  {'✓' if ordered else '✗'}"
            )

    lines.append(f"\n=> Q^- <= Q^+ holds for ALL pairs: {all_ordered}")

    # ------------------------------------------------------------------
    # Section 2: ConstantLambda == classical quantile
    # ------------------------------------------------------------------
    lines.append("\n[Section 2] ConstantLambda(alpha) reproduces classical quantile\n")
    alpha = Fraction(1, 2)
    const_lam = ConstantLambda(alpha)
    for fname, F in cdfs.items():
        qm_lambda  = compute_left_quantile(F, const_lam)
        qm_classic = classical_left_quantile(F, alpha)
        if math.isinf(qm_lambda) and math.isinf(qm_classic):
            match = (qm_lambda > 0) == (qm_classic > 0)
        elif math.isinf(qm_lambda) or math.isinf(qm_classic):
            match = False
        else:
            match = Fraction(qm_lambda) == Fraction(qm_classic)
        lines.append(
            f"  {fname:15s}: Q^-_Lambda={qm_lambda}, classical={qm_classic}, match={match}"
        )

    # ------------------------------------------------------------------
    # Section 3: Property flags
    # ------------------------------------------------------------------
    lines.append("\n[Section 3] Property flags for each Lambda\n")
    prop_header = f"{'Lambda':20s}  {'right_lsc':>10}  {'lsc':>6}  {'rt_cont':>8}  {'mono_dec':>10}  {'bv':>5}  {'tv':>10}  {'N0':>15}"
    lines.append(prop_header)
    lines.append("-" * len(prop_header))
    for lname, lam in lambdas.items():
        rlsc  = is_right_lsc(lam)
        lsc   = is_lsc(lam)
        rc    = is_right_continuous(lam)
        md    = is_monotone_decreasing(lam)
        bv    = is_bounded_variation(lam)
        tv    = total_variation(lam)
        n0    = compute_N0(lam)
        tv_s  = str(tv) if not math.isinf(tv) else "inf"
        n0_s  = str(n0) if not math.isinf(n0) else ("+inf" if n0 > 0 else "-inf")
        lines.append(
            f"{lname:20s}  {str(rlsc):>10}  {str(lsc):>6}  {str(rc):>8}  {str(md):>10}  {str(bv):>5}  {tv_s:>10}  {n0_s:>15}"
        )

    # ------------------------------------------------------------------
    # Section 4: One-sided limit diagnostics
    # ------------------------------------------------------------------
    lines.append("\n[Section 4] One-sided limit diagnostics\n")
    for lname, lam in lambdas.items():
        one_sided_diagnostics(lam, lname, lines)

    # ------------------------------------------------------------------
    # Save report
    # ------------------------------------------------------------------
    report = "\n".join(lines)
    print(report)
    with open(RESULTS_FILE, "w") as f:
        f.write(report + "\n")
    print(f"\nResults saved to {RESULTS_FILE}")

    # ------------------------------------------------------------------
    # Plot F and Lambda for selected pairs
    # ------------------------------------------------------------------
    pairs_to_plot = [
        ("constant_half",  "uniform_01"),
        ("two_level_step", "bernoulli"),
        ("decreasing_step","discrete_cdf"),
        ("non_monotone",   "uniform_01"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    axes = axes.flatten()

    xs_frac = [Fraction(k, 20) for k in range(-10, 31)]
    xs_float = [float(x) for x in xs_frac]

    for ax, (lname, fname) in zip(axes, pairs_to_plot):
        lam = lambdas[lname]
        F   = cdfs[fname]
        f_vals = [float(F.evaluate(x)) for x in xs_frac]
        l_vals = [float(lam.evaluate(x)) for x in xs_frac]
        qm = compute_left_quantile(F, lam)
        qp = compute_right_quantile(F, lam)

        ax.step(xs_float, f_vals, where="post", label=f"F={fname}", color="tab:blue", linewidth=1.8)
        ax.step(xs_float, l_vals, where="post", label=f"Λ={lname}", color="tab:orange",
                linewidth=1.8, linestyle="--")

        qm_v = float(qm) if not math.isinf(qm) else None
        qp_v = float(qp) if not math.isinf(qp) else None
        if qm_v is not None:
            ax.axvline(qm_v, color="green", linestyle=":", linewidth=1.4, label=f"Q⁻={qm}")
        if qp_v is not None and qp_v != qm_v:
            ax.axvline(qp_v, color="red", linestyle=":", linewidth=1.4, label=f"Q⁺={qp}")

        ax.set_xlim(-0.6, 1.6)
        ax.set_ylim(-0.05, 1.1)
        ax.set_title(f"F={fname}  Λ={lname}", fontsize=9)
        ax.legend(fontsize=7, loc="upper left")
        ax.grid(True, alpha=0.3)

    fig.suptitle("Exp 1 — F and Λ crossings", fontsize=12)
    fig.tight_layout()
    fig.savefig(PLOT_FILE, dpi=120)
    plt.close(fig)
    print(f"Plot saved to {PLOT_FILE}")


if __name__ == "__main__":
    main()
