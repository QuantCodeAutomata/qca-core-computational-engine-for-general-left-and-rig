"""exp_4_aggregation.py — Aggregation and Closure Properties under
Infimum/Minimum versus Maximum

Tests:
  Proposition 4.1 — inf_i Q^+_{Lambda_i}(F) == Q^+_{inf Lambda_i}(F)
                  and min_i Q^-_{Lambda_i}(F) == Q^-_{min Lambda_i}(F)
  Example 4.2     — Failure of the analogous identity for max
"""

import math
import os
import sys
from fractions import Fraction

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.lambda_function import ConstantLambda, PiecewiseConstantLambda
from src.cdf import DiracCDF, ShiftedBernoulliCDF, UniformCDF, DiscreteCDF
from src.quantiles import compute_left_quantile, compute_right_quantile
from src.aggregation import (
    pointwise_min, pointwise_max, pointwise_inf,
    verify_inf_aggregation_right, verify_min_aggregation_left,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
RESULTS_FILE = os.path.join(RESULTS_DIR, "exp_4_results.txt")
PLOT_FILE    = os.path.join(RESULTS_DIR, "exp_4_aggregation.png")


def _fmt(v):
    if math.isinf(v):
        return "+inf" if v > 0 else "-inf"
    return str(Fraction(v))


# ---------------------------------------------------------------------------
# Proposition 4.1
# ---------------------------------------------------------------------------

def test_proposition_4_1(lines):
    lines.append("\n[Proposition 4.1] Aggregation identities\n")
    lines.append("  inf_i Q^+_{Lambda_i}(F)  ==  Q^+_{inf Lambda_i}(F)")
    lines.append("  min_i Q^-_{Lambda_i}(F)  ==  Q^-_{min Lambda_i}(F)\n")

    # Build several families of Lambdas
    families = {
        "constants {1/4,1/2,3/4}": [
            ConstantLambda(Fraction(1, 4)),
            ConstantLambda(Fraction(1, 2)),
            ConstantLambda(Fraction(3, 4)),
        ],
        "step_downs": [
            PiecewiseConstantLambda(
                [Fraction(0)], [Fraction(3, 10)],
                [Fraction(7, 10), Fraction(3, 10)],
                Fraction(7, 10), Fraction(3, 10)),
            PiecewiseConstantLambda(
                [Fraction(1)], [Fraction(2, 10)],
                [Fraction(6, 10), Fraction(2, 10)],
                Fraction(6, 10), Fraction(2, 10)),
        ],
        "mixed": [
            ConstantLambda(Fraction(1, 2)),
            PiecewiseConstantLambda(
                [Fraction(0)], [Fraction(7, 10)],
                [Fraction(3, 10), Fraction(7, 10)],
                Fraction(3, 10), Fraction(7, 10)),
            PiecewiseConstantLambda(
                [Fraction(-1), Fraction(1)],
                [Fraction(8, 10), Fraction(2, 10)],
                [Fraction(3, 10), Fraction(8, 10), Fraction(2, 10)],
                Fraction(3, 10), Fraction(2, 10)),
        ],
    }

    cdfs = [
        ("DiracCDF(0)",     DiracCDF(Fraction(0))),
        ("DiracCDF(1)",     DiracCDF(Fraction(1))),
        ("Bernoulli(0,1/2)",ShiftedBernoulliCDF(Fraction(0), Fraction(1, 2))),
        ("Uniform(0,1)",    UniformCDF(Fraction(0), Fraction(1))),
        ("Discrete(-1,0,1)",DiscreteCDF(
            [Fraction(-1), Fraction(0), Fraction(1)],
            [Fraction(1, 4), Fraction(1, 2), Fraction(1, 4)])),
    ]

    all_pass_right = True
    all_pass_left  = True

    for fam_name, lambdas in families.items():
        lines.append(f"  Family: '{fam_name}'")
        for fname, F in cdfs:
            ok_r = verify_inf_aggregation_right(lambdas, F)
            ok_l = verify_min_aggregation_left(lambdas, F)
            if not ok_r:
                all_pass_right = False
            if not ok_l:
                all_pass_left = False
            lines.append(
                f"    F={fname}: inf-right={ok_r}, min-left={ok_l}"
            )
        lines.append("")

    lines.append(f"  => Proposition 4.1 inf-Q^+ holds for all tested: {all_pass_right}")
    lines.append(f"  => Proposition 4.1 min-Q^- holds for all tested: {all_pass_left}")


# ---------------------------------------------------------------------------
# Example 4.2 — Failure for max
# ---------------------------------------------------------------------------

def test_example_4_2(lines):
    lines.append("\n[Example 4.2] max{Lambda_1, Lambda_2} can raise the quantile\n")

    F = UniformCDF(Fraction(0), Fraction(1))

    # Lambda_1: 3/4 for x <= 1/4, 1/4 for x > 1/4
    Lambda_1 = PiecewiseConstantLambda(
        breakpoints=[Fraction(1, 4)],
        bp_values=[Fraction(3, 4)],
        interval_values=[Fraction(3, 4), Fraction(1, 4)],
        left_ext=Fraction(3, 4),
        right_ext=Fraction(1, 4),
    )

    # Lambda_2: 3/4 for x <= 3/4, 1/4 for x > 3/4
    Lambda_2 = PiecewiseConstantLambda(
        breakpoints=[Fraction(3, 4)],
        bp_values=[Fraction(3, 4)],
        interval_values=[Fraction(3, 4), Fraction(1, 4)],
        left_ext=Fraction(3, 4),
        right_ext=Fraction(1, 4),
    )

    Lambda_max = pointwise_max([Lambda_1, Lambda_2])
    Lambda_min = pointwise_min([Lambda_1, Lambda_2])

    qm1  = compute_left_quantile(F, Lambda_1)
    qm2  = compute_left_quantile(F, Lambda_2)
    qm_max = compute_left_quantile(F, Lambda_max)
    qm_min = compute_left_quantile(F, Lambda_min)

    qp1    = compute_right_quantile(F, Lambda_1)
    qp2    = compute_right_quantile(F, Lambda_2)
    qp_max = compute_right_quantile(F, Lambda_max)
    qp_min = compute_right_quantile(F, Lambda_min)

    lines.append("  F = Uniform(0,1)")
    lines.append("  Lambda_1 : 3/4 for x<=1/4, 1/4 for x>1/4")
    lines.append("  Lambda_2 : 3/4 for x<=3/4, 1/4 for x>3/4")
    lines.append("")
    lines.append(f"  Q^-_Lambda_1(F)          = {_fmt(qm1)}")
    lines.append(f"  Q^-_Lambda_2(F)          = {_fmt(qm2)}")
    lines.append(f"  Q^-_min(Lambda_1,2)(F)   = {_fmt(qm_min)}")
    lines.append(f"  Q^-_max(Lambda_1,2)(F)   = {_fmt(qm_max)}")
    lines.append("")
    lines.append(f"  Q^+_Lambda_1(F)          = {_fmt(qp1)}")
    lines.append(f"  Q^+_Lambda_2(F)          = {_fmt(qp2)}")
    lines.append(f"  Q^+_min(Lambda_1,2)(F)   = {_fmt(qp_min)}")
    lines.append(f"  Q^+_max(Lambda_1,2)(F)   = {_fmt(qp_max)}")

    # Show crossing sets (where F >= Lambda)
    test_pts = [Fraction(k, 8) for k in range(0, 9)]
    lines.append("\n  Crossing sets {x: F(x) >= Lambda(x)} on [0,1]:")
    for lam_label, lam in [("Lambda_1", Lambda_1), ("Lambda_2", Lambda_2),
                             ("max", Lambda_max), ("min", Lambda_min)]:
        cross = [x for x in test_pts if F.evaluate(x) >= lam.evaluate(x)]
        lines.append(f"    {lam_label}: {[str(x) for x in cross]}")

    lines.append(
        "\n  => max(Lambda_1,Lambda_2) raises Q^- from "
        f"{_fmt(qm1)} (min of individual) to {_fmt(qm_max)}"
    )
    lines.append("     This shows max does NOT satisfy the aggregation identity of Prop 4.1.")

    # Verify the min aggregation still holds
    ok_min_left = verify_min_aggregation_left([Lambda_1, Lambda_2], F)
    ok_inf_right = verify_inf_aggregation_right([Lambda_1, Lambda_2], F)
    lines.append(f"\n  Prop 4.1 check: min-left={ok_min_left}, inf-right={ok_inf_right}")

    return Lambda_1, Lambda_2, Lambda_max


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

def make_plot(Lambda_1, Lambda_2, Lambda_max):
    F = UniformCDF(Fraction(0), Fraction(1))
    xs = [Fraction(k, 40) for k in range(-5, 45)]
    xs_float = [float(x) for x in xs]

    fig, ax = plt.subplots(figsize=(9, 5))

    f_vals  = [float(F.evaluate(x)) for x in xs]
    l1_vals = [float(Lambda_1.evaluate(x)) for x in xs]
    l2_vals = [float(Lambda_2.evaluate(x)) for x in xs]
    lm_vals = [float(Lambda_max.evaluate(x)) for x in xs]

    ax.step(xs_float, f_vals,  where="post", label="F = Uniform(0,1)", color="tab:blue",  linewidth=2)
    ax.step(xs_float, l1_vals, where="post", label="Λ₁", color="tab:orange", linewidth=1.8, linestyle="--")
    ax.step(xs_float, l2_vals, where="post", label="Λ₂", color="tab:green",  linewidth=1.8, linestyle=":")
    ax.step(xs_float, lm_vals, where="post", label="max(Λ₁,Λ₂)", color="tab:red", linewidth=2, linestyle="-.")

    qm1   = float(compute_left_quantile(F, Lambda_1))
    qm2   = float(compute_left_quantile(F, Lambda_2))
    qm_max= float(compute_left_quantile(F, Lambda_max))
    ax.axvline(qm1,    color="tab:orange", linestyle=":", linewidth=1.2, alpha=0.7, label=f"Q⁻₁={Fraction(qm1)}")
    ax.axvline(qm2,    color="tab:green",  linestyle=":", linewidth=1.2, alpha=0.7, label=f"Q⁻₂={Fraction(qm2)}")
    ax.axvline(qm_max, color="tab:red",    linestyle=":", linewidth=1.2, alpha=0.7, label=f"Q⁻_max={Fraction(qm_max)}")

    ax.set_xlim(-0.15, 1.1)
    ax.set_ylim(-0.05, 1.1)
    ax.set_title("Exp 4 — Aggregation: Lambda_1, Lambda_2, max(Lambda_1,Lambda_2), and F", fontsize=10)
    ax.legend(fontsize=8, loc="center right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOT_FILE, dpi=120)
    plt.close(fig)
    print(f"Plot saved to {PLOT_FILE}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    lines = []
    lines.append("=" * 72)
    lines.append("EXPERIMENT 4 — Aggregation and Closure Properties")
    lines.append("=" * 72)

    test_proposition_4_1(lines)
    Lambda_1, Lambda_2, Lambda_max = test_example_4_2(lines)

    report = "\n".join(lines)
    print(report)
    with open(RESULTS_FILE, "w") as f:
        f.write(report + "\n")
    print(f"\nResults saved to {RESULTS_FILE}")

    make_plot(Lambda_1, Lambda_2, Lambda_max)


if __name__ == "__main__":
    main()
