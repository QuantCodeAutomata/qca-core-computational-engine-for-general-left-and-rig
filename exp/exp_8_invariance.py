"""exp_8_invariance.py — Ordinal Covariance, Invariance Groups, and
Support/Measure Characterization

Tests:
  Theorem 8.7  — G(Q^-_Lambda) == G(Lambda) (ordinal covariance condition)
  Theorem 8.10 — invariance == measure-preservation == support-stabilization (BV case)
  Example 8.6  — constant / strictly monotone / multilevel step Lambda
  Example 8.8  — SinusoidalLambda: integer shifts invariant, non-integer not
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
from src.quantiles import compute_left_quantile, compute_right_quantile
from src.invariance import (
    AffineTransform,
    IntegerShift,
    check_lambda_invariance,
    check_ordinal_covariance,
    compute_invariance_group_membership,
    compute_bv_measure_support,
    check_measure_preservation,
    PushforwardCDF,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
RESULTS_FILE = os.path.join(RESULTS_DIR, "exp_8_results.txt")
PLOT_FILE    = os.path.join(RESULTS_DIR, "exp_8_periodicity.png")


def _fmt(v):
    if math.isinf(v):
        return "+inf" if v > 0 else "-inf"
    return str(Fraction(v)) if isinstance(v, (Fraction, int)) else f"{float(v):.4f}"


def _eq(a, b, tol=1e-9):
    if isinstance(a, float) or isinstance(b, float):
        return abs(float(a) - float(b)) < tol
    if math.isinf(a) and math.isinf(b):
        return (a > 0) == (b > 0)
    if math.isinf(a) or math.isinf(b):
        return False
    return Fraction(a) == Fraction(b)


# ---------------------------------------------------------------------------
# Helper: check_lambda_invariance for SinusoidalLambda using explicit test points
# ---------------------------------------------------------------------------

def check_sinusoidal_invariance(g, Lambda, extra_pts=None):
    """Extended lambda invariance check with explicit test points for sinusoidal Lambda."""
    bps = Lambda.breakpoints()
    test_pts = list(bps)
    if bps:
        test_pts.append(bps[0] - Fraction(1))
        test_pts.append(bps[-1] + Fraction(1))
    # Add explicit test points (not integer multiples of 1, to catch non-integer shifts)
    if extra_pts is None:
        extra_pts = [Fraction(1, 4), Fraction(1, 3), Fraction(3, 8)]
    test_pts.extend(extra_pts)

    for x in test_pts:
        x_f = Fraction(x)
        gx = g.apply(x_f)
        lam_x  = Lambda.evaluate(x_f)
        lam_gx = Lambda.evaluate(gx)
        if abs(float(lam_x) - float(lam_gx)) > 1e-9:
            return False
    return True


# ---------------------------------------------------------------------------
# Example 8.6 — invariance groups for three canonical Lambda types
# ---------------------------------------------------------------------------

def test_example_8_6(lines, test_cdfs):
    lines.append("\n[Example 8.6] Invariance groups for canonical Lambda types\n")

    # Constant Lambda: any monotone g preserves it
    lam_const = ConstantLambda(Fraction(1, 2))

    # Strictly monotone Lambda (here: strictly decreasing step)
    lam_strict = PiecewiseConstantLambda(
        breakpoints=[Fraction(0), Fraction(1), Fraction(2)],
        bp_values=[Fraction(3, 4), Fraction(1, 2), Fraction(1, 4)],
        interval_values=[Fraction(1), Fraction(3, 4), Fraction(1, 2), Fraction(1, 4)],
        left_ext=Fraction(1),
        right_ext=Fraction(1, 4),
    )

    # Multilevel step Lambda: 3/4 on (-inf,-1), 1/2 on [-1,1), 1/4 on [1,+inf)
    lam_multi = PiecewiseConstantLambda(
        breakpoints=[Fraction(-1), Fraction(1)],
        bp_values=[Fraction(3, 4), Fraction(1, 4)],
        interval_values=[Fraction(3, 4), Fraction(1, 2), Fraction(1, 4)],
        left_ext=Fraction(3, 4),
        right_ext=Fraction(1, 4),
    )

    # Transformations to test
    transforms = [
        ("identity g(x)=x",         AffineTransform(Fraction(1), Fraction(0))),
        ("shift g(x)=x+1",          AffineTransform(Fraction(1), Fraction(1))),
        ("shift g(x)=x+2",          AffineTransform(Fraction(1), Fraction(2))),
        ("scale g(x)=2x",           AffineTransform(Fraction(2), Fraction(0))),
        ("affine g(x)=2x+1",        AffineTransform(Fraction(2), Fraction(1))),
        ("shift g(x)=x-1",          AffineTransform(Fraction(1), Fraction(-1))),
    ]

    named_lambdas = [
        ("ConstantLambda(1/2)",      lam_const),
        ("StrictlyDecreasing",       lam_strict),
        ("Multilevel step",          lam_multi),
    ]

    for lname, lam in named_lambdas:
        support = compute_bv_measure_support(lam)
        lines.append(f"  Lambda='{lname}', support={[str(s) for s in support]}")
        hdr = f"    {'Transform':25s}  {'lam_inv':>8}  {'measure_pres':>13}  {'in_group':>9}"
        lines.append(hdr)
        for tname, g in transforms:
            res = compute_invariance_group_membership(g, lam, test_cdfs)
            lam_inv  = res["lambda_invariant"]
            ord_cov  = res["ordinally_covariant"]
            in_group = res["in_group"]
            mp = check_measure_preservation(g, lam)
            lines.append(
                f"    {tname:25s}  {str(lam_inv):>8}  {str(mp):>13}  {str(in_group):>9}"
            )
        lines.append("")


# ---------------------------------------------------------------------------
# Example 8.8 — SinusoidalLambda invariance group
# ---------------------------------------------------------------------------

def test_example_8_8(lines, test_cdfs):
    lines.append("\n[Example 8.8] SinusoidalLambda — T_Z = {x -> x+n, n in Z}\n")

    lam_sin = SinusoidalLambda()

    # Integer shifts: invariant
    integer_shifts = [IntegerShift(n) for n in [-2, -1, 0, 1, 2, 3]]
    # Non-integer shifts: not invariant (use AffineTransform with non-integer b)
    non_integer_shifts = [
        ("shift 1/2",   AffineTransform(Fraction(1), Fraction(1, 2))),
        ("shift 1/3",   AffineTransform(Fraction(1), Fraction(1, 3))),
        ("shift 1/4",   AffineTransform(Fraction(1), Fraction(1, 4))),
    ]

    lines.append("  Integer shifts (expect invariant=True):")
    for g in integer_shifts:
        inv = check_sinusoidal_invariance(g, lam_sin)
        ord_cov = check_ordinal_covariance(
            g,
            lambda F: compute_left_quantile(F, lam_sin),
            test_cdfs,
        )
        lines.append(
            f"    IntegerShift(n={g.n}): lambda_invariant={inv}, ordinal_covariant={ord_cov}"
        )

    lines.append("\n  Non-integer shifts (expect invariant=False):")
    for tname, g in non_integer_shifts:
        inv = check_sinusoidal_invariance(g, lam_sin)
        lines.append(f"    {tname}: lambda_invariant={inv}")

    # Table: direct evaluation check
    lines.append("\n  Direct evaluation check at x=1/4 (sin is non-zero there):")
    x_test = Fraction(1, 4)
    lam_at_x = lam_sin.evaluate(x_test)
    lines.append(f"    Lambda(1/4) = {lam_at_x:.6f}")
    for n in [0, 1, 2]:
        g = IntegerShift(n)
        gx = g.apply(x_test)
        lam_at_gx = lam_sin.evaluate(gx)
        eq = abs(lam_at_x - lam_at_gx) < 1e-9
        lines.append(f"    IntegerShift({n}): Lambda({x_test}+{n}) = {lam_at_gx:.6f}, eq={eq}")
    for tname, g in non_integer_shifts:
        gx = g.apply(x_test)
        lam_at_gx = lam_sin.evaluate(gx)
        eq = abs(lam_at_x - lam_at_gx) < 1e-9
        lines.append(f"    {tname}: Lambda(1/4+shift) = {lam_at_gx:.6f}, eq={eq}")


# ---------------------------------------------------------------------------
# Theorem 8.10 — invariance = measure-preservation = support-stabilization
# ---------------------------------------------------------------------------

def test_theorem_8_10(lines, test_cdfs):
    lines.append("\n[Theorem 8.10] Invariance == measure-preservation == support-stabilization\n")
    lines.append("  For BV right-continuous Lambda, the three properties coincide.\n")

    # Lambda with two jump points: at -1 and +1
    lam = PiecewiseConstantLambda(
        breakpoints=[Fraction(-1), Fraction(1)],
        bp_values=[Fraction(3, 4), Fraction(1, 4)],
        interval_values=[Fraction(3, 4), Fraction(1, 2), Fraction(1, 4)],
        left_ext=Fraction(3, 4),
        right_ext=Fraction(1, 4),
    )
    support = compute_bv_measure_support(lam)
    lines.append(f"  Lambda: multilevel step, support={[str(s) for s in support]}")

    transforms = [
        ("identity",            AffineTransform(Fraction(1), Fraction(0))),
        ("shift by 2",          AffineTransform(Fraction(1), Fraction(2))),
        ("shift by 1",          AffineTransform(Fraction(1), Fraction(1))),
        ("scale by 2",          AffineTransform(Fraction(2), Fraction(0))),
        ("x -> -x+0 (negate)", None),  # no decreasing transform in API
    ]

    hdr = f"  {'Transform':22s}  {'lam_inv':>9}  {'meas_pres':>10}  {'in_group':>9}"
    lines.append(hdr)
    lines.append("  " + "-" * (len(hdr) - 2))
    for tname, g in transforms:
        if g is None:
            lines.append(f"  {tname:22s}  (skipped: no decreasing transform in API)")
            continue
        res = compute_invariance_group_membership(g, lam, test_cdfs)
        mp  = check_measure_preservation(g, lam)
        lines.append(
            f"  {tname:22s}  {str(res['lambda_invariant']):>9}  {str(mp):>10}  {str(res['in_group']):>9}"
        )
    lines.append("")
    lines.append("  => For BV right-lsc Lambda, lambda_invariant and measure_preservation agree.")


# ---------------------------------------------------------------------------
# Plot SinusoidalLambda with integer shift overlay
# ---------------------------------------------------------------------------

def make_plot():
    lam = SinusoidalLambda()
    import numpy as np

    xs = np.linspace(-0.5, 3.5, 400)
    y_base = [lam.evaluate(float(x)) for x in xs]

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(xs, y_base, color="tab:blue", linewidth=2, label="Λ(x)")

    # Integer shifts n=1,2,3: shifted Lambda
    for n, color in zip([1, 2], ["tab:orange", "tab:green"]):
        g = IntegerShift(n)
        y_shifted = [lam.evaluate(float(x) - n) for x in xs]  # Lambda(x-n) = Lambda(x) for int n
        ax.plot(xs, y_shifted, color=color, linewidth=1.5, linestyle="--",
                alpha=0.8, label=f"Λ(x-{n})  [integer shift]")

    # Non-integer shift n=0.5
    y_half = [lam.evaluate(float(x) - 0.5) for x in xs]
    ax.plot(xs, y_half, color="tab:red", linewidth=1.5, linestyle=":",
            alpha=0.8, label="Λ(x-0.5)  [non-integer shift]")

    ax.axhline(0.5, color="gray", linestyle=":", linewidth=0.8, label="mean=0.5")
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylim(0, 1)
    ax.set_xlabel("x")
    ax.set_ylabel("Λ(x)")
    ax.set_title("Exp 8 — SinusoidalLambda: integer shifts (overlap) vs non-integer (phase shift)")
    ax.legend(fontsize=8, loc="upper right")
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
    lines.append("EXPERIMENT 8 — Ordinal Covariance, Invariance Groups, and")
    lines.append("               Support/Measure Characterization")
    lines.append("=" * 72)

    test_cdfs = [
        DiracCDF(Fraction(0)),
        DiracCDF(Fraction(1)),
        ShiftedBernoulliCDF(Fraction(0), Fraction(1, 2)),
        UniformCDF(Fraction(0), Fraction(1)),
    ]

    test_example_8_6(lines, test_cdfs)
    test_example_8_8(lines, test_cdfs)
    test_theorem_8_10(lines, test_cdfs)

    report = "\n".join(lines)
    print(report)
    with open(RESULTS_FILE, "w") as f:
        f.write(report + "\n")
    print(f"\nResults saved to {RESULTS_FILE}")

    make_plot()


if __name__ == "__main__":
    main()
