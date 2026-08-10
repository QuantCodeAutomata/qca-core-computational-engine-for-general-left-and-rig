"""exp_7_bv_mixture.py — Bounded-Variation Mixture Representation and Closure
under Fixed-Weight Mixing

Tests:
  Jordan decomposition of BV right-lsc Lambda
  Mixture identity Q^-_Lambda(F) == Q^-_{Lambda_inc}(lam*F + (1-lam)*G)
  Mixture identity Q^+_Lambda(F) == Q^+_{Lambda_inc}(lam*F + (1-lam)*G)
  Decreasing special case
  Proposition 7.4 — closure under fixed-weight mixing
"""

import math
import os
import sys
from fractions import Fraction

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.lambda_function import ConstantLambda, PiecewiseConstantLambda
from src.cdf import DiracCDF, ShiftedBernoulliCDF, UniformCDF, DiscreteCDF, MixtureCDF
from src.quantiles import compute_left_quantile, compute_right_quantile
from src.mixture_repr import (
    jordan_decomposition,
    compute_bv_representation,
    verify_mixture_identity,
    decreasing_lambda_params,
)
from src.properties import total_variation, compute_N0, is_right_lsc

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
RESULTS_FILE = os.path.join(RESULTS_DIR, "exp_7_results.txt")


def _fmt(v):
    if math.isinf(v):
        return "+inf" if v > 0 else "-inf"
    return str(Fraction(v)) if isinstance(v, (Fraction, int)) else str(v)


def _eq(a, b):
    if math.isinf(a) and math.isinf(b):
        return (a > 0) == (b > 0)
    if math.isinf(a) or math.isinf(b):
        return False
    return Fraction(a) == Fraction(b)


# ---------------------------------------------------------------------------
# Section 1: Jordan decomposition and mixture identity
# ---------------------------------------------------------------------------

def test_bv_mixture(lines, Lambda, lname, cdfs):
    lines.append(f"\n  Lambda='{lname}'")
    lines.append(f"    is_right_lsc = {is_right_lsc(Lambda)}")
    tv = total_variation(Lambda)
    lines.append(f"    total_variation = {_fmt(tv)}")

    # Jordan decomposition
    a, G_plus, G_minus = jordan_decomposition(Lambda)
    lines.append(f"    Jordan: a={_fmt(a)}, G^+(inf)={_fmt(G_plus.right_extension())}, G^-(inf)={_fmt(G_minus.right_extension())}")

    # BV representation
    decomp = compute_bv_representation(Lambda)
    lam_val = decomp["lam"]
    c_val   = decomp["c"]
    a_val   = decomp["a"]
    lines.append(f"    BV repr: a={_fmt(a_val)}, c={_fmt(c_val)}, lam={_fmt(lam_val)}")

    # Verify identity for each CDF
    all_left_ok  = True
    all_right_ok = True
    for fname, F in cdfs:
        qm_direct = compute_left_quantile(F, Lambda)
        qp_direct = compute_right_quantile(F, Lambda)

        # Build mixture H = lam*F + (1-lam)*G
        G_cdf = decomp["G"]
        Lambda_inc = decomp["Lambda_inc"]
        H = MixtureCDF(F, G_cdf, lam_val)

        qm_mix = compute_left_quantile(H, Lambda_inc)
        qp_mix = compute_right_quantile(H, Lambda_inc)

        ok_left  = _eq(qm_direct, qm_mix)
        ok_right = _eq(qp_direct, qp_mix)
        if not ok_left:
            all_left_ok = False
        if not ok_right:
            all_right_ok = False

        lines.append(
            f"    F={fname}: Q^-_direct={_fmt(qm_direct)}, Q^-_mix={_fmt(qm_mix)}, ok={ok_left} | "
            f"Q^+_direct={_fmt(qp_direct)}, Q^+_mix={_fmt(qp_mix)}, ok={ok_right}"
        )

    lines.append(f"    => All Q^- identities hold: {all_left_ok}")
    lines.append(f"    => All Q^+ identities hold: {all_right_ok}")


# ---------------------------------------------------------------------------
# Section 2: Decreasing special case
# ---------------------------------------------------------------------------

def test_decreasing_special_case(lines, cdfs):
    lines.append("\n[Decreasing Lambda special case]\n")

    # Lambda: 1 -> 3/4 -> 1/2 -> 0  (strictly decreasing to 0)
    lam_dec = PiecewiseConstantLambda(
        breakpoints=[Fraction(0), Fraction(1), Fraction(2)],
        bp_values=[Fraction(3, 4), Fraction(1, 2), Fraction(0)],
        interval_values=[Fraction(1), Fraction(3, 4), Fraction(1, 2), Fraction(0)],
        left_ext=Fraction(1),
        right_ext=Fraction(0),
    )

    # Lambda: 1 -> 0 (TV = 1, so "alpha=lambda=1/2" in normalized form)
    lam_dec_01 = PiecewiseConstantLambda(
        breakpoints=[Fraction(0)],
        bp_values=[Fraction(0)],
        interval_values=[Fraction(1), Fraction(0)],
        left_ext=Fraction(1),
        right_ext=Fraction(0),
    )

    for lam, lname in [(lam_dec, "1->3/4->1/2->0"), (lam_dec_01, "1->0 at 0")]:
        params = decreasing_lambda_params(lam)
        alpha  = params["alpha"]
        lam_v  = params["lam"]
        tv     = params["tv"]
        N0     = params["N0"]
        lines.append(f"  Lambda='{lname}'")
        lines.append(f"    alpha={_fmt(alpha)}, lam={_fmt(lam_v)}, tv={_fmt(tv)}, N0={_fmt(N0)}")

        # Normalized: lam_norm = 1/(1+tv), alpha_norm = alpha/(1+tv)
        if not math.isinf(tv) and tv >= 0:
            lam_norm   = Fraction(1, 1) / (1 + tv)
            alpha_norm = alpha / (1 + tv)
            lines.append(
                f"    Normalized: 1/(1+tv)={_fmt(lam_norm)}, alpha/(1+tv)={_fmt(alpha_norm)}"
            )
            if alpha == 1 and tv == 1:
                lines.append(
                    f"    Special case (alpha=1, TV=1): alpha/(1+TV)=lam_norm="
                    f"{_fmt(alpha_norm)} (expected: 1/2)"
                )

        # Verify BV identity (reuse compute_bv_representation)
        decomp = compute_bv_representation(lam)
        all_ok = True
        for fname, F in cdfs:
            ok = verify_mixture_identity(lam, F, decomp)
            if not ok:
                all_ok = False
            lines.append(f"    F={fname}: mixture_identity_Q^-={ok}")
        lines.append(f"    All Q^- mixture identities: {all_ok}")
        lines.append("")


# ---------------------------------------------------------------------------
# Section 3: Proposition 7.4 — closure under fixed-weight mixing
# ---------------------------------------------------------------------------

def test_proposition_7_4(lines, cdfs):
    lines.append("\n[Proposition 7.4] Closure under fixed-weight mixing\n")
    lines.append("  Choose lam, G_cdf, Lambda_0 s.t. (1-lam)*G <= Lambda_0 <= lam+(1-lam)*G")
    lines.append("  Then Q^pm_{Lambda_0}(lam*F + (1-lam)*G) = Q^pm_Lambda(F)")
    lines.append("  where Lambda(x) = (Lambda_0(x) - (1-lam)*G(x)) / lam\n")

    # Setup: lam = 1/2, G_cdf = DiracCDF(0)
    # G_cdf as Lambda: G(x) = 0 for x<0, 1 for x>=0 (same as DiracCDF evaluated as function)
    # Lambda_0 = lam*Lambda_base + (1-lam)*G where Lambda_base = ConstantLambda(1/2)
    # => Lambda_0(x) = 1/4 for x<0, 3/4 for x>=0

    lam_w = Fraction(1, 2)
    G_cdf = DiracCDF(Fraction(0))

    # Lambda_base (the "base" Lambda)
    Lambda_base = ConstantLambda(Fraction(1, 2))

    # Lambda_0 = lam*Lambda_base + (1-lam)*G_cdf
    # For x < 0: 1/2 * 1/2 + 1/2 * 0 = 1/4
    # For x >= 0: 1/2 * 1/2 + 1/2 * 1 = 3/4
    Lambda_0 = PiecewiseConstantLambda(
        breakpoints=[Fraction(0)],
        bp_values=[Fraction(3, 4)],
        interval_values=[Fraction(1, 4), Fraction(3, 4)],
        left_ext=Fraction(1, 4),
        right_ext=Fraction(3, 4),
    )

    lines.append(f"  lam={lam_w}, G=DiracCDF(0), Lambda_base=ConstantLambda(1/2)")
    lines.append(f"  Lambda_0: 1/4 for x<0, 3/4 for x>=0")
    lines.append(
        f"  Check: (1-lam)*G <= Lambda_0 <= lam+(1-lam)*G on key intervals:"
    )
    for x in [Fraction(-1), Fraction(0), Fraction(1)]:
        g_val  = G_cdf.evaluate(x)
        l0_val = Lambda_0.evaluate(x)
        lb = (1 - lam_w) * g_val
        ub = lam_w + (1 - lam_w) * g_val
        ok = lb <= l0_val <= ub
        lines.append(f"    x={x}: lb={_fmt(lb)}, Lambda_0={_fmt(l0_val)}, ub={_fmt(ub)}, ok={ok}")

    lines.append("")
    all_ok_left  = True
    all_ok_right = True
    for fname, F in cdfs:
        F_mix = MixtureCDF(F, G_cdf, lam_w)

        qm_base = compute_left_quantile(F, Lambda_base)
        qm_0    = compute_left_quantile(F_mix, Lambda_0)
        qp_base = compute_right_quantile(F, Lambda_base)
        qp_0    = compute_right_quantile(F_mix, Lambda_0)

        ok_left  = _eq(qm_base, qm_0)
        ok_right = _eq(qp_base, qp_0)
        if not ok_left:
            all_ok_left = False
        if not ok_right:
            all_ok_right = False

        lines.append(
            f"  F={fname}:  Q^-_base={_fmt(qm_base)}, Q^-_0(mix)={_fmt(qm_0)}, ok={ok_left} | "
            f"Q^+_base={_fmt(qp_base)}, Q^+_0(mix)={_fmt(qp_0)}, ok={ok_right}"
        )

    lines.append(f"\n  => All Q^- Prop7.4 checks: {all_ok_left}")
    lines.append(f"  => All Q^+ Prop7.4 checks: {all_ok_right}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    lines = []
    lines.append("=" * 72)
    lines.append("EXPERIMENT 7 — BV Mixture Representation and Fixed-Weight Mixing")
    lines.append("=" * 72)

    cdfs = [
        ("DiracCDF(0)",     DiracCDF(Fraction(0))),
        ("DiracCDF(1)",     DiracCDF(Fraction(1))),
        ("Bernoulli(0,1/2)",ShiftedBernoulliCDF(Fraction(0), Fraction(1, 2))),
        ("Uniform(0,1)",    UniformCDF(Fraction(0), Fraction(1))),
    ]

    # BV right-lsc Lambdas to test
    lambdas = [
        ("ConstantLambda(1/2)", ConstantLambda(Fraction(1, 2))),
        ("step_down 0.7->0.3", PiecewiseConstantLambda(
            [Fraction(0)], [Fraction(3, 10)],
            [Fraction(7, 10), Fraction(3, 10)],
            Fraction(7, 10), Fraction(3, 10))),
        ("step_up 0.3->0.7", PiecewiseConstantLambda(
            [Fraction(0)], [Fraction(7, 10)],
            [Fraction(3, 10), Fraction(7, 10)],
            Fraction(3, 10), Fraction(7, 10))),
        ("non_monotone", PiecewiseConstantLambda(
            [Fraction(-1), Fraction(1)],
            [Fraction(8, 10), Fraction(2, 10)],
            [Fraction(3, 10), Fraction(8, 10), Fraction(2, 10)],
            Fraction(3, 10), Fraction(2, 10))),
    ]

    lines.append("\n[Section 1] BV Jordan decomposition and mixture identity\n")
    for lname, lam in lambdas:
        test_bv_mixture(lines, lam, lname, cdfs)

    test_decreasing_special_case(lines, cdfs)
    test_proposition_7_4(lines, cdfs)

    report = "\n".join(lines)
    print(report)
    with open(RESULTS_FILE, "w") as f:
        f.write(report + "\n")
    print(f"\nResults saved to {RESULTS_FILE}")


if __name__ == "__main__":
    main()
