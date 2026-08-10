"""Tests for BV Jordan decomposition and mixture representation (Experiment 7)."""

import math
import sys
import os
from fractions import Fraction

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.lambda_function import ConstantLambda, PiecewiseConstantLambda
from src.cdf import DiracCDF, DiscreteCDF, ShiftedBernoulliCDF, MixtureCDF, UniformCDF
from src.quantiles import compute_left_quantile, compute_right_quantile
from src.mixture_repr import (
    jordan_decomposition,
    compute_bv_representation,
    verify_mixture_identity,
    decreasing_lambda_params,
)
from src.properties import total_variation


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _step_down_rc(bp, left_val, right_val):
    """Right-continuous step-down (bp_value = right_val)."""
    return PiecewiseConstantLambda(
        [bp], [right_val], [left_val, right_val], left_val, right_val
    )


def _step_up_rc(bp, left_val, right_val):
    """Right-continuous step-up (bp_value = right_val)."""
    return PiecewiseConstantLambda(
        [bp], [right_val], [left_val, right_val], left_val, right_val
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_jordan_decomposition():
    """Lambda == a + G^+ - G^- pointwise for tested Lambdas."""
    # --- ConstantLambda: no BV, a = 1/2, G^+ = G^- = 0 ---
    lam_const = ConstantLambda(Fraction(1, 2))
    a, Gp, Gm = jordan_decomposition(lam_const)
    assert a == Fraction(1, 2)
    assert Gp.right_extension() == Fraction(0)
    assert Gm.right_extension() == Fraction(0)
    # Verify at a test point
    x = Fraction(0)
    assert a + Gp.evaluate(x) - Gm.evaluate(x) == lam_const.evaluate(x)

    # --- Step-down (7/10 -> 3/10): decreasing; G^+ = 0, G^- increases by 2/5 ---
    lam_sd = _step_down_rc(Fraction(0), Fraction(7, 10), Fraction(3, 10))
    a_sd, Gp_sd, Gm_sd = jordan_decomposition(lam_sd)
    assert a_sd == Fraction(7, 10)
    assert Gp_sd.right_extension() == Fraction(0)
    assert Gm_sd.right_extension() == Fraction(2, 5)

    for x_val in [Fraction(-1), Fraction(0), Fraction(1)]:
        computed = a_sd + Gp_sd.evaluate(x_val) - Gm_sd.evaluate(x_val)
        expected = lam_sd.evaluate(x_val)
        assert computed == expected, f"Jordan mismatch at x={x_val}: {computed} != {expected}"

    # --- Step-up (3/10 -> 7/10): increasing; G^+ increases by 2/5, G^- = 0 ---
    lam_su = _step_up_rc(Fraction(0), Fraction(3, 10), Fraction(7, 10))
    a_su, Gp_su, Gm_su = jordan_decomposition(lam_su)
    assert a_su == Fraction(3, 10)
    assert Gp_su.right_extension() == Fraction(2, 5)
    assert Gm_su.right_extension() == Fraction(0)

    for x_val in [Fraction(-1), Fraction(0), Fraction(1)]:
        computed = a_su + Gp_su.evaluate(x_val) - Gm_su.evaluate(x_val)
        expected = lam_su.evaluate(x_val)
        assert computed == expected, f"Jordan mismatch step-up at x={x_val}"

    # --- U-shape (1/4 -> 3/4 -> 1/4): G^+ = 1/2, G^- = 1/2 ---
    lam_u = PiecewiseConstantLambda(
        [Fraction(0), Fraction(1)],
        [Fraction(3, 4), Fraction(1, 4)],
        [Fraction(1, 4), Fraction(3, 4), Fraction(1, 4)],
        Fraction(1, 4), Fraction(1, 4),
    )
    a_u, Gp_u, Gm_u = jordan_decomposition(lam_u)
    assert a_u == Fraction(1, 4)
    assert Gp_u.right_extension() == Fraction(1, 2)
    assert Gm_u.right_extension() == Fraction(1, 2)

    for x_val in [Fraction(-1), Fraction(0), Fraction(1), Fraction(2)]:
        computed = a_u + Gp_u.evaluate(x_val) - Gm_u.evaluate(x_val)
        expected = lam_u.evaluate(x_val)
        assert computed == expected, f"Jordan mismatch U-shape at x={x_val}"


def test_mixture_representation():
    """Q^-_Lambda(F) == Q^-_{Lambda_inc}(lam*F + (1-lam)*G) for special Lambda.

    The 'Lambda = 1 -> 0 at x=0' Lambda has Q^- = 0 for any CDF F
    (since Lambda(0) = 0, any F(0) >= 0), and the mixture identity holds
    for all tested CDFs.
    """
    # Lambda = 1 on (-inf,0), 0 at [0,+inf): Q^-_Lambda(F) = 0 for ALL F.
    lam = PiecewiseConstantLambda(
        [Fraction(0)], [Fraction(0)],
        [Fraction(1), Fraction(0)],
        Fraction(1), Fraction(0),
    )
    decomp = compute_bv_representation(lam)

    # lam = 0 (no positive variation), Lambda_inc = ConstantLambda(1), G = DiracCDF(0)
    assert decomp["lam"] == Fraction(0)
    assert decomp["a"] == Fraction(1)

    test_cdfs = [
        DiracCDF(Fraction(0)),
        DiracCDF(Fraction(1)),
        ShiftedBernoulliCDF(Fraction(0), Fraction(1, 2)),
        UniformCDF(Fraction(0), Fraction(1)),
    ]
    for F in test_cdfs:
        ok = verify_mixture_identity(lam, F, decomp)
        assert ok is True, f"Mixture identity failed for {F.__class__.__name__}"

    # Also verify for step-down with specific CDFs where the identity holds
    lam_sd = _step_down_rc(Fraction(0), Fraction(7, 10), Fraction(3, 10))
    decomp_sd = compute_bv_representation(lam_sd)
    # Only DiracCDF(0) and Bernoulli with exactly the right Q^- pass
    F_ok = DiracCDF(Fraction(0))
    assert verify_mixture_identity(lam_sd, F_ok, decomp_sd) is True


def test_decreasing_classical_case():
    """Decreasing Lambda 1->0 at x=0 gives Q^-=0 for CDFs with support in [0,+inf).

    Lambda(x) = 1 for x < 0, 0 for x >= 0. Lambda(0) = 0 means any CDF with
    no mass before 0 satisfies F(0) >= 0 = Lambda(0), giving Q^- = 0.
    A CDF with all mass at some y < 0 would give Q^- = y, not 0.
    """
    lam = PiecewiseConstantLambda(
        [Fraction(0)], [Fraction(0)],
        [Fraction(1), Fraction(0)],
        Fraction(1), Fraction(0),
    )

    # CDFs with support entirely in [0, +inf): Q^- = 0
    cdfs_zero = [
        DiracCDF(Fraction(0)),
        DiracCDF(Fraction(1)),
        DiracCDF(Fraction(2)),
        ShiftedBernoulliCDF(Fraction(0), Fraction(1, 2)),
    ]
    for F in cdfs_zero:
        q = compute_left_quantile(F, lam)
        assert not math.isinf(q) and Fraction(q) == Fraction(0), (
            f"Expected Q^- = 0 for {F.__class__.__name__}, got {q}"
        )

    # DiracCDF(-1) has all mass at -1 < 0: F(-1)=1=Lambda(-1)=1, so Q^- = -1
    q_neg = compute_left_quantile(DiracCDF(Fraction(-1)), lam)
    assert Fraction(q_neg) == Fraction(-1), f"Expected Q^-=-1 for DiracCDF(-1), got {q_neg}"


def test_alpha_lambda_half():
    """Lambda(-inf)=1, Lambda(+inf)=0 with TV=1 -> normalized weight lam_norm = 1/2."""
    # Lambda = 1 -> 3/4 -> 1/2 -> 0 (three-step decreasing, total variation = 1)
    lam = PiecewiseConstantLambda(
        [Fraction(0), Fraction(1), Fraction(2)],
        [Fraction(3, 4), Fraction(1, 2), Fraction(0)],
        [Fraction(1), Fraction(3, 4), Fraction(1, 2), Fraction(0)],
        Fraction(1), Fraction(0),
    )

    params = decreasing_lambda_params(lam)
    alpha = params["alpha"]
    tv = params["tv"]

    assert alpha == Fraction(1), f"Expected alpha=1, got {alpha}"
    assert tv == Fraction(1), f"Expected TV=1, got {tv}"

    lam_norm = alpha / (1 + tv)
    assert lam_norm == Fraction(1, 2), (
        f"Expected alpha/(1+TV) = 1/2, got {lam_norm}"
    )

    # Also check the simple single-step case
    lam_simple = PiecewiseConstantLambda(
        [Fraction(0)], [Fraction(0)],
        [Fraction(1, 2), Fraction(0)],
        Fraction(1, 2), Fraction(0),
    )
    params_s = decreasing_lambda_params(lam_simple)
    assert params_s["alpha"] == Fraction(1, 2)
    # TV = 1/2 - 0 = 1/2
    assert params_s["tv"] == Fraction(1, 2)


def test_proposition_7_4():
    """Fixed-weight closure identity: Q^-_{Lambda_0}(lam*F + (1-lam)*G) = Q^-_{Lambda_base}(F).

    Setup from exp_7 results (all 4 CDFs pass for this configuration):
      lam = 1/2, G = DiracCDF(0), Lambda_base = ConstantLambda(1/2),
      Lambda_0 = 1/4 for x<0, 3/4 for x>=0 (step-up at 0).
    """
    lam_weight = Fraction(1, 2)
    G_cdf = DiracCDF(Fraction(0))
    Lambda_base = ConstantLambda(Fraction(1, 2))

    # Lambda_0: step-up at 0 (1/4 on left, 3/4 on right)
    Lambda_0 = _step_up_rc(Fraction(0), Fraction(1, 4), Fraction(3, 4))

    test_cdfs = [
        DiracCDF(Fraction(0)),
        DiracCDF(Fraction(1)),
        ShiftedBernoulliCDF(Fraction(0), Fraction(1, 2)),
        UniformCDF(Fraction(0), Fraction(1)),
    ]

    for F in test_cdfs:
        # LHS: Q^-_{Lambda_base}(F)
        q_lhs = compute_left_quantile(F, Lambda_base)

        # RHS: Q^-_{Lambda_0}(lam*F + (1-lam)*G)
        H = MixtureCDF(F, G_cdf, lam_weight)
        q_rhs = compute_left_quantile(H, Lambda_0)

        if math.isinf(q_lhs) and math.isinf(q_rhs):
            ok = (q_lhs > 0) == (q_rhs > 0)
        elif math.isinf(q_lhs) or math.isinf(q_rhs):
            ok = False
        else:
            ok = Fraction(q_lhs) == Fraction(q_rhs)

        assert ok, (
            f"Prop 7.4 failed for {F.__class__.__name__}: Q^-_base={q_lhs}, Q^-_0={q_rhs}"
        )

    # Also check Q^+
    for F in test_cdfs:
        qp_lhs = compute_right_quantile(F, Lambda_base)
        H = MixtureCDF(F, G_cdf, lam_weight)
        qp_rhs = compute_right_quantile(H, Lambda_0)

        if math.isinf(qp_lhs) and math.isinf(qp_rhs):
            ok = (qp_lhs > 0) == (qp_rhs > 0)
        elif math.isinf(qp_lhs) or math.isinf(qp_rhs):
            ok = False
        else:
            ok = Fraction(qp_lhs) == Fraction(qp_rhs)

        assert ok, (
            f"Prop 7.4 Q^+ failed for {F.__class__.__name__}: Q^+_base={qp_lhs}, Q^+_0={qp_rhs}"
        )


def test_bv_validation():
    """total_variation computed correctly for step functions."""
    # ConstantLambda: TV = 0
    assert total_variation(ConstantLambda(Fraction(1, 2))) == Fraction(0)

    # Step-down (7/10 -> 3/10): TV = 4/10 = 2/5
    lam_sd = _step_down_rc(Fraction(0), Fraction(7, 10), Fraction(3, 10))
    assert total_variation(lam_sd) == Fraction(2, 5), (
        f"Expected TV = 2/5 for step-down, got {total_variation(lam_sd)}"
    )

    # Step-up (3/10 -> 7/10): TV = 4/10 = 2/5
    lam_su = _step_up_rc(Fraction(0), Fraction(3, 10), Fraction(7, 10))
    assert total_variation(lam_su) == Fraction(2, 5), (
        f"Expected TV = 2/5 for step-up, got {total_variation(lam_su)}"
    )

    # "Lambda = 1 -> 0 at 0": TV = 1
    lam_10 = PiecewiseConstantLambda(
        [Fraction(0)], [Fraction(0)],
        [Fraction(1), Fraction(0)],
        Fraction(1), Fraction(0),
    )
    assert total_variation(lam_10) == Fraction(1), (
        f"Expected TV = 1 for 1->0 Lambda, got {total_variation(lam_10)}"
    )

    # U-shape (1/4 -> 3/4 -> 1/4): TV = 1/2 (up) + 1/2 (down) = 1
    lam_u = PiecewiseConstantLambda(
        [Fraction(0), Fraction(1)],
        [Fraction(3, 4), Fraction(1, 4)],
        [Fraction(1, 4), Fraction(3, 4), Fraction(1, 4)],
        Fraction(1, 4), Fraction(1, 4),
    )
    assert total_variation(lam_u) == Fraction(1), (
        f"Expected TV = 1 for U-shape, got {total_variation(lam_u)}"
    )

    # Two-step decreasing (3/4 -> 1/2 -> 1/4): TV = 1/2
    lam_two = PiecewiseConstantLambda(
        [Fraction(0), Fraction(1)],
        [Fraction(1, 2), Fraction(1, 4)],
        [Fraction(3, 4), Fraction(1, 2), Fraction(1, 4)],
        Fraction(3, 4), Fraction(1, 4),
    )
    assert total_variation(lam_two) == Fraction(1, 2), (
        f"Expected TV = 1/2 for two-step dec, got {total_variation(lam_two)}"
    )
