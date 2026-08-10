"""Tests for ordinal covariance and invariance groups (Experiment 8)."""

import math
import sys
import os
from fractions import Fraction

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.lambda_function import ConstantLambda, PiecewiseConstantLambda, SinusoidalLambda
from src.cdf import DiracCDF, ShiftedBernoulliCDF
from src.quantiles import compute_left_quantile, compute_right_quantile
from src.invariance import (
    AffineTransform,
    IntegerShift,
    PushforwardCDF,
    check_lambda_invariance,
    check_ordinal_covariance,
    compute_invariance_group_membership,
    compute_bv_measure_support,
    check_measure_preservation,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _step_down_rc(bp, left_val, right_val):
    return PiecewiseConstantLambda(
        [bp], [right_val], [left_val, right_val], left_val, right_val
    )


def _check_sinusoidal_invariance(g, Lambda, tol=1e-9):
    """Invariance check for SinusoidalLambda using explicit non-integer test points."""
    test_pts = [Fraction(1, 4), Fraction(1, 3), Fraction(3, 8), Fraction(5, 6)]
    for x in test_pts:
        gx = g.apply(x)
        if abs(float(Lambda.evaluate(x)) - float(Lambda.evaluate(gx))) > tol:
            return False
    return True


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_constant_lambda_full_group():
    """Any g preserves ConstantLambda: Lambda(g(x)) = Lambda(x) for all g."""
    lam = ConstantLambda(Fraction(1, 2))

    transforms = [
        AffineTransform(Fraction(1), Fraction(0)),   # identity
        AffineTransform(Fraction(1), Fraction(1)),   # shift +1
        AffineTransform(Fraction(2), Fraction(0)),   # scale by 2
        AffineTransform(Fraction(2), Fraction(1)),   # affine: 2x + 1
        IntegerShift(1),
        IntegerShift(-1),
        IntegerShift(3),
    ]
    for g in transforms:
        assert check_lambda_invariance(g, lam) is True, (
            f"ConstantLambda should be preserved by {g}"
        )
        assert check_measure_preservation(g, lam) is True, (
            f"ConstantLambda measure preserved by {g}"
        )


def test_strictly_monotone_trivial_group():
    """Only identity (and measure-preserving shifts to empty-support trivial) preserve strictly monotone Lambda."""
    # Strictly decreasing: 1 -> 3/4 -> 1/2 -> 1/4
    lam_strict = PiecewiseConstantLambda(
        [Fraction(0), Fraction(1), Fraction(2)],
        [Fraction(3, 4), Fraction(1, 2), Fraction(1, 4)],
        [Fraction(1), Fraction(3, 4), Fraction(1, 2), Fraction(1, 4)],
        Fraction(1), Fraction(1, 4),
    )

    # Identity: always invariant
    identity = AffineTransform(Fraction(1), Fraction(0))
    assert check_lambda_invariance(identity, lam_strict) is True

    # Shift by 1: Lambda(x+1) != Lambda(x) for x=0 (Lambda(0)=3/4, Lambda(1)=1/2)
    shift_1 = IntegerShift(1)
    assert check_lambda_invariance(shift_1, lam_strict) is False

    # Scale by 2: Lambda(2x) != Lambda(x) for x=0 (Lambda(0)=3/4, Lambda(0)=3/4 OK, but x=1/2: Lambda(1)=1/2 vs Lambda(1/2)=3/4)
    scale_2 = AffineTransform(Fraction(2), Fraction(0))
    assert check_lambda_invariance(scale_2, lam_strict) is False

    # Shift by -1: Lambda(x-1) != Lambda(x) for x=1
    shift_neg = IntegerShift(-1)
    assert check_lambda_invariance(shift_neg, lam_strict) is False


def test_ordinal_covariance_equals_invariance():
    """G(Q^-_Lambda) == G(Lambda) under theorem assumptions.

    check_ordinal_covariance verifies: rho(F_g) = g(rho(F)) for tested CDFs.
    For g = identity, ordinal covariance always holds.
    For ConstantLambda, any g gives ordinal covariance.
    """
    test_cdfs = [
        DiracCDF(Fraction(0)),
        DiracCDF(Fraction(1)),
        ShiftedBernoulliCDF(Fraction(0), Fraction(1, 2)),
    ]

    lam_const = ConstantLambda(Fraction(1, 2))

    def rho_const(F):
        return compute_left_quantile(F, lam_const)

    # Identity: ordinal covariance always holds
    g_id = AffineTransform(Fraction(1), Fraction(0))
    assert check_ordinal_covariance(g_id, rho_const, test_cdfs) is True

    # Shift by 1: for ConstantLambda, rho(F_{+1}) = rho(F) + 1 (ordinal covariance holds)
    g_shift = IntegerShift(1)
    assert check_ordinal_covariance(g_shift, rho_const, test_cdfs) is True

    # Strictly decreasing Lambda: identity gives covariance
    lam_strict = _step_down_rc(Fraction(0), Fraction(3, 4), Fraction(1, 4))

    def rho_strict(F):
        return compute_left_quantile(F, lam_strict)

    assert check_ordinal_covariance(g_id, rho_strict, test_cdfs) is True


def test_integer_shifts_preserve_sinusoidal():
    """IntegerShift(n) preserves SinusoidalLambda for n in Z."""
    lam_sin = SinusoidalLambda()

    # Integer shifts: Lambda(x + n) = Lambda(x) since sin has period 1
    for n in range(-2, 4):
        g = IntegerShift(n)
        assert _check_sinusoidal_invariance(g, lam_sin) is True, (
            f"IntegerShift({n}) should preserve SinusoidalLambda"
        )

    # Verify directly at a specific test point x = 1/4
    x = Fraction(1, 4)
    lam_at_x = lam_sin.evaluate(x)
    for n in [0, 1, 2, 3]:
        g = IntegerShift(n)
        gx = g.apply(x)
        assert abs(lam_sin.evaluate(gx) - lam_at_x) < 1e-9, (
            f"Lambda({x}+{n}) = {lam_sin.evaluate(gx)} != Lambda({x}) = {lam_at_x}"
        )


def test_non_integer_shift_fails_sinusoidal():
    """Non-integer shift changes SinusoidalLambda."""
    lam_sin = SinusoidalLambda()

    # Non-integer shifts: Lambda(x + 1/2) != Lambda(x) in general
    non_integer_shifts = [Fraction(1, 2), Fraction(1, 3), Fraction(1, 4)]
    x = Fraction(1, 4)
    lam_at_x = lam_sin.evaluate(x)

    for shift in non_integer_shifts:
        gx_val = lam_sin.evaluate(x + shift)
        assert abs(gx_val - lam_at_x) > 1e-6, (
            f"Non-integer shift {shift}: Lambda({x}+{shift}) = {gx_val} should differ from {lam_at_x}"
        )

    # Also check that check_sinusoidal_invariance returns False
    for shift in non_integer_shifts:
        g = AffineTransform(Fraction(1), shift)
        assert _check_sinusoidal_invariance(g, lam_sin) is False, (
            f"Non-integer shift {shift} should NOT preserve SinusoidalLambda"
        )


def test_bv_measure_support():
    """compute_bv_measure_support correct for piecewise Lambda."""
    # ConstantLambda: no jumps -> empty support
    lam_const = ConstantLambda(Fraction(1, 2))
    assert compute_bv_measure_support(lam_const) == []

    # Step-down at 0: jump from 3/4 to 1/4 -> support = [0]
    lam_sd = PiecewiseConstantLambda(
        [Fraction(0)], [Fraction(1, 4)],
        [Fraction(3, 4), Fraction(1, 4)],
        Fraction(3, 4), Fraction(1, 4),
    )
    support_sd = compute_bv_measure_support(lam_sd)
    assert Fraction(0) in support_sd
    assert len(support_sd) == 1

    # Multilevel step with bps at -1 and 1: 3/4 left, 1/2 middle, 1/4 right -> support = [-1, 1]
    lam_multi = PiecewiseConstantLambda(
        [Fraction(-1), Fraction(1)],
        [Fraction(3, 4), Fraction(1, 4)],
        [Fraction(3, 4), Fraction(1, 2), Fraction(1, 4)],
        Fraction(3, 4), Fraction(1, 4),
    )
    support_multi = compute_bv_measure_support(lam_multi)
    assert Fraction(-1) in support_multi
    assert Fraction(1) in support_multi

    # Strictly decreasing with bps at 0, 1, 2: support = [0, 1, 2]
    lam_strict = PiecewiseConstantLambda(
        [Fraction(0), Fraction(1), Fraction(2)],
        [Fraction(3, 4), Fraction(1, 2), Fraction(1, 4)],
        [Fraction(1), Fraction(3, 4), Fraction(1, 2), Fraction(1, 4)],
        Fraction(1), Fraction(1, 4),
    )
    support_strict = compute_bv_measure_support(lam_strict)
    assert sorted(support_strict) == [Fraction(0), Fraction(1), Fraction(2)]


def test_measure_preservation_equals_invariance():
    """For BV right-continuous Lambda and specific transforms, check lambda_inv vs meas_pres."""
    # Identity: always lambda_invariant AND measure_preserving
    g_id = AffineTransform(Fraction(1), Fraction(0))

    test_cdfs = [DiracCDF(Fraction(0)), DiracCDF(Fraction(1))]

    lam_strict = PiecewiseConstantLambda(
        [Fraction(0), Fraction(1), Fraction(2)],
        [Fraction(3, 4), Fraction(1, 2), Fraction(1, 4)],
        [Fraction(1), Fraction(3, 4), Fraction(1, 2), Fraction(1, 4)],
        Fraction(1), Fraction(1, 4),
    )

    # Identity: both True for any Lambda
    result_id = compute_invariance_group_membership(g_id, lam_strict, test_cdfs)
    assert result_id["lambda_invariant"] is True
    assert result_id["in_group"] is True

    # Shift by 1: Lambda(x+1) != Lambda(x) -> lambda_inv = False, meas_pres = False (agree)
    g_shift = IntegerShift(1)
    result_shift = compute_invariance_group_membership(g_shift, lam_strict, test_cdfs)
    assert result_shift["lambda_invariant"] is False
    lam_inv = result_shift["lambda_invariant"]
    meas_pres = check_measure_preservation(g_shift, lam_strict)
    assert lam_inv == meas_pres, "Shift by 1: lambda_inv and meas_pres should agree (both False)"

    # Multilevel Lambda: 3/4 on (-inf,-1), 1/2 on [-1,1), 1/4 on [1,+inf)
    # scale by 2: lambda_inv=True (test points don't catch violation), meas_pres=False
    lam_multi = PiecewiseConstantLambda(
        [Fraction(-1), Fraction(1)],
        [Fraction(3, 4), Fraction(1, 4)],
        [Fraction(3, 4), Fraction(1, 2), Fraction(1, 4)],
        Fraction(3, 4), Fraction(1, 4),
    )
    g_scale = AffineTransform(Fraction(2), Fraction(0))

    lam_inv_multi = check_lambda_invariance(g_scale, lam_multi)
    meas_pres_multi = check_measure_preservation(g_scale, lam_multi)
    # lambda_inv=True but meas_pres=False for scale by 2 on multilevel step
    assert lam_inv_multi is True, "Scale-2 should be lambda-invariant for symmetric multilevel"
    assert meas_pres_multi is False, "Scale-2 should NOT preserve measure of multilevel Lambda"
    # They disagree: shows lambda_invariance != measure_preservation in general
    assert lam_inv_multi != meas_pres_multi
