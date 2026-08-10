"""Tests for well-posedness, finiteness, constancy, and attainment properties."""

import math
import sys
import os
from fractions import Fraction

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.lambda_function import ConstantLambda, PiecewiseConstantLambda
from src.cdf import DiracCDF, ShiftedBernoulliCDF, UniformCDF, DiscreteCDF
from src.quantiles import compute_left_quantile, compute_right_quantile
from src.properties import (
    is_right_lsc,
    compute_N0,
    is_standard_representation,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _eq_inf(a, b):
    if math.isinf(a) and math.isinf(b):
        return (a > 0) == (b > 0)
    if math.isinf(a) or math.isinf(b):
        return False
    return Fraction(a) == Fraction(b)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_finiteness_left_tail():
    """If liminf_{x->-inf} Lambda(x) > 0 then Q^- > -inf for all test CDFs."""
    # Lambdas with positive left extension
    pos_lambdas = [
        ConstantLambda(Fraction(1, 2)),
        PiecewiseConstantLambda(
            [Fraction(0)], [Fraction(7, 10)],
            [Fraction(3, 10), Fraction(7, 10)],
            Fraction(3, 10), Fraction(7, 10),
        ),
        PiecewiseConstantLambda(
            [Fraction(0)], [Fraction(3, 10)],
            [Fraction(7, 10), Fraction(3, 10)],
            Fraction(7, 10), Fraction(3, 10),
        ),
    ]
    cdfs = [
        DiracCDF(Fraction(0)),
        DiracCDF(Fraction(1)),
        ShiftedBernoulliCDF(Fraction(0), Fraction(1, 2)),
        DiscreteCDF(
            [Fraction(-1), Fraction(0), Fraction(1)],
            [Fraction(1, 4), Fraction(1, 2), Fraction(1, 4)],
        ),
    ]
    for lam in pos_lambdas:
        left_ext = lam.left_extension()
        assert left_ext > 0, f"Precondition: left_ext={left_ext} should be > 0"
        for F in cdfs:
            qm = compute_left_quantile(F, lam)
            assert not (math.isinf(qm) and qm < 0), (
                f"Q^- should not be -inf for Lambda with left_ext={left_ext}, got {qm}"
            )


def test_infinity_left_tail():
    """If liminf_{x->-inf} Lambda(x) = 0 then there exists CDF with Q^- = -inf."""
    # Lambda with left_ext = 0
    lam_zero = PiecewiseConstantLambda(
        breakpoints=[Fraction(0)],
        bp_values=[Fraction(1)],
        interval_values=[Fraction(0), Fraction(1)],
        left_ext=Fraction(0),
        right_ext=Fraction(1),
    )
    assert lam_zero.left_extension() == Fraction(0)

    # DiracCDF(0): F(-inf) = 0 >= 0 = Lambda(-inf) -> Q^- = -inf
    F = DiracCDF(Fraction(0))
    qm = compute_left_quantile(F, lam_zero)
    assert math.isinf(qm) and qm < 0, f"Expected Q^- = -inf, got {qm}"

    # Another Lambda with zero left extension
    lam_zero2 = PiecewiseConstantLambda(
        breakpoints=[Fraction(1)],
        bp_values=[Fraction(1, 2)],
        interval_values=[Fraction(0), Fraction(1, 2)],
        left_ext=Fraction(0),
        right_ext=Fraction(1, 2),
    )
    qm2 = compute_left_quantile(DiracCDF(Fraction(0)), lam_zero2)
    assert math.isinf(qm2) and qm2 < 0, f"Expected Q^- = -inf, got {qm2}"


def test_dirac_constancy():
    """Q^-_Lambda(DiracCDF(c)) = c for right-lsc Lambda with Lambda(c) in (0,1)."""
    # ConstantLambda(1/2): Lambda(c) = 1/2 for all c -> constancy holds everywhere
    lam_const = ConstantLambda(Fraction(1, 2))
    assert is_right_lsc(lam_const) is True

    for c_int in range(-3, 4):
        c = Fraction(c_int)
        qm = compute_left_quantile(DiracCDF(c), lam_const)
        assert not math.isinf(qm), f"Q^- should be finite for c={c}"
        assert Fraction(qm) == c, f"Q^-_ConstantLambda(DiracCDF({c})) = {qm}, expected {c}"

    # Step-down Lambda: 7/10 on (-inf,0), 3/10 at [0,+inf) -> Lambda(c) > 0 for all c
    lam_dec = PiecewiseConstantLambda(
        [Fraction(0)], [Fraction(3, 10)],
        [Fraction(7, 10), Fraction(3, 10)],
        Fraction(7, 10), Fraction(3, 10),
    )
    assert is_right_lsc(lam_dec) is True

    for c_int in [-2, -1, 0, 1, 2]:
        c = Fraction(c_int)
        qm = compute_left_quantile(DiracCDF(c), lam_dec)
        assert not math.isinf(qm), f"Q^- should be finite for c={c} with step-down Lambda"
        assert Fraction(qm) == c, (
            f"Q^-_step_down(DiracCDF({c})) = {qm}, expected {c}"
        )


def test_attainment_right_lsc():
    """Under right-lsc Lambda: F(Q^-) >= Lambda(Q^-) (infimum is attained)."""
    rlsc_lambdas = [
        ConstantLambda(Fraction(1, 2)),
        PiecewiseConstantLambda(
            [Fraction(0)], [Fraction(7, 10)],
            [Fraction(3, 10), Fraction(7, 10)],
            Fraction(3, 10), Fraction(7, 10),
        ),
        PiecewiseConstantLambda(
            [Fraction(0)], [Fraction(3, 10)],
            [Fraction(7, 10), Fraction(3, 10)],
            Fraction(7, 10), Fraction(3, 10),
        ),
    ]
    cdfs = [
        DiracCDF(Fraction(0)),
        ShiftedBernoulliCDF(Fraction(0), Fraction(1, 2)),
        DiscreteCDF(
            [Fraction(-1), Fraction(0), Fraction(1)],
            [Fraction(1, 4), Fraction(1, 2), Fraction(1, 4)],
        ),
    ]
    for lam in rlsc_lambdas:
        assert is_right_lsc(lam) is True
        for F in cdfs:
            qm = compute_left_quantile(F, lam)
            if math.isinf(qm):
                continue  # ±inf treated as attained vacuously
            q_f = Fraction(qm)
            f_val = F.evaluate(q_f)
            l_val = lam.evaluate(q_f)
            assert f_val >= l_val, (
                f"Attainment failed: F({q_f})={f_val} < Lambda({q_f})={l_val}"
            )


def test_attainment_fails_non_right_lsc():
    """Non-right-lsc Lambda: attainment F(Q^-) >= Lambda(Q^-) may fail."""
    # Lambda(0) = 8/10, right_limit(0) = 3/10 (drops to the right -> not right_lsc)
    non_rlsc = PiecewiseConstantLambda(
        breakpoints=[Fraction(0)],
        bp_values=[Fraction(8, 10)],
        interval_values=[Fraction(8, 10), Fraction(3, 10)],
        left_ext=Fraction(8, 10),
        right_ext=Fraction(3, 10),
    )
    assert is_right_lsc(non_rlsc) is False

    # ShiftedBernoulliCDF(0, 1/2): F(0) = 1/2 < Lambda(0) = 8/10
    # Q^- = 0 (condition holds to the right: F.right(0) = 1/2 > Lambda.right(0) = 3/10)
    F = ShiftedBernoulliCDF(Fraction(0), Fraction(1, 2))
    qm = compute_left_quantile(F, non_rlsc)
    assert not math.isinf(qm)
    q_f = Fraction(qm)
    f_val = F.evaluate(q_f)
    l_val = non_rlsc.evaluate(q_f)
    # Attainment fails: F(Q^-) < Lambda(Q^-)
    assert f_val < l_val, (
        f"Expected attainment failure: F({q_f})={f_val} >= Lambda({q_f})={l_val}"
    )


def test_N0_computation():
    """compute_N0 returns correct inf{x: Lambda(x) = 0}."""
    # Lambda = 1/2 on (-inf,0), 0 at 0 and (0,+inf): N0 = 0
    lam_n0_zero = PiecewiseConstantLambda(
        [Fraction(0)], [Fraction(0)],
        [Fraction(1, 2), Fraction(0)],
        Fraction(1, 2), Fraction(0),
    )
    N0 = compute_N0(lam_n0_zero)
    assert N0 == Fraction(0), f"Expected N0=0, got {N0}"

    # ConstantLambda(1/2): never reaches 0, N0 = +inf
    lam_const = ConstantLambda(Fraction(1, 2))
    N0_const = compute_N0(lam_const)
    assert math.isinf(N0_const) and N0_const > 0, f"Expected N0=+inf, got {N0_const}"

    # Step-up Lambda: interval=[3/10, 7/10], never 0, N0 = +inf
    lam_up = PiecewiseConstantLambda(
        [Fraction(0)], [Fraction(7, 10)],
        [Fraction(3, 10), Fraction(7, 10)],
        Fraction(3, 10), Fraction(7, 10),
    )
    N0_up = compute_N0(lam_up)
    assert math.isinf(N0_up) and N0_up > 0, f"Expected N0=+inf for step-up, got {N0_up}"

    # Decreasing Lambda reaching 0 at bp=2: N0 = 2
    lam_dec = PiecewiseConstantLambda(
        [Fraction(0), Fraction(1), Fraction(2)],
        [Fraction(3, 4), Fraction(1, 2), Fraction(0)],
        [Fraction(1), Fraction(3, 4), Fraction(1, 2), Fraction(0)],
        Fraction(1), Fraction(0),
    )
    N0_dec = compute_N0(lam_dec)
    assert N0_dec == Fraction(2), f"Expected N0=2, got {N0_dec}"


def test_standard_representation():
    """is_standard_representation returns True/False correctly."""
    # Lambda = 0 at and after bp=0: standard repr
    lam_std = PiecewiseConstantLambda(
        [Fraction(0)], [Fraction(0)],
        [Fraction(1, 2), Fraction(0)],
        Fraction(1, 2), Fraction(0),
    )
    assert is_standard_representation(lam_std) is True

    # Decreasing to 0 at bp=2: standard repr
    lam_dec = PiecewiseConstantLambda(
        [Fraction(0), Fraction(1), Fraction(2)],
        [Fraction(3, 4), Fraction(1, 2), Fraction(0)],
        [Fraction(1), Fraction(3, 4), Fraction(1, 2), Fraction(0)],
        Fraction(1), Fraction(0),
    )
    assert is_standard_representation(lam_dec) is True

    # ConstantLambda(1/2): N0 = +inf (never reaches 0) -> vacuously True by convention
    lam_const = ConstantLambda(Fraction(1, 2))
    assert is_standard_representation(lam_const) is True

    # Lambda with right_ext = 0 (becomes 0 after bp=1): standard repr
    lam_zero_right = PiecewiseConstantLambda(
        [Fraction(1)], [Fraction(0)],
        [Fraction(1, 2), Fraction(0)],
        Fraction(1, 2), Fraction(0),
    )
    assert is_standard_representation(lam_zero_right) is True

    # Lambda that reaches 0 at bp=1 but is non-zero after bp=2:
    # N0=1, but Lambda(2) = 1/2 > 0 -> NOT standard repr
    lam_not_std = PiecewiseConstantLambda(
        [Fraction(0), Fraction(1), Fraction(2)],
        [Fraction(1, 2), Fraction(0), Fraction(1, 2)],
        [Fraction(1), Fraction(1, 2), Fraction(1, 2), Fraction(1, 2)],
        Fraction(1), Fraction(1, 2),
    )
    assert is_standard_representation(lam_not_std) is False
