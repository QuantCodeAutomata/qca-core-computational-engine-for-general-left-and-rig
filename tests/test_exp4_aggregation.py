"""Tests for aggregation identities (Proposition 4.1) and Example 4.2."""

import math
import sys
import os
from fractions import Fraction

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.lambda_function import ConstantLambda, PiecewiseConstantLambda
from src.cdf import DiracCDF, DiscreteCDF, UniformCDF, ShiftedBernoulliCDF
from src.quantiles import compute_left_quantile, compute_right_quantile
from src.aggregation import (
    pointwise_min, pointwise_max, pointwise_inf,
    verify_inf_aggregation_right, verify_min_aggregation_left,
)


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

def _make_step_down(bp, left_val, right_val):
    """Step-down Lambda: left_val on (-inf,bp), drops to right_val at bp and beyond."""
    return PiecewiseConstantLambda(
        [bp], [left_val],
        [left_val, right_val],
        left_val, right_val,
    )


def _make_step_up(bp, left_val, right_val):
    """Step-up Lambda: left_val on (-inf,bp), jumps to right_val at bp and beyond."""
    return PiecewiseConstantLambda(
        [bp], [right_val],
        [left_val, right_val],
        left_val, right_val,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_inf_aggregation_right():
    """inf_i Q^+_{Li}(F) == Q^+_{inf Li}(F) for tested families (Proposition 4.1)."""
    # Family: constant Lambdas at 1/4, 1/2, 3/4
    family_const = [
        ConstantLambda(Fraction(1, 4)),
        ConstantLambda(Fraction(1, 2)),
        ConstantLambda(Fraction(3, 4)),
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
    for F in cdfs:
        assert verify_inf_aggregation_right(family_const, F), (
            f"inf-right aggregation failed for constants family, F={F.__class__.__name__}"
        )

    # Family: step-downs at different breakpoints
    family_step_downs = [
        _make_step_down(Fraction(-1), Fraction(3, 4), Fraction(1, 4)),
        _make_step_down(Fraction(0), Fraction(3, 4), Fraction(1, 4)),
        _make_step_down(Fraction(1), Fraction(3, 4), Fraction(1, 4)),
    ]
    for F in cdfs:
        assert verify_inf_aggregation_right(family_step_downs, F), (
            f"inf-right aggregation failed for step-downs family"
        )

    # Mixed family
    family_mixed = [
        ConstantLambda(Fraction(1, 2)),
        _make_step_down(Fraction(0), Fraction(3, 4), Fraction(1, 4)),
    ]
    for F in cdfs:
        assert verify_inf_aggregation_right(family_mixed, F), (
            f"inf-right aggregation failed for mixed family"
        )


def test_min_aggregation_left():
    """min_i Q^-_{Li}(F) == Q^-_{min Li}(F) for tested families (Proposition 4.1)."""
    family_const = [
        ConstantLambda(Fraction(1, 4)),
        ConstantLambda(Fraction(1, 2)),
        ConstantLambda(Fraction(3, 4)),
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
    for F in cdfs:
        assert verify_min_aggregation_left(family_const, F), (
            f"min-left aggregation failed for constants family"
        )

    family_step_downs = [
        _make_step_down(Fraction(-1), Fraction(3, 4), Fraction(1, 4)),
        _make_step_down(Fraction(0), Fraction(3, 4), Fraction(1, 4)),
        _make_step_down(Fraction(1), Fraction(3, 4), Fraction(1, 4)),
    ]
    for F in cdfs:
        assert verify_min_aggregation_left(family_step_downs, F), (
            f"min-left aggregation failed for step-downs family"
        )


def test_max_fails_left():
    """max aggregation identity Q^-_{max Li}(F) = max_i Q^-_{Li}(F) does NOT hold in general.

    Concrete counterexample:
    L1 = step-up at 0 (1/4 -> 3/4), L2 = ConstantLambda(1/2).
    F has atom 1/4 at -1, atom 1/4 at 0, atom 1/2 at 1.
    Q^-_L1 = -1, Q^-_L2 = 0  =>  max = 0.
    But Q^-_{max(L1,L2)} = 1  (max lambda delays the crossing).
    """
    # L1: step-up at 0 (1/4 on left, 3/4 on right)
    L1 = _make_step_up(Fraction(0), Fraction(1, 4), Fraction(3, 4))
    L2 = ConstantLambda(Fraction(1, 2))
    F = DiscreteCDF(
        [Fraction(-1), Fraction(0), Fraction(1)],
        [Fraction(1, 4), Fraction(1, 4), Fraction(1, 2)],
    )

    qm_L1 = compute_left_quantile(F, L1)
    qm_L2 = compute_left_quantile(F, L2)
    max_individual = max(Fraction(qm_L1), Fraction(qm_L2))

    Lambda_max = pointwise_max([L1, L2])
    qm_max = compute_left_quantile(F, Lambda_max)

    assert not math.isinf(qm_max), "Q^-_max should be finite"
    assert Fraction(qm_max) > max_individual, (
        f"Expected Q^-_max={qm_max} > max_individual={max_individual} "
        f"(Q^-_L1={qm_L1}, Q^-_L2={qm_L2})"
    )

    # Also verify min aggregation holds for the same lambdas
    assert verify_min_aggregation_left([L1, L2], F), (
        "Min-left aggregation should hold for the same lambdas"
    )


def test_example_4_2_q_minus_lambda1():
    """Q^-_{Lambda_1}(UniformCDF) == 1/4 (Example 4.2)."""
    F = UniformCDF(Fraction(0), Fraction(1))
    # Lambda_1: 3/4 for x <= 1/4, 1/4 for x > 1/4
    Lambda_1 = PiecewiseConstantLambda(
        breakpoints=[Fraction(1, 4)],
        bp_values=[Fraction(3, 4)],
        interval_values=[Fraction(3, 4), Fraction(1, 4)],
        left_ext=Fraction(3, 4),
        right_ext=Fraction(1, 4),
    )
    qm = compute_left_quantile(F, Lambda_1)
    assert not math.isinf(qm)
    assert Fraction(qm) == Fraction(1, 4), f"Expected Q^- = 1/4, got {qm}"


def test_example_4_2_q_minus_lambda2():
    """Q^-_{Lambda_2}(UniformCDF) == 3/4 (Example 4.2)."""
    F = UniformCDF(Fraction(0), Fraction(1))
    # Lambda_2: 3/4 for x <= 3/4, 1/4 for x > 3/4
    Lambda_2 = PiecewiseConstantLambda(
        breakpoints=[Fraction(3, 4)],
        bp_values=[Fraction(3, 4)],
        interval_values=[Fraction(3, 4), Fraction(1, 4)],
        left_ext=Fraction(3, 4),
        right_ext=Fraction(1, 4),
    )
    qm = compute_left_quantile(F, Lambda_2)
    assert not math.isinf(qm)
    assert Fraction(qm) == Fraction(3, 4), f"Expected Q^- = 3/4, got {qm}"


def test_example_4_2_q_minus_max():
    """Q^-_{max(Lambda_1,Lambda_2)}(UniformCDF) == 3/4 (Example 4.2)."""
    F = UniformCDF(Fraction(0), Fraction(1))
    Lambda_1 = PiecewiseConstantLambda(
        [Fraction(1, 4)], [Fraction(3, 4)],
        [Fraction(3, 4), Fraction(1, 4)],
        Fraction(3, 4), Fraction(1, 4),
    )
    Lambda_2 = PiecewiseConstantLambda(
        [Fraction(3, 4)], [Fraction(3, 4)],
        [Fraction(3, 4), Fraction(1, 4)],
        Fraction(3, 4), Fraction(1, 4),
    )
    Lambda_max = pointwise_max([Lambda_1, Lambda_2])
    qm = compute_left_quantile(F, Lambda_max)
    assert not math.isinf(qm)
    assert Fraction(qm) == Fraction(3, 4), f"Expected Q^- = 3/4, got {qm}"


def test_pointwise_min():
    """pointwise_min result is correct at all breakpoints."""
    L1 = PiecewiseConstantLambda(
        [Fraction(0)], [Fraction(7, 10)],
        [Fraction(3, 10), Fraction(7, 10)],
        Fraction(3, 10), Fraction(7, 10),
    )
    L2 = PiecewiseConstantLambda(
        [Fraction(0)], [Fraction(3, 10)],
        [Fraction(7, 10), Fraction(3, 10)],
        Fraction(7, 10), Fraction(3, 10),
    )
    min_L = pointwise_min([L1, L2])

    # On (-inf, 0): min(3/10, 7/10) = 3/10
    assert min_L.left_limit(Fraction(0)) == Fraction(3, 10), \
        f"left_limit at 0: {min_L.left_limit(Fraction(0))}"

    # At bp=0: min(L1(0), L2(0)) = min(7/10, 3/10) = 3/10
    assert min_L.evaluate(Fraction(0)) == Fraction(3, 10), \
        f"at 0: {min_L.evaluate(Fraction(0))}"

    # On (0, +inf): min(7/10, 3/10) = 3/10
    assert min_L.right_limit(Fraction(0)) == Fraction(3, 10), \
        f"right_limit at 0: {min_L.right_limit(Fraction(0))}"

    # Three-way min
    L3 = ConstantLambda(Fraction(1, 2))
    min3 = pointwise_min([L1, L2, L3])
    assert min3.evaluate(Fraction(0)) == Fraction(3, 10)
    assert min3.left_limit(Fraction(0)) == Fraction(3, 10)
    assert min3.right_limit(Fraction(0)) == Fraction(3, 10)


def test_pointwise_max():
    """pointwise_max result is correct at all breakpoints."""
    L1 = PiecewiseConstantLambda(
        [Fraction(0)], [Fraction(7, 10)],
        [Fraction(3, 10), Fraction(7, 10)],
        Fraction(3, 10), Fraction(7, 10),
    )
    L2 = PiecewiseConstantLambda(
        [Fraction(0)], [Fraction(3, 10)],
        [Fraction(7, 10), Fraction(3, 10)],
        Fraction(7, 10), Fraction(3, 10),
    )
    max_L = pointwise_max([L1, L2])

    # On (-inf, 0): max(3/10, 7/10) = 7/10
    assert max_L.left_limit(Fraction(0)) == Fraction(7, 10), \
        f"left_limit at 0: {max_L.left_limit(Fraction(0))}"

    # At bp=0: max(L1(0), L2(0)) = max(7/10, 3/10) = 7/10
    assert max_L.evaluate(Fraction(0)) == Fraction(7, 10), \
        f"at 0: {max_L.evaluate(Fraction(0))}"

    # On (0, +inf): max(7/10, 3/10) = 7/10
    assert max_L.right_limit(Fraction(0)) == Fraction(7, 10), \
        f"right_limit at 0: {max_L.right_limit(Fraction(0))}"

    # Two-bp: L3 has bp at 1
    L3 = PiecewiseConstantLambda(
        [Fraction(1)], [Fraction(9, 10)],
        [Fraction(1, 10), Fraction(9, 10)],
        Fraction(1, 10), Fraction(9, 10),
    )
    max2 = pointwise_max([L1, L3])
    # At bp=0: max(L1(0)=7/10, L3(0)=1/10) = 7/10
    assert max2.evaluate(Fraction(0)) == Fraction(7, 10)
    # At bp=1: max(L1(1)=7/10, L3(1)=9/10) = 9/10
    assert max2.evaluate(Fraction(1)) == Fraction(9, 10)
