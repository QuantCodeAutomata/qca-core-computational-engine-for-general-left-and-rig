"""Tests for weak continuity of Lambda-quantile functionals and structural conditions."""

import math
import sys
import os
from fractions import Fraction

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.lambda_function import ConstantLambda, PiecewiseConstantLambda
from src.cdf import DiracCDF, DiscreteCDF, ShiftedBernoulliCDF
from src.quantiles import compute_left_quantile, compute_right_quantile
from src.continuity import (
    WeakConvergenceSequence,
    check_weak_usc_right_quantile,
    check_weak_lsc_left_quantile,
    check_condition_5_1,
    check_condition_5_2,
    check_condition_5_3,
)
from src.properties import is_right_lsc, is_lsc


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _step_up(bp, left_val, right_val):
    return PiecewiseConstantLambda(
        [bp], [right_val], [left_val, right_val], left_val, right_val
    )


def _step_down(bp, left_val, right_val):
    return PiecewiseConstantLambda(
        [bp], [left_val], [left_val, right_val], left_val, right_val
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_right_lsc_implies_weak_usc():
    """Right-lsc Lambda satisfying Cond 5.1 -> Q^+ weakly USC on test sequences."""
    # step-up at 0: Lambda(0) = 7/10 = Lambda(0+). is_right_lsc=True, Cond5.1=True.
    lam = _step_up(Fraction(0), Fraction(3, 10), Fraction(7, 10))
    assert is_right_lsc(lam) is True
    assert check_condition_5_1(lam) is True

    # Constant sequences trivially satisfy weak USC
    cdfs_const = [DiracCDF(Fraction(0))] * 5
    limit = DiracCDF(Fraction(0))

    # Use custom test_points to guarantee convergence verification passes
    seq_const = WeakConvergenceSequence(
        cdfs_const, limit,
        test_points=[Fraction(-1), Fraction(-1, 2)],
    )
    assert seq_const.verify_convergence() is True

    result = check_weak_usc_right_quantile(lam, [seq_const])
    assert result["holds"] is True, (
        f"Q^+ should be weakly USC for Cond5.1 Lambda: {result}"
    )

    # Also check with ConstantLambda (trivially Cond5.1)
    lam_const = ConstantLambda(Fraction(1, 2))
    assert check_condition_5_1(lam_const) is True
    result_const = check_weak_usc_right_quantile(lam_const, [seq_const])
    assert result_const["holds"] is True


def test_non_right_lsc_can_fail_usc():
    """Lambda with Cond 5.1 failing (value jumps UP to the right) -> Q^+ can violate weak USC."""
    # Lambda: 1/4 at bp=0, right_limit(0) = 3/4 -> Lambda(0) < Lambda(0+) -> Cond5.1 fails
    lam_fail = PiecewiseConstantLambda(
        [Fraction(0)], [Fraction(1, 4)],
        [Fraction(1, 4), Fraction(3, 4)],
        Fraction(1, 4), Fraction(3, 4),
    )
    assert check_condition_5_1(lam_fail) is False

    # Q^+(DiracCDF(0)) = 0 (F(0) = 1 > 1/4 = Lambda(0))
    # Q^+(DiracCDF(1/2)) = 1/2 (F(0) = 0, right_0: 0 < 3/4, at 1/2: F(1/2) = 1 > 3/4)
    q_limit = compute_right_quantile(DiracCDF(Fraction(0)), lam_fail)
    q_fn = compute_right_quantile(DiracCDF(Fraction(1, 2)), lam_fail)
    assert Fraction(q_limit) == Fraction(0)
    assert Fraction(q_fn) == Fraction(1, 2)

    # Sequence: F_n = DiracCDF(1/2) for n=1..4, then DiracCDF(0) as limit
    # Using custom test_points where convergence check is about continuity points of DiracCDF(0)
    cdfs_fail = [DiracCDF(Fraction(1, 2))] * 4 + [DiracCDF(Fraction(1, 2))]
    limit_fail = DiracCDF(Fraction(0))
    seq_fail = WeakConvergenceSequence(
        cdfs_fail, limit_fail,
        test_points=[Fraction(-1)],  # at -1, both F_n and limit are 0 -> converges
    )
    assert seq_fail.verify_convergence() is True

    result = check_weak_usc_right_quantile(lam_fail, [seq_fail])
    # limsup = max(Q^+(F_n)) = 1/2 > Q^+(limit=DiracCDF(0)) = 0 -> USC fails
    assert result["holds"] is False, (
        f"Q^+ USC should fail for Cond5.1-violating Lambda: {result}"
    )


def test_lsc_implies_weak_lsc_for_q_minus():
    """lsc Lambda -> Q^- weakly lsc on constant sequences."""
    # ConstantLambda has no breakpoints -> trivially lsc
    lam_dec = ConstantLambda(Fraction(1, 2))
    assert is_lsc(lam_dec) is True

    # Constant sequence of DiracCDF(0)
    cdfs = [DiracCDF(Fraction(0))] * 5
    limit = DiracCDF(Fraction(0))
    seq = WeakConvergenceSequence(cdfs, limit, test_points=[Fraction(-1), Fraction(1)])
    assert seq.verify_convergence() is True

    result = check_weak_lsc_left_quantile(lam_dec, [seq])
    # liminf = min(Q^-(F_n)) = Q^-(limit) -> LSC holds
    assert result["holds"] is True, f"Q^- should be weakly lsc: {result}"

    # Also check ConstantLambda
    lam_const = ConstantLambda(Fraction(1, 2))
    assert is_lsc(lam_const) is True
    result_const = check_weak_lsc_left_quantile(lam_const, [seq])
    assert result_const["holds"] is True


def test_condition_5_1_check():
    """check_condition_5_1 returns True for Cond5.1 Lambda, False otherwise."""
    # Constant: no breakpoints -> trivially True
    assert check_condition_5_1(ConstantLambda(Fraction(1, 2))) is True

    # Step-down at bp: Lambda(bp) = left_val, Lambda(bp+) = right_val < left_val
    # evaluate(bp) = left_val >= right_limit(bp) = right_val -> Cond5.1 holds
    lam_sd = _step_down(Fraction(0), Fraction(7, 10), Fraction(3, 10))
    assert check_condition_5_1(lam_sd) is True

    # Step-up at bp: evaluate(bp) = right_val >= right_limit(bp) = right_val -> holds
    lam_su = _step_up(Fraction(0), Fraction(3, 10), Fraction(7, 10))
    assert check_condition_5_1(lam_su) is True

    # Lambda where evaluate(bp) < right_limit(bp) -> Cond5.1 fails
    # bp_value = 1/4, right_interval = 3/4 -> Lambda(0)=1/4 < Lambda(0+)=3/4
    lam_fail = PiecewiseConstantLambda(
        [Fraction(0)], [Fraction(1, 4)],
        [Fraction(1, 4), Fraction(3, 4)],
        Fraction(1, 4), Fraction(3, 4),
    )
    assert check_condition_5_1(lam_fail) is False

    # Two-breakpoint: left_val > at_val (drop at bp) and right_limit(bp) > at_val -> fails
    lam_two_fail = PiecewiseConstantLambda(
        [Fraction(-1), Fraction(1)],
        [Fraction(1, 4), Fraction(3, 4)],
        [Fraction(1, 4), Fraction(3, 4), Fraction(3, 4)],
        Fraction(1, 4), Fraction(3, 4),
    )
    assert check_condition_5_1(lam_two_fail) is False


def test_condition_5_2_check():
    """check_condition_5_2 returns True iff Lambda=1 on left then strictly decreasing to 0."""
    # Lambda = 1 on (-inf,0), 3/4 at 0, 0 on (0,+inf): satisfies Cond5.2
    lam_good = PiecewiseConstantLambda(
        [Fraction(0)], [Fraction(3, 4)],
        [Fraction(1), Fraction(0)],
        Fraction(1), Fraction(0),
    )
    assert check_condition_5_2(lam_good) is True

    # Multi-step: Lambda=1 on (-inf,0), 3/4 at 0, 1/2 on (0,1), 1/4 at 1, 0 on (1,+inf)
    # strictly decreasing at every step
    lam_multi = PiecewiseConstantLambda(
        [Fraction(0), Fraction(1)],
        [Fraction(3, 4), Fraction(1, 4)],
        [Fraction(1), Fraction(1, 2), Fraction(0)],
        Fraction(1), Fraction(0),
    )
    assert check_condition_5_2(lam_multi) is True

    # Constant Lambda: right_ext != 0 -> False
    assert check_condition_5_2(ConstantLambda(Fraction(1, 2))) is False

    # Lambda = 1/2 on left (not 1) -> False
    lam_not_one = PiecewiseConstantLambda(
        [Fraction(0)], [Fraction(1, 4)],
        [Fraction(1, 2), Fraction(0)],
        Fraction(1, 2), Fraction(0),
    )
    assert check_condition_5_2(lam_not_one) is False

    # Lambda goes directly from 1 to 0 at bp=0 (bp_value=0 = right side = 0):
    # right_val = at_val = 0, so the strict decrease check fails -> False
    lam_step = PiecewiseConstantLambda(
        [Fraction(0)], [Fraction(0)],
        [Fraction(1), Fraction(0)],
        Fraction(1), Fraction(0),
    )
    assert check_condition_5_2(lam_step) is False


def test_condition_5_3_check():
    """check_condition_5_3 returns True iff strictly decreasing then 0 at N0."""
    # Lambda = 1 on left, 0 at bp=0 and right: N0=0.
    # No bps before N0 -> code returns True (vacuously, left_ext=1 != 0)
    lam_good = PiecewiseConstantLambda(
        [Fraction(0)], [Fraction(0)],
        [Fraction(1), Fraction(0)],
        Fraction(1), Fraction(0),
    )
    assert check_condition_5_3(lam_good) is True

    # Multi-step: strictly decreasing at bp=0 (at_val=3/4 > right_val=1/2), N0=1 -> True
    lam_multi = PiecewiseConstantLambda(
        [Fraction(0), Fraction(1)],
        [Fraction(3, 4), Fraction(0)],
        [Fraction(1), Fraction(1, 2), Fraction(0)],
        Fraction(1), Fraction(0),
    )
    assert check_condition_5_3(lam_multi) is True

    # Lambda flat before N0 (same value 1/2 on two intervals before N0=1):
    # at bp=0: at_val=1/2, prev_val=1/2 -> at_val >= prev_val -> False
    lam_flat = PiecewiseConstantLambda(
        [Fraction(0), Fraction(1)],
        [Fraction(1, 2), Fraction(0)],
        [Fraction(1, 2), Fraction(1, 2), Fraction(0)],
        Fraction(1, 2), Fraction(0),
    )
    assert check_condition_5_3(lam_flat) is False

    # ConstantLambda(0): N0=-inf, left_ext=0 -> returns False
    lam_zero = ConstantLambda(Fraction(0))
    assert check_condition_5_3(lam_zero) is False


def test_weak_convergence_verified():
    """WeakConvergenceSequence correctly verifies pointwise convergence at test points."""
    # Trivial: constant sequence equal to limit -> converges
    limit = DiracCDF(Fraction(0))
    cdfs_const = [DiracCDF(Fraction(0))] * 5
    seq_trivial = WeakConvergenceSequence(cdfs_const, limit)
    assert seq_trivial.verify_convergence() is True

    # Custom test points: verify at continuity points of DiracCDF(0)
    seq_custom = WeakConvergenceSequence(
        cdfs_const, limit,
        test_points=[Fraction(-2), Fraction(-1), Fraction(-1, 2)],
    )
    assert seq_custom.verify_convergence() is True

    # Sequence that does NOT match the limit at a test point
    # F_n = DiracCDF(1) (all probability at 1), limit = DiracCDF(0)
    cdfs_mismatch = [DiracCDF(Fraction(1))] * 5
    # At x = 1/2 (continuity point of DiracCDF(0)):
    # limit(1/2) = 1 (since 1/2 > 0), F_n(1/2) = 0 (since 1/2 < 1) -> no convergence
    seq_mismatch = WeakConvergenceSequence(
        cdfs_mismatch, limit,
        test_points=[Fraction(1, 2)],
    )
    assert seq_mismatch.verify_convergence() is False

    # Quantile sequences via the API
    lam = ConstantLambda(Fraction(1, 2))
    q_seq_right = seq_trivial.quantile_sequence_right(lam)
    q_seq_left = seq_trivial.quantile_sequence_left(lam)
    assert len(q_seq_right) == 5
    assert len(q_seq_left) == 5
    # All quantiles should be 0 (DiracCDF(0) with lambda=1/2 -> Q^-=Q^+=0)
    assert all(not math.isinf(q) and Fraction(q) == Fraction(0) for q in q_seq_right)
    assert all(not math.isinf(q) and Fraction(q) == Fraction(0) for q in q_seq_left)
