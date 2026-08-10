"""Tests for Lambda identifiability and reconstruction from Bernoulli quantiles."""

import math
import sys
import os
from fractions import Fraction

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.lambda_function import ConstantLambda, PiecewiseConstantLambda
from src.cdf import DiracCDF, ShiftedBernoulliCDF
from src.quantiles import compute_left_quantile, compute_right_quantile
from src.properties import compute_N0


# ---------------------------------------------------------------------------
# Helpers matching exp_3 functions
# ---------------------------------------------------------------------------

def _quantile_on_bernoulli(Lambda, x, p, side="left"):
    """Return Q^-_Lambda(B_{x,p}) (side='left') or Q^+_Lambda(B_{x,p}) (side='right')."""
    B = ShiftedBernoulliCDF(Fraction(x), Fraction(p))
    if side == "left":
        return compute_left_quantile(B, Lambda)
    return compute_right_quantile(B, Lambda)


def _reconstruct_left(Lambda, x, p_grid):
    """inf{1-p: Q^-_Lambda(B_{x,p}) = x}."""
    min_val = Fraction(1)
    for p in p_grid:
        q = _quantile_on_bernoulli(Lambda, x, p, "left")
        if not math.isinf(q) and Fraction(q) == Fraction(x):
            one_minus_p = Fraction(1) - Fraction(p)
            if one_minus_p < min_val:
                min_val = one_minus_p
    return min_val


def _reconstruct_right(Lambda, x, p_grid):
    """inf{1-p: Q^+_Lambda(B_{x,p}) = x}."""
    min_val = Fraction(1)
    for p in p_grid:
        q = _quantile_on_bernoulli(Lambda, x, p, "right")
        if not math.isinf(q) and Fraction(q) == Fraction(x):
            one_minus_p = Fraction(1) - Fraction(p)
            if one_minus_p < min_val:
                min_val = one_minus_p
    return min_val


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_shifted_bernoulli_evaluate():
    """B_{x,p}(t) = 0 for t<x, (1-p) for x<=t<x+1, 1 for t>=x+1."""
    x0, p = Fraction(2), Fraction(1, 3)
    B = ShiftedBernoulliCDF(x0, p)

    # t < x: 0
    assert B.evaluate(Fraction(1)) == Fraction(0)
    assert B.evaluate(Fraction(0)) == Fraction(0)

    # x <= t < x+1: 1-p = 2/3
    assert B.evaluate(Fraction(2)) == Fraction(2, 3)
    assert B.evaluate(Fraction(5, 2)) == Fraction(2, 3)

    # t >= x+1: 1
    assert B.evaluate(Fraction(3)) == Fraction(1)
    assert B.evaluate(Fraction(4)) == Fraction(1)

    # Left limits
    assert B.left_limit(Fraction(2)) == Fraction(0)   # P(X < 2) = 0
    assert B.left_limit(Fraction(3)) == Fraction(2, 3)  # P(X < 3) = 2/3

    # Check with p=0 -> B_{x,0} = DiracCDF(x)
    B0 = ShiftedBernoulliCDF(Fraction(0), Fraction(0))
    assert B0.evaluate(Fraction(-1)) == Fraction(0)
    assert B0.evaluate(Fraction(0)) == Fraction(1)   # 1-0 = 1
    assert B0.evaluate(Fraction(1)) == Fraction(1)   # 1


def test_N0_bernoulli_identity():
    """Verify Lemma 3.2: Q^-(B_{x,0}) = x for x < N0, != x for x > N0."""
    # Lambda with N0 = 0: 1/2 on (-inf,0), 0 at [0,+inf)
    lam_n0_zero = PiecewiseConstantLambda(
        [Fraction(0)], [Fraction(0)],
        [Fraction(1, 2), Fraction(0)],
        Fraction(1, 2), Fraction(0),
    )
    N0_direct = compute_N0(lam_n0_zero)
    assert N0_direct == Fraction(0)

    # For x < N0=0: Q^-(B_{x,0}) = x (Lambda(x) = 1/2 > 0, so crossing is at x)
    for x in [Fraction(-3), Fraction(-2), Fraction(-1), Fraction(-1, 2)]:
        q = _quantile_on_bernoulli(lam_n0_zero, x, Fraction(0), "left")
        assert not math.isinf(q), f"Q^- should be finite at x={x}"
        assert Fraction(q) == x, f"Q^-(B_{{{x},0}}) = {q}, expected {x} < N0={N0_direct}"

    # For x > N0=0: Q^-(B_{x,0}) should differ from x
    # Lambda(x) = 0 for x > 0, so Q^- <= 0 < x
    for x in [Fraction(1), Fraction(2), Fraction(1, 2)]:
        q = _quantile_on_bernoulli(lam_n0_zero, x, Fraction(0), "left")
        # Q^- can't equal x since Lambda = 0 makes the condition hold at 0 < x
        assert math.isinf(q) or Fraction(q) != x, (
            f"Q^-(B_{{{x},0}}) = {q} should differ from x={x} > N0=0"
        )

    # Lambda that never hits 0: N0 = +inf; Q^-(B_{x,0}) = x for ALL integers x
    lam_no_n0 = PiecewiseConstantLambda(
        [Fraction(0)], [Fraction(7, 10)],
        [Fraction(3, 10), Fraction(7, 10)],
        Fraction(3, 10), Fraction(7, 10),
    )
    N0_inf = compute_N0(lam_no_n0)
    assert math.isinf(N0_inf) and N0_inf > 0

    for x in [Fraction(k) for k in range(-3, 4)]:
        q = _quantile_on_bernoulli(lam_no_n0, x, Fraction(0), "left")
        assert not math.isinf(q), f"Q^- should be finite at x={x}"
        assert Fraction(q) == x, f"Expected Q^-(B_{{{x},0}}) = {x}, got {q}"


def test_lambda_reconstruction_left():
    """Reconstructed Lambda matches original at breakpoints via left quantile."""
    # Decreasing Lambda: 9/10 on (-inf,0), 7/10 at 0, 7/10 on (0,1), 4/10 at 1, etc.
    lam = PiecewiseConstantLambda(
        [Fraction(0), Fraction(1)],
        [Fraction(7, 10), Fraction(4, 10)],
        [Fraction(9, 10), Fraction(7, 10), Fraction(4, 10)],
        Fraction(9, 10), Fraction(4, 10),
    )
    p_grid = [Fraction(k, 20) for k in range(0, 21)]

    # Reconstruct at breakpoints and check
    for x in [Fraction(0), Fraction(1)]:
        true_val = lam.evaluate(x)
        recon_val = _reconstruct_left(lam, x, p_grid)
        assert Fraction(true_val) == recon_val, (
            f"Reconstruction mismatch at x={x}: Lambda({x})={true_val}, recon={recon_val}"
        )


def test_lambda_reconstruction_right():
    """Right reconstruction gives an upper bound approximating Lambda(x).

    The right quantile reconstruction inf{1-p: Q^+(B_{x,p})=x} equals Lambda(x)
    in the continuous limit but is bounded from above on finite grids.
    We verify: true_val <= recon_val (upper bound property).
    """
    lam = PiecewiseConstantLambda(
        [Fraction(0), Fraction(1)],
        [Fraction(7, 10), Fraction(4, 10)],
        [Fraction(9, 10), Fraction(7, 10), Fraction(4, 10)],
        Fraction(9, 10), Fraction(4, 10),
    )
    # Use a very fine grid to get a close approximation
    p_grid = [Fraction(k, 100) for k in range(0, 101)]

    for x in [Fraction(0), Fraction(1)]:
        true_val = Fraction(lam.evaluate(x))
        recon_val = _reconstruct_right(lam, x, p_grid)
        # The reconstruction approximates from above: recon_val >= true_val
        assert recon_val >= true_val, (
            f"Right recon should be upper bound: recon={recon_val} < Lambda({x})={true_val}"
        )
        # And the approximation is within 1 grid step = 1/100
        assert recon_val - true_val <= Fraction(1, 100), (
            f"Right recon error too large: {recon_val} - {true_val} = {recon_val - true_val}"
        )


def test_example_3_4_lambda_half():
    """Q^-_{Lambda_{1/2}}(G) == 0."""
    # G = B_{0, 1/2}: G(0) = 1/2, G(1) = 1
    G = ShiftedBernoulliCDF(Fraction(0), Fraction(1, 2))

    # Lambda_{1/2}: 1 for x<0, 1/2 at x=0, 9/10 for x in (0,1] and beyond
    lam_half = PiecewiseConstantLambda(
        breakpoints=[Fraction(0), Fraction(1)],
        bp_values=[Fraction(1, 2), Fraction(9, 10)],
        interval_values=[Fraction(1), Fraction(9, 10), Fraction(9, 10)],
        left_ext=Fraction(1),
        right_ext=Fraction(9, 10),
    )

    qm = compute_left_quantile(G, lam_half)
    assert not math.isinf(qm), "Q^- should be finite"
    assert Fraction(qm) == Fraction(0), f"Expected Q^- = 0, got {qm}"


def test_example_3_4_lambda_epsilon():
    """Q^-_{Lambda_epsilon}(G) == 1 for epsilon > 1/2."""
    G = ShiftedBernoulliCDF(Fraction(0), Fraction(1, 2))

    def make_lambda_epsilon(eps):
        return PiecewiseConstantLambda(
            breakpoints=[Fraction(0), Fraction(1)],
            bp_values=[Fraction(eps), Fraction(9, 10)],
            interval_values=[Fraction(1), Fraction(9, 10), Fraction(9, 10)],
            left_ext=Fraction(1),
            right_ext=Fraction(9, 10),
        )

    # epsilon = 3/5 > 1/2: G(0) = 1/2 < 3/5 = Lambda(0); condition holds at 1
    for eps in [Fraction(3, 5), Fraction(7, 10), Fraction(4, 5)]:
        lam = make_lambda_epsilon(eps)
        qm = compute_left_quantile(G, lam)
        assert not math.isinf(qm), f"Q^- should be finite for eps={eps}"
        assert Fraction(qm) == Fraction(1), (
            f"Expected Q^- = 1 for eps={eps}, got {qm}"
        )


def test_reconstruction_error_zero():
    """Under standard conditions, reconstruction error is zero at key breakpoints."""
    # Use a decreasing Lambda where reconstruction should be exact
    lam_dec = PiecewiseConstantLambda(
        [Fraction(0), Fraction(1), Fraction(2)],
        [Fraction(3, 4), Fraction(1, 2), Fraction(0)],
        [Fraction(1), Fraction(3, 4), Fraction(1, 2), Fraction(0)],
        Fraction(1), Fraction(0),
    )
    p_grid = [Fraction(k, 20) for k in range(0, 21)]

    # Test reconstruction at breakpoints x=0 and x=1
    for x in [Fraction(0), Fraction(1)]:
        true_val = lam_dec.evaluate(x)
        recon_val = _reconstruct_left(lam_dec, x, p_grid)
        error = abs(Fraction(true_val) - recon_val)
        assert error == Fraction(0), (
            f"Reconstruction error = {error} at x={x}: true={true_val}, recon={recon_val}"
        )
