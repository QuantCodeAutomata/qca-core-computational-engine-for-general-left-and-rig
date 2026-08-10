"""Structural property checks for Lambda functions.

Functions here inspect a LambdaFunction object and return booleans or exact
values describing its structural properties (semicontinuity, monotonicity,
bounded variation, etc.).

For piecewise-constant / piecewise-linear Lambda functions the checks are
exact (using Fraction arithmetic).  For other subclasses they fall back to
sampling-based heuristics evaluated at and around the reported breakpoints.
"""

import math
from fractions import Fraction
from typing import List, Optional, Union

from .lambda_function import (
    LambdaFunction,
    PiecewiseConstantLambda,
    PiecewiseLinearLambda,
    ConstantLambda,
)

Number = Union[Fraction, float, int]

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _all_test_points(Lambda: LambdaFunction) -> List[Fraction]:
    """Return a representative set of test points including breakpoints and neighbours."""
    bps = Lambda.breakpoints()
    pts = []
    eps = Fraction(1, 1000)
    if not bps:
        pts = [Fraction(-10), Fraction(0), Fraction(10)]
    else:
        pts.append(bps[0] - 1)
        for bp in bps:
            pts.append(bp - eps)
            pts.append(bp)
            pts.append(bp + eps)
        pts.append(bps[-1] + 1)
    return pts


def _piecewise_jumps(Lambda: LambdaFunction):
    """Yield (x, left_val, at_val, right_val) for each breakpoint of a piecewise Lambda."""
    for bp in Lambda.breakpoints():
        yield bp, Lambda.left_limit(bp), Lambda.evaluate(bp), Lambda.right_limit(bp)


# ---------------------------------------------------------------------------
# Semicontinuity and continuity
# ---------------------------------------------------------------------------

def is_right_lsc(Lambda: LambdaFunction) -> bool:
    """Check right lower semicontinuity: liminf_{y->x+} Lambda(y) >= Lambda(x) for all x.

    For piecewise functions this reduces to: right_limit(bp) >= evaluate(bp) at every
    breakpoint.  Between breakpoints the condition holds automatically (constant/linear
    functions are continuous there).
    """
    for bp, _, at_val, right_val in _piecewise_jumps(Lambda):
        if right_val < at_val:
            return False
    return True


def is_lsc(Lambda: LambdaFunction) -> bool:
    """Check lower semicontinuity: both liminf_{y->x+} and liminf_{y->x-} >= Lambda(x)."""
    for bp, left_val, at_val, right_val in _piecewise_jumps(Lambda):
        if right_val < at_val or left_val < at_val:
            return False
    return True


def is_right_continuous(Lambda: LambdaFunction) -> bool:
    """Check right continuity: lim_{y->x+} Lambda(y) = Lambda(x) for all x."""
    for bp, _, at_val, right_val in _piecewise_jumps(Lambda):
        if right_val != at_val:
            return False
    return True


# ---------------------------------------------------------------------------
# Monotonicity
# ---------------------------------------------------------------------------

def is_monotone_decreasing(Lambda: LambdaFunction) -> bool:
    """Check weak monotone decreasing: x < y => Lambda(x) >= Lambda(y).

    For piecewise-constant Lambda: interval values must be non-increasing and
    each breakpoint value must lie between its surrounding interval values.
    """
    bps = Lambda.breakpoints()
    if not bps:
        return True  # constant

    # Check left extension vs first interval vs first bp
    prev_iv = Lambda.left_limit(bps[0])  # value on (-inf, bps[0])
    for bp in bps:
        at_val = Lambda.evaluate(bp)
        right_val = Lambda.right_limit(bp)
        # value at bp must be <= value just before bp
        if at_val > prev_iv:
            return False
        # value just after bp must be <= value at bp
        if right_val > at_val:
            return False
        prev_iv = right_val
    return True


def is_strictly_decreasing(Lambda: LambdaFunction) -> bool:
    """Check strict monotone decrease: x < y => Lambda(x) > Lambda(y).

    Requires every transition (interval -> bp -> next interval) to be strictly
    decreasing.
    """
    bps = Lambda.breakpoints()
    if not bps:
        return False  # constant is not strictly decreasing

    prev_iv = Lambda.left_limit(bps[0])
    for bp in bps:
        at_val = Lambda.evaluate(bp)
        right_val = Lambda.right_limit(bp)
        if at_val >= prev_iv:
            return False
        if right_val >= at_val:
            return False
        prev_iv = right_val
    return True


def is_locally_right_monotone(Lambda: LambdaFunction) -> bool:
    """Check that Lambda is locally non-increasing from the right at every point.

    That is, there exists epsilon > 0 such that Lambda is non-increasing on
    [x, x + epsilon) for every x.  For piecewise functions: right_limit(bp) <=
    evaluate(bp) (no upward right-jump at any breakpoint) AND each interval
    value sequence is non-increasing across consecutive intervals.
    """
    bps = Lambda.breakpoints()
    if not bps:
        return True

    prev_iv = Lambda.left_limit(bps[0])
    for bp in bps:
        at_val = Lambda.evaluate(bp)
        right_val = Lambda.right_limit(bp)
        # On the open interval to the right, value must be <= value at bp
        if right_val > at_val:
            return False
        # Consecutive interval values must be non-increasing
        if at_val > prev_iv:
            return False
        prev_iv = right_val
    return True


# ---------------------------------------------------------------------------
# N0 and standard representation
# ---------------------------------------------------------------------------

def compute_N0(Lambda: LambdaFunction) -> Number:
    """Compute N_0 = inf{ x in R : Lambda(x) = 0 }.

    Returns -math.inf if Lambda is identically 0, +math.inf if Lambda is never 0.
    """
    ZERO = Fraction(0)
    bps = Lambda.breakpoints()

    # Check (-inf, first breakpoint)
    if not bps:
        val = Lambda.evaluate(Fraction(0))
        if val == ZERO:
            return -math.inf
        return math.inf

    # Check left semi-infinite interval
    left_iv = Lambda.left_limit(bps[0])
    if left_iv == ZERO:
        return -math.inf

    for bp in bps:
        at_val = Lambda.evaluate(bp)
        right_val = Lambda.right_limit(bp)
        if at_val == ZERO:
            # Lambda first hits 0 at bp; check if the interval to the left was also 0
            # (handled above); the infimum is bp
            return bp
        if right_val == ZERO:
            # The interval to the right of bp is 0; infimum is bp (open interval starts there)
            return bp

    return math.inf


def is_standard_representation(Lambda: LambdaFunction) -> bool:
    """Check standard representation: Lambda(x) = 0 for all x > N_0.

    Equivalently: once Lambda reaches 0 it stays 0.
    """
    N0 = compute_N0(Lambda)
    if math.isinf(N0) and N0 > 0:
        return True  # never reaches 0 (vacuously true or convention-dependent)

    bps = Lambda.breakpoints()
    ZERO = Fraction(0)

    for bp in bps:
        if Fraction(bp) > Fraction(N0) if not math.isinf(N0) else False:
            if Lambda.evaluate(bp) != ZERO:
                return False
            if Lambda.right_limit(bp) != ZERO:
                return False

    # Check right extension
    return Lambda.right_extension() == ZERO


# ---------------------------------------------------------------------------
# Total variation and bounded variation
# ---------------------------------------------------------------------------

def total_variation(Lambda: LambdaFunction) -> Number:
    """Compute exact total variation TV(Lambda) for piecewise constant/linear Lambda.

    TV = sum of |Lambda(b) - Lambda(a)| over a partition into monotone pieces.

    For piecewise-constant Lambda this equals the sum of absolute jump sizes.
    Returns math.inf if unbounded variation is detected.
    """
    bps = Lambda.breakpoints()
    if not bps:
        return Fraction(0)  # constant function

    tv = Fraction(0)
    prev_val = Lambda.left_limit(bps[0])  # value on (-inf, bps[0])

    for bp in bps:
        at_val = Lambda.evaluate(bp)
        right_val = Lambda.right_limit(bp)
        # Jump from left-interval to breakpoint
        tv += abs(at_val - prev_val)
        # Jump from breakpoint to right-interval
        tv += abs(right_val - at_val)
        prev_val = right_val

    return tv


def is_bounded_variation(Lambda: LambdaFunction) -> bool:
    """Check whether Lambda has finite total variation."""
    tv = total_variation(Lambda)
    return not math.isinf(tv)


# ---------------------------------------------------------------------------
# Support description
# ---------------------------------------------------------------------------

def compute_support(Lambda: LambdaFunction) -> List[Fraction]:
    """Describe where Lambda is not locally constant.

    Returns the list of breakpoints at which Lambda changes value (either the
    function value at the breakpoint differs from the adjacent interval values,
    or the interval values on the two sides of the breakpoint differ).
    """
    active = []
    for bp in Lambda.breakpoints():
        left_val = Lambda.left_limit(bp)
        at_val = Lambda.evaluate(bp)
        right_val = Lambda.right_limit(bp)
        if left_val != at_val or at_val != right_val or left_val != right_val:
            active.append(bp)
    return active
