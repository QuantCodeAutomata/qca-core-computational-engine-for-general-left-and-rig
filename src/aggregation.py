"""Aggregation properties for families of Lambda functions.

Implements exact pointwise min/max/inf over collections of piecewise Lambda
functions, and verifies the aggregation identities for Lambda-quantiles.
"""

import math
from fractions import Fraction
from typing import List, Union

from .lambda_function import LambdaFunction, PiecewiseConstantLambda, ConstantLambda
from .cdf import CDF
from .quantiles import compute_left_quantile, compute_right_quantile

Number = Union[Fraction, float, int]


def _merged_breakpoints(lambdas: List[LambdaFunction]) -> List[Fraction]:
    """Return sorted deduplicated union of all breakpoints from a list of LambdaFunctions."""
    seen = set()
    for lam in lambdas:
        for bp in lam.breakpoints():
            seen.add(Fraction(bp))
    return sorted(seen)


def _build_piecewise_constant(
    merged_bps: List[Fraction],
    bp_vals: List[Fraction],
    iv_vals: List[Fraction],
) -> PiecewiseConstantLambda:
    """Construct a PiecewiseConstantLambda from pre-computed breakpoint and interval values."""
    left_ext = iv_vals[0]
    right_ext = iv_vals[-1]
    return PiecewiseConstantLambda(merged_bps, bp_vals, iv_vals, left_ext, right_ext)


def _interval_value(lam: LambdaFunction, bps: List[Fraction], k: int) -> Fraction:
    """Return the value of lam on the k-th open interval of the merged breakpoint partition.

    k=0 corresponds to (-inf, bps[0]), k=j to (bps[j-1], bps[j]), k=n to (bps[n-1], +inf).
    When bps is empty there is only one interval (all of R) and k must be 0.
    """
    if k == 0:
        if not bps:
            return lam.left_extension()
        return lam.left_limit(bps[0])
    return lam.right_limit(bps[k - 1])


def pointwise_min(lambdas: List[LambdaFunction]) -> PiecewiseConstantLambda:
    """Compute the pointwise minimum of a list of LambdaFunctions.

    The result is represented as a PiecewiseConstantLambda over the merged
    breakpoint grid.  On each open interval the result is the min of all
    component interval values (exact).

    Parameters
    ----------
    lambdas : list of LambdaFunction
        Non-empty list of Lambda functions.

    Returns
    -------
    PiecewiseConstantLambda
    """
    if not lambdas:
        raise ValueError("lambdas must be non-empty")
    if len(lambdas) == 1:
        lam = lambdas[0]
        bps = lam.breakpoints()
        iv_vals = [_interval_value(lam, bps, k) for k in range(len(bps) + 1)] if bps else [lam.left_extension()]
        bp_vals = [lam.evaluate(bp) for bp in bps]
        return PiecewiseConstantLambda(bps, bp_vals, iv_vals, iv_vals[0], iv_vals[-1])

    merged = _merged_breakpoints(lambdas)
    n = len(merged)

    # Interval values (n+1 intervals)
    iv_vals = []
    for k in range(n + 1):
        vals = [_interval_value(lam, merged, k) for lam in lambdas]
        iv_vals.append(min(vals))

    # Breakpoint values
    bp_vals = []
    for bp in merged:
        vals = [lam.evaluate(bp) for lam in lambdas]
        bp_vals.append(min(vals))

    return _build_piecewise_constant(merged, bp_vals, iv_vals)


def pointwise_max(lambdas: List[LambdaFunction]) -> PiecewiseConstantLambda:
    """Compute the pointwise maximum of a list of LambdaFunctions.

    Parameters
    ----------
    lambdas : list of LambdaFunction
        Non-empty list of Lambda functions.

    Returns
    -------
    PiecewiseConstantLambda
    """
    if not lambdas:
        raise ValueError("lambdas must be non-empty")
    if len(lambdas) == 1:
        lam = lambdas[0]
        bps = lam.breakpoints()
        iv_vals = [_interval_value(lam, bps, k) for k in range(len(bps) + 1)] if bps else [lam.left_extension()]
        bp_vals = [lam.evaluate(bp) for bp in bps]
        return PiecewiseConstantLambda(bps, bp_vals, iv_vals, iv_vals[0], iv_vals[-1])

    merged = _merged_breakpoints(lambdas)
    n = len(merged)

    iv_vals = []
    for k in range(n + 1):
        vals = [_interval_value(lam, merged, k) for lam in lambdas]
        iv_vals.append(max(vals))

    bp_vals = []
    for bp in merged:
        vals = [lam.evaluate(bp) for lam in lambdas]
        bp_vals.append(max(vals))

    return _build_piecewise_constant(merged, bp_vals, iv_vals)


def pointwise_inf(lambdas: List[LambdaFunction]) -> PiecewiseConstantLambda:
    """Compute the pointwise infimum over a (possibly infinite) family of LambdaFunctions.

    For a finite list this coincides with pointwise_min.  The function is
    provided for conceptual clarity when lambdas represents a family.

    Parameters
    ----------
    lambdas : list of LambdaFunction

    Returns
    -------
    PiecewiseConstantLambda
    """
    return pointwise_min(lambdas)


def verify_inf_aggregation_right(
    lambdas: List[LambdaFunction], F: CDF
) -> bool:
    """Verify: inf_i Q^+_{Lambda_i}(F) == Q^+_{inf_i Lambda_i}(F).

    Parameters
    ----------
    lambdas : list of LambdaFunction
    F : CDF

    Returns
    -------
    bool
    """
    individual_quantiles = [compute_right_quantile(F, lam) for lam in lambdas]
    inf_individual = min(individual_quantiles) if individual_quantiles else math.inf

    inf_lambda = pointwise_inf(lambdas)
    rhs = compute_right_quantile(F, inf_lambda)

    # Compare with care for infinities
    if math.isinf(inf_individual) and math.isinf(rhs):
        return (inf_individual > 0) == (rhs > 0)
    if math.isinf(inf_individual) or math.isinf(rhs):
        return False
    return Fraction(inf_individual) == Fraction(rhs)


def verify_min_aggregation_left(
    lambdas: List[LambdaFunction], F: CDF
) -> bool:
    """Verify: min_i Q^-_{Lambda_i}(F) == Q^-_{min_i Lambda_i}(F).

    Parameters
    ----------
    lambdas : list of LambdaFunction
    F : CDF

    Returns
    -------
    bool
    """
    individual_quantiles = [compute_left_quantile(F, lam) for lam in lambdas]
    min_individual = min(individual_quantiles) if individual_quantiles else math.inf

    min_lambda = pointwise_min(lambdas)
    rhs = compute_left_quantile(F, min_lambda)

    if math.isinf(min_individual) and math.isinf(rhs):
        return (min_individual > 0) == (rhs > 0)
    if math.isinf(min_individual) or math.isinf(rhs):
        return False
    return Fraction(min_individual) == Fraction(rhs)
