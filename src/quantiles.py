"""Lambda-quantile computation.

Implements exact computation of:
  Q^-_Lambda(F) = inf{ x in R : F(x) >= Lambda(x) }   (left / lower quantile)
  Q^+_Lambda(F) = inf{ x in R : F(x) >  Lambda(x) }   (right / upper quantile)

The algorithm exploits the piecewise structure of F and Lambda by collecting all
breakpoints from both functions, then sweeping left-to-right over the resulting
partition of R.
"""

import math
from fractions import Fraction
from typing import Union

from .cdf import CDF
from .lambda_function import LambdaFunction, ConstantLambda

Number = Union[Fraction, float, int]


def _collect_breakpoints(F: CDF, Lambda: LambdaFunction):
    """Return a sorted, deduplicated list of all breakpoints from F and Lambda."""
    raw = F.breakpoints() + Lambda.breakpoints()
    seen = []
    for bp in raw:
        bp = Fraction(bp)
        if bp not in seen:
            seen.append(bp)
    return sorted(seen)


def compute_left_quantile(F: CDF, Lambda: LambdaFunction) -> Number:
    """Compute Q^-_Lambda(F) = inf{ x in R : F(x) >= Lambda(x) }.

    Algorithm
    ---------
    1. Collect and sort all breakpoints from F and Lambda.
    2. Check the open interval (-inf, t_0): using left-limits at t_0.
    3. For each breakpoint t_i: check F(t_i) >= Lambda(t_i).
    4. For each open interval (t_i, t_{i+1}): check right-limits at t_i.
    5. Check the open interval (t_{last}, +inf): using right-limits at t_{last}.

    Returns
    -------
    Fraction or math.inf / -math.inf
        The exact infimum, which may be -inf (condition holds at -inf) or
        +inf (condition never holds).
    """
    bps = _collect_breakpoints(F, Lambda)

    if not bps:
        # Both F and Lambda are constant everywhere; check once.
        f_val = F.evaluate(Fraction(0))
        l_val = Lambda.evaluate(Fraction(0))
        return -math.inf if f_val >= l_val else math.inf

    t0 = bps[0]

    # --- Check open interval (-inf, t_0) ---
    f_left = F.left_limit(t0)
    l_left = Lambda.left_limit(t0)
    if f_left >= l_left:
        return -math.inf

    # --- Sweep breakpoints and inter-breakpoint intervals ---
    for i, t in enumerate(bps):
        # Check at breakpoint t_i
        if F.evaluate(t) >= Lambda.evaluate(t):
            return t

        # Check open interval (t_i, t_{i+1}) or (t_i, +inf)
        f_right = F.right_limit(t)
        l_right = Lambda.right_limit(t)
        if f_right >= l_right:
            # Condition holds on the entire open interval to the right of t;
            # infimum of that interval is t itself.
            return t

    return math.inf


def compute_right_quantile(F: CDF, Lambda: LambdaFunction) -> Number:
    """Compute Q^+_Lambda(F) = inf{ x in R : F(x) > Lambda(x) }.

    Uses strict inequality '>' in place of '>=' compared to compute_left_quantile.

    Returns
    -------
    Fraction or math.inf / -math.inf
    """
    bps = _collect_breakpoints(F, Lambda)

    if not bps:
        f_val = F.evaluate(Fraction(0))
        l_val = Lambda.evaluate(Fraction(0))
        return -math.inf if f_val > l_val else math.inf

    t0 = bps[0]

    # --- Check open interval (-inf, t_0) ---
    f_left = F.left_limit(t0)
    l_left = Lambda.left_limit(t0)
    if f_left > l_left:
        return -math.inf

    # --- Sweep breakpoints and inter-breakpoint intervals ---
    for i, t in enumerate(bps):
        # Check at breakpoint t_i
        if F.evaluate(t) > Lambda.evaluate(t):
            return t

        # Check open interval (t_i, t_{i+1}) or (t_i, +inf)
        f_right = F.right_limit(t)
        l_right = Lambda.right_limit(t)
        if f_right > l_right:
            return t

    return math.inf


def classical_left_quantile(F: CDF, alpha: Number) -> Number:
    """Classical lower alpha-quantile: Q^-_alpha(F) = inf{ x : F(x) >= alpha }.

    Equivalent to compute_left_quantile(F, ConstantLambda(alpha)).

    Parameters
    ----------
    F : CDF
        The distribution to quantilize.
    alpha : Number
        The probability level in [0, 1].

    Returns
    -------
    Fraction or math.inf / -math.inf
    """
    return compute_left_quantile(F, ConstantLambda(alpha))


def classical_right_quantile(F: CDF, alpha: Number) -> Number:
    """Classical upper alpha-quantile: Q^+_alpha(F) = inf{ x : F(x) > alpha }.

    Equivalent to compute_right_quantile(F, ConstantLambda(alpha)).

    Parameters
    ----------
    F : CDF
        The distribution to quantilize.
    alpha : Number
        The probability level in [0, 1].

    Returns
    -------
    Fraction or math.inf / -math.inf
    """
    return compute_right_quantile(F, ConstantLambda(alpha))
