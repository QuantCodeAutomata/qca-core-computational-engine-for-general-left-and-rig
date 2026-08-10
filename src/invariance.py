"""Ordinal covariance and invariance for Lambda-quantile functionals.

A risk functional rho is ordinally covariant with respect to a class of
transformations G if rho(F_g) = g(rho(F)) for all g in G, where F_g is the
pushforward distribution under g.

This module provides:
  - Transformation base class and concrete subclasses
  - Lambda invariance checks
  - Ordinal covariance verification
  - BV-measure support and preservation checks
"""

import math
from fractions import Fraction
from typing import Dict, List, Optional, Union

from .lambda_function import LambdaFunction, PiecewiseConstantLambda
from .cdf import CDF
from .quantiles import compute_left_quantile, compute_right_quantile

Number = Union[Fraction, float, int]


# ---------------------------------------------------------------------------
# Transformation classes
# ---------------------------------------------------------------------------

class Transformation:
    """Abstract base class for strictly monotone real-line transformations."""

    def apply(self, x: Number) -> Number:
        """Apply the transformation: return g(x)."""
        raise NotImplementedError

    def apply_inv(self, x: Number) -> Number:
        """Apply the inverse transformation: return g^{-1}(x)."""
        raise NotImplementedError

    def is_strictly_increasing(self) -> bool:
        """Return True if the transformation is strictly increasing."""
        raise NotImplementedError

    def pushforward(self, F: CDF) -> "PushforwardCDF":
        """Return the pushforward CDF F_g(x) = F(g^{-1}(x))."""
        return PushforwardCDF(F, self)


class PushforwardCDF(CDF):
    """CDF of the pushforward measure: F_g(x) = F(g^{-1}(x)) for increasing g.

    Parameters
    ----------
    F : CDF
    g : Transformation (strictly increasing)
    """

    def __init__(self, F: CDF, g: Transformation) -> None:
        self.F = F
        self.g = g

    def evaluate(self, x: Number) -> Number:
        return self.F.evaluate(self.g.apply_inv(x))

    def right_limit(self, x: Number) -> Number:
        return self.F.right_limit(self.g.apply_inv(x))

    def left_limit(self, x: Number) -> Number:
        return self.F.left_limit(self.g.apply_inv(x))

    def breakpoints(self) -> List[Fraction]:
        """Map F's breakpoints through g."""
        return sorted([Fraction(self.g.apply(bp)) for bp in self.F.breakpoints()])

    def validate(self) -> bool:
        return self.F.validate()


class AffineTransform(Transformation):
    """Strictly increasing affine transformation: g(x) = a*x + b, a > 0.

    Parameters
    ----------
    a : Number
        Slope, must be positive (stored as Fraction).
    b : Number
        Intercept (stored as Fraction).
    """

    def __init__(self, a: Number, b: Number) -> None:
        self.a = Fraction(a)
        self.b = Fraction(b)
        if self.a <= 0:
            raise ValueError(f"AffineTransform requires a > 0, got a={a}")

    def apply(self, x: Number) -> Fraction:
        return self.a * Fraction(x) + self.b

    def apply_inv(self, x: Number) -> Fraction:
        return (Fraction(x) - self.b) / self.a

    def is_strictly_increasing(self) -> bool:
        return True

    def __repr__(self) -> str:
        return f"AffineTransform(a={self.a}, b={self.b})"


class IntegerShift(Transformation):
    """Integer translation: g(x) = x + n.

    Parameters
    ----------
    n : int
        Integer shift amount.
    """

    def __init__(self, n: int) -> None:
        self.n = Fraction(n)

    def apply(self, x: Number) -> Fraction:
        return Fraction(x) + self.n

    def apply_inv(self, x: Number) -> Fraction:
        return Fraction(x) - self.n

    def is_strictly_increasing(self) -> bool:
        return True

    def __repr__(self) -> str:
        return f"IntegerShift(n={self.n})"


# ---------------------------------------------------------------------------
# Lambda invariance
# ---------------------------------------------------------------------------

def check_lambda_invariance(g: Transformation, Lambda: LambdaFunction) -> bool:
    """Check Lambda-invariance: Lambda(g(x)) == Lambda(x) for all x.

    For piecewise Lambda functions, checks at all breakpoints and on all
    open intervals (using right-limits).

    Parameters
    ----------
    g : Transformation
    Lambda : LambdaFunction

    Returns
    -------
    bool
    """
    bps = Lambda.breakpoints()
    test_pts = list(bps)

    # Add interval representatives
    if bps:
        test_pts.append(bps[0] - Fraction(1))
        test_pts.append(bps[-1] + Fraction(1))
        for i in range(len(bps) - 1):
            mid = (bps[i] + bps[i + 1]) / 2
            test_pts.append(mid)

    for x in test_pts:
        x = Fraction(x)
        gx = g.apply(x)
        if Lambda.evaluate(gx) != Lambda.evaluate(x):
            return False

    return True


# ---------------------------------------------------------------------------
# Ordinal covariance
# ---------------------------------------------------------------------------

def check_ordinal_covariance(
    g: Transformation,
    rho_functional,
    test_cdfs: List[CDF],
) -> bool:
    """Check ordinal covariance: rho(F_g) = g(rho(F)) for each test CDF.

    rho_functional should be a callable taking a CDF and returning a Number
    (e.g., a lambda wrapping compute_left_quantile with a fixed Lambda).

    Parameters
    ----------
    g : Transformation
    rho_functional : callable(CDF) -> Number
    test_cdfs : list of CDF

    Returns
    -------
    bool
    """
    if not g.is_strictly_increasing():
        return False

    for F in test_cdfs:
        # Pushforward CDF
        F_g = g.pushforward(F)

        lhs = rho_functional(F_g)      # rho(F_g)
        rhs_pre = rho_functional(F)    # rho(F)

        # Apply g to rhs
        if math.isinf(rhs_pre):
            rhs = rhs_pre
        else:
            rhs = g.apply(rhs_pre)

        # Compare
        if math.isinf(lhs) and math.isinf(rhs):
            if (lhs > 0) != (rhs > 0):
                return False
        elif math.isinf(lhs) or math.isinf(rhs):
            return False
        else:
            if Fraction(lhs) != Fraction(rhs):
                return False

    return True


# ---------------------------------------------------------------------------
# Invariance group membership
# ---------------------------------------------------------------------------

def compute_invariance_group_membership(
    g: Transformation, Lambda: LambdaFunction, test_cdfs: List[CDF]
) -> Dict:
    """Determine whether g belongs to the invariance group of the Lambda-quantile.

    The invariance group consists of all strictly increasing g such that:
      (a) Lambda is g-invariant: Lambda(g(x)) = Lambda(x) for all x, AND
      (b) Ordinal covariance holds for Q^-_Lambda.

    Parameters
    ----------
    g : Transformation
    Lambda : LambdaFunction
    test_cdfs : list of CDF

    Returns
    -------
    dict with keys:
      'lambda_invariant': bool
      'ordinally_covariant': bool
      'in_group': bool
    """
    from .quantiles import compute_left_quantile

    lam_inv = check_lambda_invariance(g, Lambda)

    def rho(F: CDF) -> Number:
        return compute_left_quantile(F, Lambda)

    ord_cov = check_ordinal_covariance(g, rho, test_cdfs)

    return {
        "lambda_invariant": lam_inv,
        "ordinally_covariant": ord_cov,
        "in_group": lam_inv and ord_cov,
    }


# ---------------------------------------------------------------------------
# BV measure support
# ---------------------------------------------------------------------------

def compute_bv_measure_support(Lambda: LambdaFunction) -> List[Fraction]:
    """Return breakpoints where the BV-measure mu_Lambda is non-zero.

    The BV measure mu_Lambda is the Lebesgue-Stieltjes measure of Lambda.  For a
    piecewise-constant Lambda it is concentrated on the points where Lambda has
    jumps (non-zero differences between consecutive pieces).

    Returns the list of such breakpoints.
    """
    support = []
    bps = Lambda.breakpoints()

    if not bps:
        return support

    prev_val = Lambda.left_limit(bps[0])

    for bp in bps:
        at_val = Lambda.evaluate(Fraction(bp))
        right_val = Lambda.right_limit(Fraction(bp))

        # Left jump: prev interval -> breakpoint value
        if at_val != prev_val:
            if Fraction(bp) not in support:
                support.append(Fraction(bp))

        # Right jump: breakpoint value -> right interval
        if right_val != at_val:
            if Fraction(bp) not in support:
                support.append(Fraction(bp))

        prev_val = right_val

    return sorted(support)


def check_measure_preservation(g: Transformation, Lambda: LambdaFunction) -> bool:
    """Check measure preservation: mu_Lambda(g^{-1}(A)) = mu_Lambda(A) for all Borel A.

    For BV Lambda with discrete measure supported on {x_1, ..., x_k}, this
    reduces to checking that the multiset of masses is preserved under the
    pushforward, i.e., the mass at each x_i equals the mass at g(x_i).

    Only applicable to piecewise-constant Lambda functions.

    Parameters
    ----------
    g : Transformation
    Lambda : LambdaFunction

    Returns
    -------
    bool
    """
    bps = Lambda.breakpoints()
    if not bps:
        return True

    def mass_at(x: Fraction) -> Fraction:
        """Total mass (absolute jump) of mu_Lambda at x."""
        left_val = Lambda.left_limit(x)
        at_val = Lambda.evaluate(x)
        right_val = Lambda.right_limit(x)
        return abs(at_val - left_val) + abs(right_val - at_val)

    support = compute_bv_measure_support(Lambda)

    for x in support:
        gx = Fraction(g.apply(x))
        if mass_at(x) != mass_at(gx):
            return False

    return True
