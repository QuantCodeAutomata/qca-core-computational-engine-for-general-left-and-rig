"""Bounded-variation (BV) mixture representation of Lambda functions.

For a right-lower-semicontinuous function Lambda of bounded variation, there
exists a mixture representation allowing Lambda-quantiles to be expressed as
quantiles of a mixture CDF.

Theory:
  For BV Lambda, Jordan decomposition gives: Lambda = a + G^+ - G^-
  where G^+ and G^- are non-decreasing (the positive/negative variation parts).
  A special mixture representation theorem states:
    Q^-_Lambda(F) = Q^-_{Lambda_inc}( lam*F + (1-lam)*G )
  where Lambda_inc, lam, G arise from the decomposition.
"""

import math
from fractions import Fraction
from typing import Dict, List, Optional, Tuple, Union

from .lambda_function import LambdaFunction, PiecewiseConstantLambda, ConstantLambda
from .cdf import CDF, DiscreteCDF, MixtureCDF
from .quantiles import compute_left_quantile, compute_right_quantile

Number = Union[Fraction, float, int]


# ---------------------------------------------------------------------------
# Jordan decomposition
# ---------------------------------------------------------------------------

def jordan_decomposition(
    Lambda: LambdaFunction,
) -> Tuple[Fraction, "PiecewiseConstantLambda", "PiecewiseConstantLambda"]:
    """Jordan decomposition of a BV right-lsc Lambda function.

    Decomposes Lambda into:
      Lambda(x) = a + G^+(x) - G^-(x)
    where a = Lambda(-inf) (left extension), G^+ and G^- are non-decreasing,
    right-continuous functions starting at 0.

    For a piecewise-constant Lambda, the positive and negative variations are
    accumulated by sweeping through the breakpoints.

    Parameters
    ----------
    Lambda : LambdaFunction

    Returns
    -------
    (a, G_plus, G_minus)
      a       : Fraction, the additive constant (left extension of Lambda)
      G_plus  : PiecewiseConstantLambda representing the positive variation process
      G_minus : PiecewiseConstantLambda representing the negative variation process
    """
    bps = Lambda.breakpoints()
    a = Fraction(Lambda.left_extension())

    if not bps:
        # Constant Lambda: G^+ = G^- = 0
        zero = PiecewiseConstantLambda([], [], [Fraction(0)], Fraction(0), Fraction(0))
        return a, zero, zero

    # Compute positive and negative jumps at each event
    # Events: left side of each bp, at each bp, right side of each bp
    events: List[Tuple[Fraction, Fraction, Fraction, Fraction]] = []
    # (bp, left_limit, at_val, right_limit)
    for bp in bps:
        left_val = Lambda.left_limit(bp)
        at_val = Lambda.evaluate(bp)
        right_val = Lambda.right_limit(bp)
        events.append((Fraction(bp), Fraction(left_val), Fraction(at_val), Fraction(right_val)))

    # Accumulate G^+ and G^- breakpoint and interval values
    # G^+(x) = total positive variation of Lambda up to x
    # G^-(x) = total negative variation of Lambda up to x
    ZERO = Fraction(0)

    gp_iv = [ZERO]   # interval values for G^+: len = len(bps)+1
    gm_iv = [ZERO]   # interval values for G^-
    gp_bv = []        # breakpoint values for G^+: len = len(bps)
    gm_bv = []        # breakpoint values for G^-

    cumpos = ZERO
    cumneg = ZERO

    prev_val = a  # value of Lambda just before first breakpoint

    for bp, left_val, at_val, right_val in events:
        # Jump: left interval -> breakpoint
        delta1 = at_val - prev_val
        if delta1 > 0:
            cumpos += delta1
        else:
            cumneg += (-delta1)

        gp_bv.append(cumpos)
        gm_bv.append(cumneg)

        # Jump: breakpoint -> right interval
        delta2 = right_val - at_val
        if delta2 > 0:
            cumpos += delta2
        else:
            cumneg += (-delta2)

        gp_iv.append(cumpos)
        gm_iv.append(cumneg)

        prev_val = right_val

    G_plus = PiecewiseConstantLambda(bps, gp_bv, gp_iv, gp_iv[0], gp_iv[-1])
    G_minus = PiecewiseConstantLambda(bps, gm_bv, gm_iv, gm_iv[0], gm_iv[-1])
    return a, G_plus, G_minus


# ---------------------------------------------------------------------------
# BV representation
# ---------------------------------------------------------------------------

def compute_bv_representation(Lambda: LambdaFunction) -> Dict:
    """Compute the BV mixture representation of Lambda.

    For a BV function with Jordan decomposition Lambda = a + G^+ - G^-, this
    computes the parameters of the mixture representation:

      Q^-_Lambda(F) = Q^-_{Lambda_inc}( lam*F + (1-lam)*G )

    where:
      lam        = total positive variation of Lambda
      G          = normalised CDF built from G^+ (the increasing part)
      Lambda_inc = a constant Lambda equal to Lambda(-inf)
      a          = Lambda(-inf)
      c          = total variation (= lam + negative variation)

    Returns
    -------
    dict with keys: 'a', 'c', 'lam', 'G', 'Lambda_inc', 'G_plus', 'G_minus'
    """
    a, G_plus, G_minus = jordan_decomposition(Lambda)

    # Total positive variation = G^+(+inf)
    bps = Lambda.breakpoints()
    if bps:
        lam = G_plus.right_extension()
        total_neg = G_minus.right_extension()
    else:
        lam = Fraction(0)
        total_neg = Fraction(0)

    c = lam + total_neg  # total variation

    # Build a CDF from G^+: normalise by lam (if lam > 0)
    if lam > 0:
        # G^+(x) / lam gives a non-decreasing function from 0 to 1
        # Represent as a DiscreteCDF using the jumps of G^+
        atoms: List[Fraction] = []
        probs: List[Fraction] = []
        prev_gp = Fraction(0)
        for bp in bps:
            gp_at = G_plus.evaluate(Fraction(bp))
            gp_right = G_plus.right_limit(Fraction(bp))
            # Jump at bp (left-interval to bp)
            jump_to_bp = gp_at - prev_gp
            if jump_to_bp > 0:
                atoms.append(Fraction(bp))
                probs.append(jump_to_bp / lam)
            # Jump from bp to right interval
            jump_right = gp_right - gp_at
            if jump_right > 0:
                atoms.append(Fraction(bp) + Fraction(1, 10**9))  # right of bp
                probs.append(jump_right / lam)
            prev_gp = gp_right

        # Normalise to ensure probabilities sum to 1
        total_prob = sum(probs)
        if total_prob > 0 and total_prob != Fraction(1):
            probs = [p / total_prob for p in probs]

        if atoms:
            G_cdf: CDF = DiscreteCDF(atoms, probs)
        else:
            from .cdf import DiracCDF
            G_cdf = DiracCDF(Fraction(0))
    else:
        from .cdf import DiracCDF
        G_cdf = DiracCDF(Fraction(0))
        lam = Fraction(0)

    Lambda_inc = ConstantLambda(a)

    return {
        "a": a,
        "c": c,
        "lam": lam,
        "G": G_cdf,
        "Lambda_inc": Lambda_inc,
        "G_plus": G_plus,
        "G_minus": G_minus,
    }


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------

def verify_mixture_identity(
    Lambda: LambdaFunction, F: CDF, decomp: Optional[Dict] = None
) -> bool:
    """Verify: Q^-_Lambda(F) == Q^-_{Lambda_inc}(lam*F + (1-lam)*G).

    Parameters
    ----------
    Lambda : LambdaFunction
    F : CDF
    decomp : dict, optional
        Pre-computed BV representation from compute_bv_representation.
        Computed fresh if not provided.

    Returns
    -------
    bool
    """
    if decomp is None:
        decomp = compute_bv_representation(Lambda)

    lam = decomp["lam"]
    G = decomp["G"]
    Lambda_inc = decomp["Lambda_inc"]

    lhs = compute_left_quantile(F, Lambda)

    # Build mixture CDF lam*F + (1-lam)*G
    H = MixtureCDF(F, G, lam)
    rhs = compute_left_quantile(H, Lambda_inc)

    if math.isinf(lhs) and math.isinf(rhs):
        return (lhs > 0) == (rhs > 0)
    if math.isinf(lhs) or math.isinf(rhs):
        return False
    return Fraction(lhs) == Fraction(rhs)


# ---------------------------------------------------------------------------
# Decreasing Lambda parameters
# ---------------------------------------------------------------------------

def decreasing_lambda_params(Lambda: LambdaFunction) -> Dict:
    """Compute the representation parameters for a monotone decreasing Lambda.

    For a non-increasing Lambda from alpha = Lambda(-inf) to 0 = Lambda(+inf),
    the key parameters are:
      alpha : Lambda(-inf)    (the initial value)
      lam   : total variation = alpha - Lambda(+inf) = alpha
      G     : CDF whose quantile is related to Lambda's level sets

    Returns
    -------
    dict with keys: 'alpha', 'lam', 'tv', 'N0', 'G'
    """
    from .properties import compute_N0, total_variation

    alpha = Fraction(Lambda.left_extension())
    lam_val = alpha  # for a decreasing function from alpha to 0
    tv = total_variation(Lambda)
    N0 = compute_N0(Lambda)

    # Build a CDF G whose survival function mirrors Lambda
    bps = Lambda.breakpoints()
    atoms: List[Fraction] = []
    probs: List[Fraction] = []

    if bps and alpha > 0:
        prev_val = alpha
        for bp in bps:
            at_val = Lambda.evaluate(Fraction(bp))
            right_val = Lambda.right_limit(Fraction(bp))
            # Negative jump (decrease) at bp contributes mass
            drop = prev_val - at_val
            if drop > 0:
                atoms.append(Fraction(bp))
                probs.append(drop / alpha)
            drop2 = at_val - right_val
            if drop2 > 0:
                atoms.append(Fraction(bp) + Fraction(1, 10**9))
                probs.append(drop2 / alpha)
            prev_val = right_val

        total_p = sum(probs) if probs else Fraction(0)
        remaining = Fraction(1) - total_p
        if remaining > 0 and not math.isinf(N0):
            atoms.append(Fraction(N0))
            probs.append(remaining)

        if atoms:
            # Re-normalise
            total_p = sum(probs)
            if total_p != Fraction(1) and total_p > 0:
                probs = [p / total_p for p in probs]
            G_cdf: CDF = DiscreteCDF(atoms, probs)
        else:
            from .cdf import DiracCDF
            G_cdf = DiracCDF(Fraction(0))
    else:
        from .cdf import DiracCDF
        G_cdf = DiracCDF(Fraction(0))

    return {
        "alpha": alpha,
        "lam": lam_val,
        "tv": tv,
        "N0": N0,
        "G": G_cdf,
    }
