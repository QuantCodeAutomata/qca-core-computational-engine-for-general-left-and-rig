"""Tests for Convex Level Sets (CxLS) under mixture CDFs."""

import math
import sys
import os
from fractions import Fraction

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.lambda_function import ConstantLambda, PiecewiseConstantLambda
from src.cdf import DiracCDF, DiscreteCDF, ShiftedBernoulliCDF, MixtureCDF
from src.quantiles import compute_left_quantile, compute_right_quantile
from src.properties import is_right_lsc


# ---------------------------------------------------------------------------
# Local helpers (matching exp_6 local functions)
# ---------------------------------------------------------------------------

def _compute_D(Lambda):
    """Return breakpoints x where Lambda.right_limit(x) < Lambda.evaluate(x)."""
    D = []
    for bp in Lambda.breakpoints():
        if Lambda.right_limit(Fraction(bp)) < Lambda.evaluate(Fraction(bp)):
            D.append(Fraction(bp))
    return D


def _check_cxls_left(Lambda, F, G, c, weights=None):
    """Return True iff Q^-(t*F+(1-t)*G) == c for all tested mixing weights."""
    if weights is None:
        weights = [Fraction(1, 3), Fraction(1, 2), Fraction(2, 3)]
    for t in weights:
        H = MixtureCDF(F, G, t)
        q = compute_left_quantile(H, Lambda)
        if math.isinf(q) or Fraction(q) != Fraction(c):
            return False
    return True


def _check_cxls_right(Lambda, F, G, c, weights=None):
    """Return True iff Q^+(t*F+(1-t)*G) == c for all tested mixing weights."""
    if weights is None:
        weights = [Fraction(1, 3), Fraction(1, 2), Fraction(2, 3)]
    for t in weights:
        H = MixtureCDF(F, G, t)
        q = compute_right_quantile(H, Lambda)
        if math.isinf(q) or Fraction(q) != Fraction(c):
            return False
    return True


def _step_up_rc(bp, left_val, right_val):
    """Right-continuous step-up: value at bp = right_val = right interval."""
    return PiecewiseConstantLambda(
        [bp], [right_val], [left_val, right_val], left_val, right_val
    )


def _step_down_rc(bp, left_val, right_val):
    """Right-continuous step-down: value at bp = right_val. D = {} at this bp."""
    return PiecewiseConstantLambda(
        [bp], [right_val], [left_val, right_val], left_val, right_val
    )


def _step_down_lc(bp, left_val, right_val):
    """Left-continuous step-down: value at bp = left_val. D = {bp} at this bp."""
    return PiecewiseConstantLambda(
        [bp], [left_val], [left_val, right_val], left_val, right_val
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_cxls_right_lsc_basic():
    """Right-lsc Lambda satisfying D-condition -> Q^- has CxLS on test pairs."""
    # Right-continuous step-down: Lambda(0) = 3/10 = Lambda(0+). D = {}. is_right_lsc = True.
    lam = _step_down_rc(Fraction(0), Fraction(7, 10), Fraction(3, 10))
    assert is_right_lsc(lam) is True
    assert _compute_D(lam) == []

    # F = G = DiracCDF(0): Q^-(F) = Q^-(G) = 0.
    F = DiracCDF(Fraction(0))
    G = DiracCDF(Fraction(0))
    c = Fraction(0)
    assert Fraction(compute_left_quantile(F, lam)) == c
    assert Fraction(compute_left_quantile(G, lam)) == c
    assert _check_cxls_left(lam, F, G, c) is True

    # ConstantLambda: trivially right-lsc, D={}.
    lam_const = ConstantLambda(Fraction(1, 2))
    assert is_right_lsc(lam_const) is True
    assert _compute_D(lam_const) == []

    # F = DiracCDF(0), G = DiracCDF(0): Q^- = 0.
    assert _check_cxls_left(lam_const, F, G, c) is True

    # ShiftedBernoulli pair with same Q^-
    F2 = ShiftedBernoulliCDF(Fraction(0), Fraction(1, 2))
    G2 = DiracCDF(Fraction(0))
    c2 = Fraction(compute_left_quantile(F2, lam_const))
    c3 = Fraction(compute_left_quantile(G2, lam_const))
    if c2 == c3:
        assert _check_cxls_left(lam_const, F2, G2, c2) is True


def test_cxls_failure_violation():
    """Lambda with non-trivial D-set: non-right-lsc (left-continuous) Lambda has D != {}."""
    # Left-continuous step-down: Lambda(0) = 7/10 (left_val), Lambda(0+) = 3/10. D = {0}.
    lam_lc = _step_down_lc(Fraction(0), Fraction(7, 10), Fraction(3, 10))
    assert is_right_lsc(lam_lc) is False

    D = _compute_D(lam_lc)
    assert D == [Fraction(0)], f"Expected D=[0], got {D}"

    # Q^-(F) for this Lambda: Q^- = 0 for F = DiracCDF(0)
    # (F(0) = 1 >= Lambda(0) = 7/10, and F.left_limit(0) = 0 < Lambda.left_limit(0) = 7/10)
    F = DiracCDF(Fraction(0))
    G = ShiftedBernoulliCDF(Fraction(0), Fraction(1, 2))  # G(0) = 1/2 < 7/10, G.right(0) = 1/2 > 3/10
    qm_F = compute_left_quantile(F, lam_lc)
    qm_G = compute_left_quantile(G, lam_lc)
    assert Fraction(qm_F) == Fraction(0), f"Expected Q^-(F) = 0, got {qm_F}"
    assert Fraction(qm_G) == Fraction(0), f"Expected Q^-(G) = 0, got {qm_G}"

    # For CDFs with DIFFERENT Q^-, CxLS naturally fails: mixture Q^- != F's Q^-
    H_bad = DiracCDF(Fraction(2))  # Q^-_{lam_lc}(H_bad) = 2 (different from F's Q^- = 0)
    qm_bad = compute_left_quantile(H_bad, lam_lc)
    assert Fraction(qm_bad) == Fraction(2)
    # Mix(F, H_bad, 1/2): F has Q^-=0, H_bad has Q^-=2; mixture may give Q^- = 0 or 2
    mix_qm = compute_left_quantile(MixtureCDF(F, H_bad, Fraction(1, 2)), lam_lc)
    # The mixture does NOT have Q^- = 2 (since F "pulls" it towards 0)
    assert Fraction(mix_qm) != Fraction(2), "Mixture should not have Q^- = 2"


def test_q_plus_cxls_strict():
    """Q^+ CxLS requires strict Lambda(x) < Lambda(x+) for all x not in D.

    Step-up Lambda has Lambda(0) = Lambda(0+), violating the strict condition.
    For two CDFs with DIFFERENT Q^+, the mixture Q^+ may not match either.
    """
    # Step-up: Lambda(0) = 7/10 = Lambda(0+). D={} (no right drops). Strict cond fails.
    lam_up = _step_up_rc(Fraction(0), Fraction(3, 10), Fraction(7, 10))
    D = _compute_D(lam_up)
    assert D == []

    # The strict CxLS condition for Q^+ fails: Lambda(0) = Lambda(0+) not strict.
    # F and G with Q^+(F) = 0, Q^+(G) = 1 (different Q^+):
    F = DiracCDF(Fraction(0))   # F(0) = 1 > Lambda(0) = 7/10 -> Q^+(F) = 0
    G = DiscreteCDF([Fraction(0), Fraction(1)], [Fraction(7, 10), Fraction(3, 10)])
    # G(0) = 7/10, Lambda(0) = 7/10. 7/10 > 7/10? No. G.right(0)=7/10 > 7/10? No. At 1: 1 > 7/10. Q^+(G) = 1.

    qp_F = compute_right_quantile(F, lam_up)
    qp_G = compute_right_quantile(G, lam_up)
    assert Fraction(qp_F) == Fraction(0)
    assert Fraction(qp_G) == Fraction(1)

    # Since Q^+(F) != Q^+(G), CxLS doesn't apply and mixture can give any Q^+
    mix = MixtureCDF(F, G, Fraction(1, 2))
    qp_mix = compute_right_quantile(mix, lam_up)
    # Q^+(mix) should be 0 (since H(0) = 1/2*1 + 1/2*7/10 = 5/10+35/100=85/100 > 7/10)
    assert Fraction(qp_mix) == Fraction(0), f"Expected Q^+(mix)=0, got {qp_mix}"
    # But Q^+(G) = 1 != Q^+(mix) = 0: shows mixing can change Q^+
    assert Fraction(qp_mix) != Fraction(qp_G)


def test_d_set_computation():
    """D computed correctly for piecewise constant Lambda."""
    # Right-continuous step-down: Lambda(0) = right_val = 3/10. right_limit = right_val.
    # 3/10 < 3/10? No. D = {}.
    lam_rc = _step_down_rc(Fraction(0), Fraction(7, 10), Fraction(3, 10))
    assert _compute_D(lam_rc) == []

    # Left-continuous step-down: Lambda(0) = left_val = 7/10. right_limit = 3/10.
    # 3/10 < 7/10? Yes. D = {0}.
    lam_lc = _step_down_lc(Fraction(0), Fraction(7, 10), Fraction(3, 10))
    assert _compute_D(lam_lc) == [Fraction(0)]

    # Step-up: Lambda(0) = 7/10 = right_limit. right_limit < evaluate? 7/10 < 7/10? No. D = {}.
    lam_up = _step_up_rc(Fraction(0), Fraction(3, 10), Fraction(7, 10))
    assert _compute_D(lam_up) == []

    # Constant: no breakpoints -> D = {}.
    lam_const = ConstantLambda(Fraction(1, 2))
    assert _compute_D(lam_const) == []

    # Two-breakpoint Lambda with a drop at bp=0 but not at bp=1:
    # bp=0: Lambda(0) = 3/4 (lc), right_limit=1/4. 1/4 < 3/4 -> D includes 0.
    # bp=1: Lambda(1) = 1/4, right_limit=1/4. 1/4 < 1/4? No. D excludes 1.
    lam_two = PiecewiseConstantLambda(
        [Fraction(0), Fraction(1)],
        [Fraction(3, 4), Fraction(1, 4)],
        [Fraction(3, 4), Fraction(1, 4), Fraction(1, 4)],
        Fraction(3, 4), Fraction(1, 4),
    )
    D_two = _compute_D(lam_two)
    assert Fraction(0) in D_two
    assert Fraction(1) not in D_two


def test_mixture_preserves_quantile():
    """When F, G have same Q^-=c, mixture has Q^-=c for ConstantLambda."""
    lam = ConstantLambda(Fraction(1, 2))

    # Both DiracCDF(0): Q^- = 0. Mixture = DiracCDF(0). Q^- = 0.
    F = DiracCDF(Fraction(0))
    G = DiracCDF(Fraction(0))
    c = Fraction(0)
    assert _check_cxls_left(lam, F, G, c) is True

    # F = DiracCDF(1), G = DiracCDF(1): Q^- = 1. Mixture = DiracCDF(1). Q^- = 1.
    F2 = DiracCDF(Fraction(1))
    G2 = DiracCDF(Fraction(1))
    c2 = Fraction(1)
    assert _check_cxls_left(lam, F2, G2, c2) is True

    # F = DiracCDF(0), G = ShiftedBernoulliCDF(0,1/2) with Q^-(G)=0 under lam(1/2):
    # G(0)=1/2>=1/2. Q^-(G)=0. Mix Q^-=0.
    G3 = ShiftedBernoulliCDF(Fraction(0), Fraction(1, 2))
    c3 = Fraction(compute_left_quantile(G3, lam))
    assert c3 == Fraction(0)
    assert _check_cxls_left(lam, F, G3, c3) is True


def test_mixture_breaks_quantile():
    """When conditions are violated (different Q^- values), mixture changes quantile.

    If Q^-(F) != Q^-(G), the mixture's Q^- may not equal Q^-(F).
    """
    lam = ConstantLambda(Fraction(1, 2))

    F = DiracCDF(Fraction(0))   # Q^-(F) = 0
    G = DiracCDF(Fraction(2))   # Q^-(G) = 2

    qm_F = compute_left_quantile(F, lam)
    qm_G = compute_left_quantile(G, lam)
    assert Fraction(qm_F) == Fraction(0)
    assert Fraction(qm_G) == Fraction(2)

    # Mix (F, G, 1/3): H(0) = 1/3 * 1 + 2/3 * 0 = 1/3. Lambda = 1/2. 1/3 < 1/2.
    # H(2) = 1/3 + 2/3 = 1 >= 1/2. Q^-(mix) = 2.
    mix = MixtureCDF(F, G, Fraction(1, 3))
    qm_mix = compute_left_quantile(mix, lam)
    # Mixture gives Q^- = 2 (not 0 = Q^-(F))
    assert Fraction(qm_mix) != Fraction(qm_F), (
        f"Mixture Q^-={qm_mix} should differ from Q^-(F)={qm_F}"
    )

    # Mix (F, G, 2/3): H(0) = 2/3 * 1 + 1/3 * 0 = 2/3 >= 1/2. Q^-(mix) = 0.
    mix2 = MixtureCDF(F, G, Fraction(2, 3))
    qm_mix2 = compute_left_quantile(mix2, lam)
    # Mixture gives Q^- = 0 (not 2 = Q^-(G))
    assert Fraction(qm_mix2) != Fraction(qm_G), (
        f"Mixture Q^-={qm_mix2} should differ from Q^-(G)={qm_G}"
    )

    # This shows that without the CxLS condition (same Q^-), mixtures can give any value
    assert Fraction(qm_mix) != Fraction(qm_mix2), (
        "Different mixing weights give different Q^- when F and G have different Q^-"
    )
