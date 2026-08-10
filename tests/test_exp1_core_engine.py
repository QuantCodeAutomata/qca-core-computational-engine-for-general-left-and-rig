"""Tests for the core computational engine: Q^- and Q^+ exact computation."""

import math
import sys
import os
from fractions import Fraction

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.lambda_function import ConstantLambda, PiecewiseConstantLambda, SinusoidalLambda
from src.cdf import DiracCDF, ShiftedBernoulliCDF, UniformCDF, DiscreteCDF, MixtureCDF
from src.quantiles import compute_left_quantile, compute_right_quantile, classical_left_quantile
from src.properties import is_right_lsc, is_lsc, is_right_continuous, is_monotone_decreasing


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _q_ordered(qm, qp):
    """Return True if Q^- <= Q^+."""
    if math.isinf(qm) and math.isinf(qp):
        return qm <= qp
    if math.isinf(qm):
        return qm == -math.inf
    if math.isinf(qp):
        return qp == math.inf
    return Fraction(qm) <= Fraction(qp)


def _eq(a, b):
    if math.isinf(a) and math.isinf(b):
        return (a > 0) == (b > 0)
    if math.isinf(a) or math.isinf(b):
        return False
    return Fraction(a) == Fraction(b)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_constant_lambda_equals_classical_quantile():
    """ConstantLambda(alpha) gives same Q^- as classical_left_quantile(F, alpha)."""
    # Use DiscreteCDF where atoms are at exact crossing points
    F = DiscreteCDF(
        [Fraction(1, 4), Fraction(1, 2), Fraction(3, 4)],
        [Fraction(1, 3), Fraction(1, 3), Fraction(1, 3)],
    )
    for alpha in [Fraction(1, 4), Fraction(1, 3), Fraction(1, 2), Fraction(2, 3)]:
        lam = ConstantLambda(alpha)
        q_lambda = compute_left_quantile(F, lam)
        q_classic = classical_left_quantile(F, alpha)
        assert _eq(q_lambda, q_classic), (
            f"ConstantLambda({alpha}): Q^-_lambda={q_lambda} != classical={q_classic}"
        )

    # Also check with DiracCDF
    for c in [Fraction(-1), Fraction(0), Fraction(1)]:
        F_d = DiracCDF(c)
        for alpha in [Fraction(1, 4), Fraction(1, 2), Fraction(3, 4)]:
            q_lambda = compute_left_quantile(F_d, ConstantLambda(alpha))
            q_classic = classical_left_quantile(F_d, alpha)
            assert _eq(q_lambda, q_classic), (
                f"DiracCDF({c}) ConstantLambda({alpha}): mismatch"
            )


def test_left_leq_right_quantile():
    """Q^-(F, Lambda) <= Q^+(F, Lambda) for all test pairs."""
    lambdas = [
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
        PiecewiseConstantLambda(
            [Fraction(-1), Fraction(1)],
            [Fraction(8, 10), Fraction(2, 10)],
            [Fraction(3, 10), Fraction(8, 10), Fraction(2, 10)],
            Fraction(3, 10), Fraction(2, 10),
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
    for lam in lambdas:
        for F in cdfs:
            qm = compute_left_quantile(F, lam)
            qp = compute_right_quantile(F, lam)
            assert _q_ordered(qm, qp), f"Q^- <= Q^+ violated: Q^-={qm}, Q^+={qp}"


def test_dirac_cdf_left_quantile():
    """DiracCDF(c) with ConstantLambda(0.5) gives Q^- = c."""
    lam = ConstantLambda(Fraction(1, 2))
    for c_int in range(-3, 4):
        c = Fraction(c_int)
        F = DiracCDF(c)
        qm = compute_left_quantile(F, lam)
        assert not math.isinf(qm), f"Q^- should be finite for DiracCDF({c})"
        assert Fraction(qm) == c, f"Q^- = {qm} should equal c = {c}"


def test_dirac_cdf_right_quantile():
    """DiracCDF(c) with ConstantLambda(0.5) gives Q^+ = c."""
    lam = ConstantLambda(Fraction(1, 2))
    for c_int in range(-3, 4):
        c = Fraction(c_int)
        F = DiracCDF(c)
        qp = compute_right_quantile(F, lam)
        assert not math.isinf(qp), f"Q^+ should be finite for DiracCDF({c})"
        assert Fraction(qp) == c, f"Q^+ = {qp} should equal c = {c}"


def test_uniform_cdf_classical():
    """Piecewise-constant CDF with atoms at 1/4: Q^-(F, 1/4) = 1/4."""
    # The quantile algorithm finds crossings at breakpoints.
    # Use DiscreteCDF with atom at 1/4 to get exact result.
    F = DiscreteCDF([Fraction(1, 4), Fraction(3, 4)], [Fraction(1, 2), Fraction(1, 2)])
    lam = ConstantLambda(Fraction(1, 4))
    qm = compute_left_quantile(F, lam)
    assert not math.isinf(qm)
    assert Fraction(qm) == Fraction(1, 4), f"Expected 1/4, got {qm}"

    # Verify 3/4-quantile
    lam2 = ConstantLambda(Fraction(3, 4))
    qm2 = compute_left_quantile(F, lam2)
    assert Fraction(qm2) == Fraction(3, 4), f"Expected 3/4, got {qm2}"


def test_q_minus_infinity():
    """Lambda with liminf_{x->-inf} = 0 on DiracCDF(0) gives Q^- = -inf."""
    # Lambda = 0 on (-inf, 0), 1 at [0, +inf)
    lam = PiecewiseConstantLambda(
        breakpoints=[Fraction(0)],
        bp_values=[Fraction(1)],
        interval_values=[Fraction(0), Fraction(1)],
        left_ext=Fraction(0),
        right_ext=Fraction(1),
    )
    F = DiracCDF(Fraction(0))
    qm = compute_left_quantile(F, lam)
    assert math.isinf(qm) and qm < 0, f"Expected -inf, got {qm}"


def test_q_plus_infinity():
    """ConstantLambda(1) on DiracCDF(0) gives Q^+ = +inf (F never strictly exceeds Lambda=1)."""
    lam = ConstantLambda(Fraction(1))
    F = DiracCDF(Fraction(0))
    qp = compute_right_quantile(F, lam)
    assert math.isinf(qp) and qp > 0, f"Expected +inf, got {qp}"


def test_two_level_step_lambda():
    """PiecewiseConstantLambda step-up: Q^- at first crossing breakpoint."""
    # Lambda = 3/10 on (-inf,0), 7/10 at 0 and on (0,+inf)
    step_up = PiecewiseConstantLambda(
        breakpoints=[Fraction(0)],
        bp_values=[Fraction(7, 10)],
        interval_values=[Fraction(3, 10), Fraction(7, 10)],
        left_ext=Fraction(3, 10),
        right_ext=Fraction(7, 10),
    )
    # DiscreteCDF with F(0) = 7/10 exactly: first crossing at bp 0
    F = DiscreteCDF([Fraction(0), Fraction(1)], [Fraction(7, 10), Fraction(3, 10)])
    qm = compute_left_quantile(F, step_up)
    assert not math.isinf(qm)
    assert Fraction(qm) == Fraction(0), f"Expected Q^- = 0, got {qm}"

    # With a CDF whose first crossing is at bp 1 (bp_value < Lambda at 0)
    F2 = ShiftedBernoulliCDF(Fraction(0), Fraction(1, 2))  # F2(0) = 1/2 < 7/10
    qm2 = compute_left_quantile(F2, step_up)
    assert Fraction(qm2) == Fraction(1), f"Expected Q^- = 1, got {qm2}"


def test_property_flags():
    """is_right_lsc, is_lsc, is_right_continuous on known Lambda examples."""
    # ConstantLambda: trivially right_lsc, lsc, right_continuous
    lam_const = ConstantLambda(Fraction(1, 2))
    assert is_right_lsc(lam_const) is True
    assert is_lsc(lam_const) is True
    assert is_right_continuous(lam_const) is True

    # Step-down: Lambda = 7/10 on (-inf,0), 3/10 at 0 and on (0,+inf)
    # right_limit(0) = 3/10 = evaluate(0) -> right_continuous; both limits >= value -> lsc
    step_down = PiecewiseConstantLambda(
        [Fraction(0)], [Fraction(3, 10)],
        [Fraction(7, 10), Fraction(3, 10)],
        Fraction(7, 10), Fraction(3, 10),
    )
    assert is_right_lsc(step_down) is True
    assert is_lsc(step_down) is True
    assert is_right_continuous(step_down) is True

    # Step-up: Lambda = 3/10 on (-inf,0), 7/10 at 0 and on (0,+inf)
    # right_limit(0) = 7/10 = evaluate(0) -> right_lsc; but left_limit(0)=3/10 < evaluate(0)=7/10 -> NOT lsc
    step_up = PiecewiseConstantLambda(
        [Fraction(0)], [Fraction(7, 10)],
        [Fraction(3, 10), Fraction(7, 10)],
        Fraction(3, 10), Fraction(7, 10),
    )
    assert is_right_lsc(step_up) is True
    assert is_lsc(step_up) is False

    # Non-right-lsc: Lambda(0) = 8/10, Lambda(0+) = 3/10 (drops to the right -> not right_lsc)
    # Wait: right_limit(0) = 3/10 < evaluate(0) = 8/10 -> NOT right_lsc
    # We need right_limit(bp) >= evaluate(bp) for right_lsc.
    # The standard step-down with bp_value = evaluate = 8/10, right_iv = 3/10:
    # right_limit(0) = 3/10 < 8/10 = evaluate(0) -> NOT right_lsc
    lam_non_rlsc = PiecewiseConstantLambda(
        [Fraction(0)], [Fraction(8, 10)],
        [Fraction(8, 10), Fraction(3, 10)],
        Fraction(8, 10), Fraction(3, 10),
    )
    assert is_right_lsc(lam_non_rlsc) is False


def test_one_sided_limits():
    """right_limit(x) and left_limit(x) are correct at breakpoints."""
    step_down = PiecewiseConstantLambda(
        [Fraction(0)], [Fraction(3, 10)],
        [Fraction(7, 10), Fraction(3, 10)],
        Fraction(7, 10), Fraction(3, 10),
    )
    bp = Fraction(0)
    assert step_down.left_limit(bp) == Fraction(7, 10)
    assert step_down.evaluate(bp) == Fraction(3, 10)
    assert step_down.right_limit(bp) == Fraction(3, 10)

    step_up = PiecewiseConstantLambda(
        [Fraction(0)], [Fraction(7, 10)],
        [Fraction(3, 10), Fraction(7, 10)],
        Fraction(3, 10), Fraction(7, 10),
    )
    assert step_up.left_limit(bp) == Fraction(3, 10)
    assert step_up.evaluate(bp) == Fraction(7, 10)
    assert step_up.right_limit(bp) == Fraction(7, 10)

    # Two-breakpoint Lambda
    lam_two = PiecewiseConstantLambda(
        [Fraction(-1), Fraction(1)],
        [Fraction(8, 10), Fraction(2, 10)],
        [Fraction(3, 10), Fraction(8, 10), Fraction(2, 10)],
        Fraction(3, 10), Fraction(2, 10),
    )
    assert lam_two.left_limit(Fraction(-1)) == Fraction(3, 10)
    assert lam_two.evaluate(Fraction(-1)) == Fraction(8, 10)
    assert lam_two.right_limit(Fraction(-1)) == Fraction(8, 10)
    assert lam_two.left_limit(Fraction(1)) == Fraction(8, 10)
    assert lam_two.evaluate(Fraction(1)) == Fraction(2, 10)
    assert lam_two.right_limit(Fraction(1)) == Fraction(2, 10)


def test_validate_cdf():
    """validate() raises no error for valid CDFs."""
    DiracCDF(Fraction(0)).validate()
    ShiftedBernoulliCDF(Fraction(0), Fraction(1, 2)).validate()
    UniformCDF(Fraction(0), Fraction(1)).validate()
    DiscreteCDF(
        [Fraction(0), Fraction(1)],
        [Fraction(1, 2), Fraction(1, 2)],
    ).validate()
    MixtureCDF(DiracCDF(Fraction(0)), DiracCDF(Fraction(1)), Fraction(1, 2)).validate()


def test_mixture_cdf():
    """MixtureCDF(F, G, lam).evaluate(x) = lam*F(x) + (1-lam)*G(x)."""
    F = DiracCDF(Fraction(0))
    G = DiracCDF(Fraction(1))
    lam = Fraction(1, 2)
    H = MixtureCDF(F, G, lam)

    # H(x) = 1/2 * F(x) + 1/2 * G(x)
    assert H.evaluate(Fraction(-1)) == Fraction(0)           # 1/2*0 + 1/2*0
    assert H.evaluate(Fraction(0)) == Fraction(1, 2)         # 1/2*1 + 1/2*0
    assert H.evaluate(Fraction(1, 2)) == Fraction(1, 2)      # 1/2*1 + 1/2*0
    assert H.evaluate(Fraction(1)) == Fraction(1)            # 1/2*1 + 1/2*1
    assert H.evaluate(Fraction(2)) == Fraction(1)            # 1/2*1 + 1/2*1

    # Also verify left and right limits
    assert H.left_limit(Fraction(0)) == Fraction(0)          # 1/2*0 + 1/2*0
    assert H.right_limit(Fraction(0)) == Fraction(1, 2)      # right-continuous

    # Three-way mixture
    F2 = DiracCDF(Fraction(2))
    H2 = MixtureCDF(F, F2, Fraction(3, 4))
    # H2 = 3/4 * DiracCDF(0) + 1/4 * DiracCDF(2)
    assert H2.evaluate(Fraction(-1)) == Fraction(0)
    assert H2.evaluate(Fraction(0)) == Fraction(3, 4)
    assert H2.evaluate(Fraction(1)) == Fraction(3, 4)
    assert H2.evaluate(Fraction(2)) == Fraction(1)
