"""exp_2_well_posedness.py — Well-Posedness, Finiteness, Constancy, and Attainment Properties

Tests:
  Lemma 2.3 — finiteness characterisation of Q^-
  Lemma 2.4 — constancy on Dirac CDFs
  Lemma 2.5 — attainment of Q^- under right-lsc / non-right-lsc Lambda
"""

import math
import os
import sys
from fractions import Fraction

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.lambda_function import ConstantLambda, PiecewiseConstantLambda
from src.cdf import DiracCDF, ShiftedBernoulliCDF, UniformCDF, DiscreteCDF
from src.quantiles import compute_left_quantile, compute_right_quantile
from src.properties import is_right_lsc, compute_N0

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
RESULTS_FILE = os.path.join(RESULTS_DIR, "exp_2_results.txt")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _fmt(v):
    if math.isinf(v):
        return "+inf" if v > 0 else "-inf"
    return str(Fraction(v))


def attainment_holds(F, Lambda, q):
    """Return True if F(q) >= Lambda(q), i.e., the infimum is attained."""
    if math.isinf(q):
        return True  # convention: treat ±inf as attained vacuously
    q_f = Fraction(q)
    return F.evaluate(q_f) >= Lambda.evaluate(q_f)


# ---------------------------------------------------------------------------
# Lemma 2.3 — Finiteness characterisation
# ---------------------------------------------------------------------------

def test_lemma_2_3(lines):
    lines.append("\n[Lemma 2.3] Finiteness of Q^-_Lambda(F)")
    lines.append("  Q^- > -inf for all F  iff  liminf_{x->-inf} Lambda(x) > 0")
    lines.append("  Q^- may be -inf          iff  liminf_{x->-inf} Lambda(x) = 0\n")

    # Lambdas with left_ext > 0  => Q^- is always finite
    lam_pos = [
        ("ConstantLambda(1/2)",   ConstantLambda(Fraction(1, 2))),
        ("step_up 0.3->0.7",      PiecewiseConstantLambda(
            [Fraction(0)], [Fraction(7, 10)],
            [Fraction(3, 10), Fraction(7, 10)],
            Fraction(3, 10), Fraction(7, 10))),
        ("step_down 0.7->0.3",    PiecewiseConstantLambda(
            [Fraction(0)], [Fraction(3, 10)],
            [Fraction(7, 10), Fraction(3, 10)],
            Fraction(7, 10), Fraction(3, 10))),
    ]

    # Lambda with left_ext = 0  => Q^- can be -inf
    lam_zero = [
        ("zero->1 at 0",   PiecewiseConstantLambda(
            [Fraction(0)], [Fraction(1)],
            [Fraction(0), Fraction(1)],
            Fraction(0), Fraction(1))),
        ("zero->1/2 at 1", PiecewiseConstantLambda(
            [Fraction(1)], [Fraction(1, 2)],
            [Fraction(0), Fraction(1, 2)],
            Fraction(0), Fraction(1, 2))),
    ]

    cdfs = [
        ("DiracCDF(0)",     DiracCDF(Fraction(0))),
        ("DiracCDF(1)",     DiracCDF(Fraction(1))),
        ("Bernoulli(0,1/2)",ShiftedBernoulliCDF(Fraction(0), Fraction(1, 2))),
        ("Uniform(0,1)",    UniformCDF(Fraction(0), Fraction(1))),
    ]

    lines.append("  --- Lambdas with liminf > 0 (expect Q^- > -inf always) ---")
    for lname, lam in lam_pos:
        left_ext = lam.left_extension()
        for fname, F in cdfs:
            qm = compute_left_quantile(F, lam)
            finite = not (math.isinf(qm) and qm < 0)
            lines.append(
                f"    Lambda='{lname}' (left_ext={left_ext}), F={fname}: "
                f"Q^-={_fmt(qm)}, finite={finite}"
            )

    lines.append("\n  --- Lambdas with liminf = 0 (Q^- may be -inf) ---")
    found_neg_inf = False
    for lname, lam in lam_zero:
        left_ext = lam.left_extension()
        for fname, F in cdfs:
            qm = compute_left_quantile(F, lam)
            is_neg_inf = math.isinf(qm) and qm < 0
            if is_neg_inf:
                found_neg_inf = True
            lines.append(
                f"    Lambda='{lname}' (left_ext={left_ext}), F={fname}: "
                f"Q^-={_fmt(qm)}, is_-inf={is_neg_inf}"
            )
    lines.append(f"\n  => Found Q^-=-inf case: {found_neg_inf}  (expected: True)")


# ---------------------------------------------------------------------------
# Lemma 2.4 — Constancy on Dirac CDFs
# ---------------------------------------------------------------------------

def test_lemma_2_4(lines):
    lines.append("\n[Lemma 2.4] Constancy: Q^-_Lambda(F_c) = Q^+_Lambda(F_c) = c for all c")
    lines.append("  This holds when Lambda(c) in (0,1) strictly, so F_c crosses Lambda.\n")

    # Lambdas for which the constancy property should hold everywhere
    lambdas = [
        ("ConstantLambda(1/2)", ConstantLambda(Fraction(1, 2))),
        ("step_down 0.7->0.3",  PiecewiseConstantLambda(
            [Fraction(0)], [Fraction(3, 10)],
            [Fraction(7, 10), Fraction(3, 10)],
            Fraction(7, 10), Fraction(3, 10))),
    ]

    c_grid = [Fraction(k, 4) for k in range(-2, 7)]

    for lname, lam in lambdas:
        lines.append(f"  Lambda = '{lname}'")
        header = f"    {'c':>6}  {'Q^-(F_c)':>12}  {'Q^+(F_c)':>12}  {'=c?':>6}"
        lines.append(header)
        for c in c_grid:
            F_c = DiracCDF(c)
            qm = compute_left_quantile(F_c, lam)
            qp = compute_right_quantile(F_c, lam)
            qm_f = Fraction(qm) if not math.isinf(qm) else qm
            qp_f = Fraction(qp) if not math.isinf(qp) else qp
            eq_c = (not math.isinf(qm) and Fraction(qm) == c) and \
                   (not math.isinf(qp) and Fraction(qp) == c)
            lines.append(
                f"    {str(c):>6}  {_fmt(qm):>12}  {_fmt(qp):>12}  {'✓' if eq_c else '○'}"
            )
        lines.append("")


# ---------------------------------------------------------------------------
# Lemma 2.5 — Attainment
# ---------------------------------------------------------------------------

def test_lemma_2_5(lines):
    lines.append("\n[Lemma 2.5] Attainment: F(Q^-) >= Lambda(Q^-) iff Lambda is right-lsc\n")

    # Right-lsc Lambda: attainment should hold
    rlsc_lambdas = [
        ("ConstantLambda(1/2)",    ConstantLambda(Fraction(1, 2))),
        ("step_up 0.3->0.7",       PiecewiseConstantLambda(
            [Fraction(0)], [Fraction(7, 10)],
            [Fraction(3, 10), Fraction(7, 10)],
            Fraction(3, 10), Fraction(7, 10))),
        ("step_down (right-lsc)",  PiecewiseConstantLambda(
            [Fraction(0)], [Fraction(3, 10)],
            [Fraction(7, 10), Fraction(3, 10)],
            Fraction(7, 10), Fraction(3, 10))),
    ]

    # Non-right-lsc Lambda: Lambda drops to the right of the breakpoint
    # Lambda(0)=0.8, Lambda(0+)=0.3  => is_right_lsc=False
    non_rlsc_lambda = PiecewiseConstantLambda(
        [Fraction(0)], [Fraction(8, 10)],
        [Fraction(8, 10), Fraction(3, 10)],
        Fraction(8, 10), Fraction(3, 10),
    )
    non_rlsc_lambdas = [("non-right-lsc: 0.8 drop to 0.3", non_rlsc_lambda)]

    cdfs = [
        ("DiracCDF(0)",      DiracCDF(Fraction(0))),
        ("Bernoulli(0,1/2)", ShiftedBernoulliCDF(Fraction(0), Fraction(1, 2))),
        ("Uniform(0,1)",     UniformCDF(Fraction(0), Fraction(1))),
        ("Discrete(-1,0,1)", DiscreteCDF(
            [Fraction(-1), Fraction(0), Fraction(1)],
            [Fraction(1, 4), Fraction(1, 2), Fraction(1, 4)])),
    ]

    lines.append("  === Right-lsc Lambdas (attainment expected to hold) ===")
    all_rlsc_attained = True
    for lname, lam in rlsc_lambdas:
        rlsc_flag = is_right_lsc(lam)
        lines.append(f"  Lambda='{lname}', is_right_lsc={rlsc_flag}")
        for fname, F in cdfs:
            qm = compute_left_quantile(F, lam)
            att = attainment_holds(F, lam, qm)
            if not att:
                all_rlsc_attained = False
            lines.append(f"    F={fname}: Q^-={_fmt(qm)}, attained={att}")

    lines.append(f"\n  => All right-lsc attainments hold: {all_rlsc_attained}")

    lines.append("\n  === Non-right-lsc Lambdas (attainment may fail) ===")
    any_failed = False
    for lname, lam in non_rlsc_lambdas:
        rlsc_flag = is_right_lsc(lam)
        n0 = compute_N0(lam)
        lines.append(
            f"  Lambda='{lname}', is_right_lsc={rlsc_flag}, N0={_fmt(n0)}"
        )
        for fname, F in cdfs:
            qm = compute_left_quantile(F, lam)
            att = attainment_holds(F, lam, qm)
            if not att:
                any_failed = True
            lines.append(f"    F={fname}: Q^-={_fmt(qm)}, attained={att}")

    lines.append(f"\n  => At least one attainment failure found: {any_failed}")

    # Also compute N0 for each lambda in the right-lsc group
    lines.append("\n  === N0 = inf{x: Lambda(x)=0} for test Lambdas ===")
    all_test = rlsc_lambdas + non_rlsc_lambdas
    for lname, lam in all_test:
        n0 = compute_N0(lam)
        lines.append(f"    '{lname}': N0 = {_fmt(n0)}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    lines = []
    lines.append("=" * 72)
    lines.append("EXPERIMENT 2 — Well-Posedness, Finiteness, Constancy, and Attainment")
    lines.append("=" * 72)

    test_lemma_2_3(lines)
    test_lemma_2_4(lines)
    test_lemma_2_5(lines)

    report = "\n".join(lines)
    print(report)
    with open(RESULTS_FILE, "w") as f:
        f.write(report + "\n")
    print(f"\nResults saved to {RESULTS_FILE}")


if __name__ == "__main__":
    main()
