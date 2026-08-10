"""exp_5_continuity.py — Weak Upper/Lower Semicontinuity and Weak Continuity
Characterizations

Tests:
  Theorem 5.1 — Q^+_Lambda weakly USC iff Condition 5.1 holds
  Theorem 5.2 — Q^-_Lambda weakly LSC iff Lambda is LSC (under right-lsc + standard repr)
  Conditions 5.1, 5.2, 5.3 structural checks
"""

import math
import os
import sys
from fractions import Fraction

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.lambda_function import ConstantLambda, PiecewiseConstantLambda
from src.cdf import DiracCDF, ShiftedBernoulliCDF, UniformCDF, DiscreteCDF, MixtureCDF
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

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
RESULTS_FILE = os.path.join(RESULTS_DIR, "exp_5_results.txt")


def _fmt(v):
    if math.isinf(v):
        return "+inf" if v > 0 else "-inf"
    return str(Fraction(v))


# ---------------------------------------------------------------------------
# Build weak convergence sequences
# ---------------------------------------------------------------------------

def build_sequences():
    """Return a dict of named WeakConvergenceSequences."""
    sequences = {}

    # 1. Dirac sequence: DiracCDF(n/(n+1)) -> DiracCDF(1) weakly
    N = 10
    dirac_seq = [DiracCDF(Fraction(n, n + 1)) for n in range(1, N + 1)]
    sequences["dirac_to_1"] = WeakConvergenceSequence(
        cdfs=dirac_seq,
        limit=DiracCDF(Fraction(1)),
    )

    # 2. Two-point: (1-1/n)*DiracCDF(0) + (1/n)*DiracCDF(2) -> DiracCDF(0)
    two_pt = [
        MixtureCDF(DiracCDF(Fraction(0)), DiracCDF(Fraction(2)), Fraction(n - 1, n))
        for n in range(2, N + 2)
    ]
    sequences["two_point_to_dirac0"] = WeakConvergenceSequence(
        cdfs=two_pt,
        limit=DiracCDF(Fraction(0)),
    )

    # 3. Discrete approximation to Uniform(0,1): n equally-spaced atoms at k/n, k=0..n-1
    def discrete_uniform(n):
        atoms = [Fraction(k, n) for k in range(n)]
        probs = [Fraction(1, n)] * n
        return DiscreteCDF(atoms, probs)

    disc_seq = [discrete_uniform(n) for n in range(2, N + 2)]
    sequences["discrete_to_uniform"] = WeakConvergenceSequence(
        cdfs=disc_seq,
        limit=UniformCDF(Fraction(0), Fraction(1)),
    )

    return sequences


# ---------------------------------------------------------------------------
# Lambda functions for testing
# ---------------------------------------------------------------------------

def build_lambdas():
    # Satisfies Condition 5.1 (Lambda(x) >= Lambda(x+) everywhere): right-continuous step-down
    # Lambda jumps DOWN (or is flat) at every breakpoint: is_right_lsc fails, but Cond 5.1 holds
    lam_c51_ok = PiecewiseConstantLambda(
        breakpoints=[Fraction(0)],
        bp_values=[Fraction(3, 4)],
        interval_values=[Fraction(3, 4), Fraction(1, 4)],
        left_ext=Fraction(3, 4),
        right_ext=Fraction(1, 4),
    )

    # Violates Condition 5.1: Lambda jumps UP at breakpoint (right-lsc but not Cond 5.1)
    lam_c51_bad = PiecewiseConstantLambda(
        breakpoints=[Fraction(0)],
        bp_values=[Fraction(7, 10)],
        interval_values=[Fraction(3, 10), Fraction(7, 10)],
        left_ext=Fraction(3, 10),
        right_ext=Fraction(7, 10),
    )

    # LSC Lambda (both left and right limits >= value at bp): constant is trivially lsc
    lam_lsc = ConstantLambda(Fraction(1, 2))

    # Non-lsc Lambda: left_limit < at_val at breakpoint (jumps UP from the left)
    # Lambda = 0.3 on (-inf,0), 0.7 at 0, 0.7 on (0,inf)
    # left_limit(0) = 0.3 < 0.7 = Lambda(0): not lsc
    lam_non_lsc = PiecewiseConstantLambda(
        breakpoints=[Fraction(0)],
        bp_values=[Fraction(7, 10)],
        interval_values=[Fraction(3, 10), Fraction(7, 10)],
        left_ext=Fraction(3, 10),
        right_ext=Fraction(7, 10),
    )

    return {
        "step_down (Cond5.1 ok)":  lam_c51_ok,
        "step_up   (Cond5.1 bad)": lam_c51_bad,
        "constant  (lsc)":         lam_lsc,
        "step_up   (non-lsc)":     lam_non_lsc,
    }


# ---------------------------------------------------------------------------
# Test Theorem 5.1 — weak USC for Q^+
# ---------------------------------------------------------------------------

def test_theorem_5_1(lines, lambdas, sequences):
    lines.append("\n[Theorem 5.1] Q^+_Lambda weakly USC iff Condition 5.1\n")
    lines.append("  Condition 5.1: Lambda(x) >= liminf_{y->x+} Lambda(y)  for all x")
    lines.append("  (i.e., Lambda can only jump DOWN, not up, at breakpoints)\n")

    for lname, lam in lambdas.items():
        c51 = check_condition_5_1(lam)
        rl  = is_right_lsc(lam)
        res = check_weak_usc_right_quantile(lam, list(sequences.values()))
        holds = res["holds"]
        lines.append(f"  Lambda='{lname}'")
        lines.append(f"    Cond5.1={c51}, right_lsc={rl}, weak_USC_Q^+={holds}")
        for i, (sname, sr) in enumerate(zip(sequences.keys(), res["sequence_results"])):
            lines.append(
                f"    Sequence '{sname}': limsup_Q^+={_fmt(sr['limsup_sequence'])}, "
                f"Q^+(limit)={_fmt(sr['limit_quantile'])}, holds={sr['holds']}"
            )
        lines.append("")


# ---------------------------------------------------------------------------
# Test Theorem 5.2 — weak LSC for Q^-
# ---------------------------------------------------------------------------

def test_theorem_5_2(lines, lambdas, sequences):
    lines.append("\n[Theorem 5.2] Q^-_Lambda weakly LSC iff Lambda is LSC\n")
    lines.append("  LSC = left_limit(x) >= Lambda(x)  for all x\n")

    for lname, lam in lambdas.items():
        lsc = is_lsc(lam)
        res = check_weak_lsc_left_quantile(lam, list(sequences.values()))
        holds = res["holds"]
        lines.append(f"  Lambda='{lname}'")
        lines.append(f"    is_lsc={lsc}, weak_LSC_Q^-={holds}")
        for sname, sr in zip(sequences.keys(), res["sequence_results"]):
            lines.append(
                f"    Sequence '{sname}': liminf_Q^-={_fmt(sr['liminf_sequence'])}, "
                f"Q^-(limit)={_fmt(sr['limit_quantile'])}, holds={sr['holds']}"
            )
        lines.append("")


# ---------------------------------------------------------------------------
# Structural condition checks
# ---------------------------------------------------------------------------

def test_structural_conditions(lines, lambdas):
    lines.append("\n[Structural Conditions 5.1, 5.2, 5.3]\n")

    # Additional Lambdas for conditions 5.2 and 5.3
    # Cond 5.2: Lambda=1 on (-inf,a), strictly decreasing on [a,+inf), then -> 0
    lam_c52 = PiecewiseConstantLambda(
        breakpoints=[Fraction(0), Fraction(1), Fraction(2)],
        bp_values=[Fraction(3, 4), Fraction(1, 2), Fraction(0)],
        interval_values=[Fraction(1), Fraction(3, 4), Fraction(1, 2), Fraction(0)],
        left_ext=Fraction(1),
        right_ext=Fraction(0),
    )

    # Cond 5.3: strictly decreasing on (-inf,N0), = 0 on [N0,+inf)
    lam_c53 = PiecewiseConstantLambda(
        breakpoints=[Fraction(-1), Fraction(0)],
        bp_values=[Fraction(1, 2), Fraction(0)],
        interval_values=[Fraction(1), Fraction(1, 2), Fraction(0)],
        left_ext=Fraction(1),
        right_ext=Fraction(0),
    )

    all_lams = dict(lambdas)
    all_lams["strict_dec->0 (Cond5.2)"] = lam_c52
    all_lams["strict_dec->0 (Cond5.3)"] = lam_c53

    header = f"  {'Lambda':30s}  {'C5.1':>6}  {'C5.2':>6}  {'C5.3':>6}"
    lines.append(header)
    lines.append("  " + "-" * (len(header) - 2))
    for lname, lam in all_lams.items():
        c51 = check_condition_5_1(lam)
        c52 = check_condition_5_2(lam)
        c53 = check_condition_5_3(lam)
        lines.append(
            f"  {lname:30s}  {str(c51):>6}  {str(c52):>6}  {str(c53):>6}"
        )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    lines = []
    lines.append("=" * 72)
    lines.append("EXPERIMENT 5 — Weak Semicontinuity and Continuity Characterizations")
    lines.append("=" * 72)

    sequences = build_sequences()
    lambdas   = build_lambdas()

    lines.append("\nWeak convergence sequences:")
    for sname, seq in sequences.items():
        converges = seq.verify_convergence()
        lines.append(f"  '{sname}': converges={converges}, length={len(seq.cdfs)}")

    test_theorem_5_1(lines, lambdas, sequences)
    test_theorem_5_2(lines, lambdas, sequences)
    test_structural_conditions(lines, lambdas)

    report = "\n".join(lines)
    print(report)
    with open(RESULTS_FILE, "w") as f:
        f.write(report + "\n")
    print(f"\nResults saved to {RESULTS_FILE}")


if __name__ == "__main__":
    main()
