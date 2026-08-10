"""exp_3_identifiability.py — Identifiability and Reconstruction of Lambda
from Shifted Bernoulli Quantiles

Tests:
  Lemma 3.2   — N0 characterisation via Bernoulli quantiles
  Proposition 3.3 — Pointwise reconstruction of Lambda (left quantile)
  Proposition 3.5 — Analogous reconstruction (right quantile)
  Example 3.4 — Failure of identifiability
"""

import math
import os
import sys
from fractions import Fraction

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.lambda_function import ConstantLambda, PiecewiseConstantLambda
from src.cdf import DiracCDF, ShiftedBernoulliCDF, MixtureCDF
from src.quantiles import compute_left_quantile, compute_right_quantile
from src.properties import compute_N0

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
RESULTS_FILE = os.path.join(RESULTS_DIR, "exp_3_results.txt")


def _fmt(v):
    if math.isinf(v):
        return "+inf" if v > 0 else "-inf"
    return str(Fraction(v))


# ---------------------------------------------------------------------------
# Helper: quantile on ShiftedBernoulli B_{x,p}
# ---------------------------------------------------------------------------

def quantile_on_shifted_bernoulli(Lambda, x, p, side="left"):
    """Return Q^-_Lambda(B_{x,p}) if side='left', Q^+_Lambda(B_{x,p}) if side='right'.

    B_{x,p} = ShiftedBernoulliCDF(x, p) which satisfies:
      B_{x,p}(t) = 0       for t < x
      B_{x,p}(t) = 1 - p   for x <= t < x + 1
      B_{x,p}(t) = 1       for t >= x + 1
    """
    B = ShiftedBernoulliCDF(Fraction(x), Fraction(p))
    if side == "left":
        return compute_left_quantile(B, Lambda)
    return compute_right_quantile(B, Lambda)


# ---------------------------------------------------------------------------
# Lemma 3.2 — N0 via Bernoulli quantiles
# ---------------------------------------------------------------------------

def test_lemma_3_2(lines, Lambda, lname):
    """Verify N0 = inf{x : Q^-_Lambda(B_{x,0}) != x}."""
    N0_direct = compute_N0(Lambda)

    # Scan x values; for each compute Q^-_Lambda(B_{x,0}) = Q^-_Lambda(DiracCDF(x))
    x_grid = [Fraction(k, 4) for k in range(-8, 13)]
    first_mismatch = math.inf
    for x in x_grid:
        q = quantile_on_shifted_bernoulli(Lambda, x, Fraction(0), side="left")
        if math.isinf(q) or Fraction(q) != x:
            first_mismatch = float(x)
            break

    lines.append(f"  Lambda='{lname}':")
    lines.append(f"    N0 (direct)   = {_fmt(N0_direct)}")
    lines.append(
        f"    N0 (Bernoulli)= {first_mismatch}  "
        f"(first x in grid where Q^-_Lambda(B_{{x,0}}) != x)"
    )
    match = (
        (math.isinf(N0_direct) and math.isinf(first_mismatch)) or
        (not math.isinf(N0_direct) and not math.isinf(first_mismatch)
         and abs(N0_direct - first_mismatch) < 1e-9)
    )
    lines.append(f"    Match: {match}")


# ---------------------------------------------------------------------------
# Proposition 3.3 — Reconstruction of Lambda from left quantiles
# ---------------------------------------------------------------------------

def reconstruct_lambda_left(Lambda, x, p_grid):
    """Reconstruct Lambda(x) as inf{1-p : Q^-_Lambda(B_{x,p}) = x}."""
    min_one_minus_p = Fraction(1)  # initialise to 1 (upper bound)
    for p in p_grid:
        q = quantile_on_shifted_bernoulli(Lambda, x, p, side="left")
        if not math.isinf(q) and Fraction(q) == Fraction(x):
            one_minus_p = Fraction(1) - Fraction(p)
            if one_minus_p < min_one_minus_p:
                min_one_minus_p = one_minus_p
    return min_one_minus_p


# Proposition 3.5 — right quantile version
def reconstruct_lambda_right(Lambda, x, p_grid):
    """Reconstruct Lambda(x) from right quantiles as inf{1-p : Q^+_Lambda(B_{x,p}) = x}."""
    min_one_minus_p = Fraction(1)
    for p in p_grid:
        q = quantile_on_shifted_bernoulli(Lambda, x, p, side="right")
        if not math.isinf(q) and Fraction(q) == Fraction(x):
            one_minus_p = Fraction(1) - Fraction(p)
            if one_minus_p < min_one_minus_p:
                min_one_minus_p = one_minus_p
    return min_one_minus_p


def test_proposition_3_3(lines, Lambda, lname):
    """Verify Lambda(x) == inf{1-p: Q^-_Lambda(B_{x,p}) = x} for x <= N0."""
    N0 = compute_N0(Lambda)
    # Dense rational p grid
    p_grid = [Fraction(k, 20) for k in range(0, 21)]

    x_test = [Fraction(k, 4) for k in range(-4, 5)]
    lines.append(f"  Lambda='{lname}'  N0={_fmt(N0)}")
    lines.append(f"    {'x':>6}  {'Lambda(x)':>12}  {'reconstructed':>14}  {'match':>7}")
    all_match = True
    for x in x_test:
        if not math.isinf(N0) and x > Fraction(N0):
            continue  # only test x <= N0
        true_val = Lambda.evaluate(x)
        recon_val = reconstruct_lambda_left(Lambda, x, p_grid)
        if isinstance(true_val, float):
            # sinusoidal or non-rational: skip exact comparison
            match = abs(float(true_val) - float(recon_val)) < 0.1
        else:
            match = Fraction(true_val) == recon_val
        if not match:
            all_match = False
        lines.append(
            f"    {str(x):>6}  {str(true_val):>12}  {str(recon_val):>14}  {'✓' if match else '✗'}"
        )
    lines.append(f"    All match: {all_match}")


def test_proposition_3_5(lines, Lambda, lname):
    """Verify Lambda(x) from right quantile reconstruction."""
    N0 = compute_N0(Lambda)
    p_grid = [Fraction(k, 20) for k in range(0, 21)]
    x_test = [Fraction(k, 4) for k in range(-4, 5)]
    lines.append(f"  Lambda='{lname}'  (Q^+ version)  N0={_fmt(N0)}")
    lines.append(f"    {'x':>6}  {'Lambda(x)':>12}  {'recon_right':>14}  {'match':>7}")
    all_match = True
    for x in x_test:
        if not math.isinf(N0) and x > Fraction(N0):
            continue
        true_val = Lambda.evaluate(x)
        recon_val = reconstruct_lambda_right(Lambda, x, p_grid)
        if isinstance(true_val, float):
            match = abs(float(true_val) - float(recon_val)) < 0.1
        else:
            match = Fraction(true_val) == recon_val
        if not match:
            all_match = False
        lines.append(
            f"    {str(x):>6}  {str(true_val):>12}  {str(recon_val):>14}  {'✓' if match else '✗'}"
        )
    lines.append(f"    All match: {all_match}")


# ---------------------------------------------------------------------------
# Example 3.4 — Failure of identifiability
# ---------------------------------------------------------------------------

def test_example_3_4(lines):
    """Reproduce Example 3.4.

    G = ShiftedBernoulliCDF(0, 1/2): G(t) = 0 for t<0, 1/2 for 0<=t<1, 1 for t>=1.

    Lambda_epsilon (piecewise constant):
      - 1       for x < 0
      - epsilon for x = 0  (the breakpoint value)
      - 9/10   for x in (0, 1]
      - 9/10   for x > 1

    Key: G(0) = 1/2.
      epsilon = 1/2: G(0)=1/2 >= 1/2=Lambda(0). Q^- = 0.
      epsilon > 1/2: G(0)=1/2 < epsilon=Lambda(0). Q^- moves to 1
                     because G(x)=1/2 < 9/10=Lambda(x) on (0,1),
                     then G(1)=1 >= 9/10.

    The two Lambdas differ ONLY at x=0 yet produce different Q^-.
    This illustrates the limit of identifiability from Bernoulli quantiles.
    """
    lines.append("\n[Example 3.4] Failure of identifiability\n")

    # G = B_{0, 1/2}
    G = ShiftedBernoulliCDF(Fraction(0), Fraction(1, 2))

    def make_lambda_epsilon(eps):
        # breakpoints at 0 and 1
        # interval_values: [1, 9/10, 9/10]  => constant 1 on (-inf,0), 9/10 on (0,1) and (1,inf)
        # bp_values: [eps, 9/10]
        return PiecewiseConstantLambda(
            breakpoints=[Fraction(0), Fraction(1)],
            bp_values=[Fraction(eps), Fraction(9, 10)],
            interval_values=[Fraction(1), Fraction(9, 10), Fraction(9, 10)],
            left_ext=Fraction(1),
            right_ext=Fraction(9, 10),
        )

    # epsilon = 1/2  => G(0)=1/2 >= Lambda(0)=1/2 => Q^- = 0
    eps_half = Fraction(1, 2)
    lam_half = make_lambda_epsilon(eps_half)
    qm_half = compute_left_quantile(G, lam_half)
    lines.append(f"  epsilon = {eps_half}")
    lines.append(f"  Lambda_{{1/2}}: 1 for x<0, 1/2 at 0, 9/10 for x>0")
    lines.append(f"  Q^-_{{Lambda_{{1/2}}}}(G) = {_fmt(qm_half)}  (expected: 0)")
    lines.append(f"  Verification: G(0)={G.evaluate(Fraction(0))}, Lambda(0)={lam_half.evaluate(Fraction(0))}")

    # epsilon = 3/5 > 1/2
    eps_big = Fraction(3, 5)
    lam_big = make_lambda_epsilon(eps_big)
    qm_big = compute_left_quantile(G, lam_big)
    lines.append(f"\n  epsilon = {eps_big} > 1/2")
    lines.append(f"  Lambda_{{3/5}}: 1 for x<0, 3/5 at 0, 9/10 for x>0")
    lines.append(f"  Q^-_{{Lambda_{{3/5}}}}(G) = {_fmt(qm_big)}  (expected: 1)")
    lines.append(f"  Verification: G(0)={G.evaluate(Fraction(0))}, Lambda(0)={lam_big.evaluate(Fraction(0))}")
    lines.append(f"                G(0+)={G.right_limit(Fraction(0))}, Lambda(0+)={lam_big.right_limit(Fraction(0))}")
    lines.append(f"                G(1)={G.evaluate(Fraction(1))}, Lambda(1)={lam_big.evaluate(Fraction(1))}")

    # epsilon = 7/10 > 1/2
    eps_big2 = Fraction(7, 10)
    lam_big2 = make_lambda_epsilon(eps_big2)
    qm_big2 = compute_left_quantile(G, lam_big2)
    lines.append(f"\n  epsilon = {eps_big2} > 1/2")
    lines.append(f"  Q^-_{{Lambda_{{7/10}}}}(G) = {_fmt(qm_big2)}  (expected: 1)")

    lines.append(
        "\n  => Same G, but different epsilon => different Q^-: identifiability fails."
    )
    lines.append(
        "     Lambda_{1/2} and Lambda_{3/5} both agree on Q^-(B_{x,p}) at x != 0,"
    )
    lines.append(
        "     but differ at x=0, showing the limit of reconstruction from Bernoulli quantiles."
    )
    lines.append(
        "     (The value at x=0 is the 'boundary' of the identifiability region.)"
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    lines = []
    lines.append("=" * 72)
    lines.append("EXPERIMENT 3 — Identifiability and Reconstruction of Lambda")
    lines.append("=" * 72)

    # Lambda with finite N0
    lam_with_n0 = PiecewiseConstantLambda(
        breakpoints=[Fraction(0)],
        bp_values=[Fraction(0)],
        interval_values=[Fraction(1, 2), Fraction(0)],
        left_ext=Fraction(1, 2),
        right_ext=Fraction(0),
    )

    # Lambda without hitting 0 (N0 = +inf)
    lam_no_n0 = PiecewiseConstantLambda(
        breakpoints=[Fraction(0)],
        bp_values=[Fraction(7, 10)],
        interval_values=[Fraction(3, 10), Fraction(7, 10)],
        left_ext=Fraction(3, 10),
        right_ext=Fraction(7, 10),
    )

    # Decreasing Lambda with N0 = 2
    lam_dec = PiecewiseConstantLambda(
        breakpoints=[Fraction(0), Fraction(1), Fraction(2)],
        bp_values=[Fraction(3, 4), Fraction(1, 2), Fraction(0)],
        interval_values=[Fraction(1), Fraction(3, 4), Fraction(1, 2), Fraction(0)],
        left_ext=Fraction(1),
        right_ext=Fraction(0),
    )

    test_lambdas = [
        (lam_with_n0, "zero->1/2 at 0 (N0=0)"),
        (lam_no_n0,   "step_up 0.3->0.7 (N0=inf)"),
        (lam_dec,     "decreasing 1->3/4->1/2->0 (N0=2)"),
    ]

    lines.append("\n[Lemma 3.2] N0 characterisation via Bernoulli quantiles\n")
    for lam, lname in test_lambdas:
        test_lemma_3_2(lines, lam, lname)
        lines.append("")

    lines.append("\n[Proposition 3.3] Left-quantile reconstruction of Lambda\n")
    for lam, lname in test_lambdas:
        test_proposition_3_3(lines, lam, lname)
        lines.append("")

    lines.append("\n[Proposition 3.5] Right-quantile reconstruction of Lambda\n")
    for lam, lname in test_lambdas:
        test_proposition_3_5(lines, lam, lname)
        lines.append("")

    test_example_3_4(lines)

    report = "\n".join(lines)
    print(report)
    with open(RESULTS_FILE, "w") as f:
        f.write(report + "\n")
    print(f"\nResults saved to {RESULTS_FILE}")


if __name__ == "__main__":
    main()
