"""exp_6_convex_level_sets.py — Convex Level Sets under Mixtures for Left and
Right Lambda-Quantiles

Tests:
  CxLS checker — for pairs (F,G) with the same Q^pm_Lambda value, verify the
                  mixture preserves that value.
  Proposition 6.1 — right-lsc Lambda satisfying CxLS passes the check
  Theorem 6.4     — Q^- CxLS iff Lambda(x) <= Lambda(x+) for all x not in D
  Proposition 6.5 — Q^+ CxLS iff Lambda(x) < Lambda(x+) for all x not in D
  Counterexamples — failure when conditions violated
"""

import math
import os
import sys
from fractions import Fraction

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.lambda_function import ConstantLambda, PiecewiseConstantLambda
from src.cdf import DiracCDF, ShiftedBernoulliCDF, UniformCDF, DiscreteCDF, MixtureCDF
from src.quantiles import compute_left_quantile, compute_right_quantile
from src.properties import is_right_lsc

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
RESULTS_FILE = os.path.join(RESULTS_DIR, "exp_6_results.txt")

MIX_WEIGHTS = [Fraction(1, 3), Fraction(1, 2), Fraction(2, 3)]


def _fmt(v):
    if math.isinf(v):
        return "+inf" if v > 0 else "-inf"
    return str(Fraction(v))


def _eq(a, b):
    if math.isinf(a) and math.isinf(b):
        return (a > 0) == (b > 0)
    if math.isinf(a) or math.isinf(b):
        return False
    return Fraction(a) == Fraction(b)


# ---------------------------------------------------------------------------
# D: set of breakpoints where Lambda is locally right-decreasing
# ---------------------------------------------------------------------------

def compute_D(Lambda):
    """Return breakpoints x where Lambda.right_limit(x) < Lambda.evaluate(x)."""
    D = []
    for bp in Lambda.breakpoints():
        if Lambda.right_limit(bp) < Lambda.evaluate(bp):
            D.append(Fraction(bp))
    return D


# ---------------------------------------------------------------------------
# CxLS checker
# ---------------------------------------------------------------------------

def check_cxls_left(Lambda, F, G, c, weights=None):
    """Check Q^-_Lambda(t*F + (1-t)*G) == c for each t in weights, given Q^-(F)=Q^-(G)=c."""
    if weights is None:
        weights = MIX_WEIGHTS
    results = []
    for t in weights:
        H = MixtureCDF(F, G, t)
        q = compute_left_quantile(H, Lambda)
        ok = _eq(q, c)
        results.append((t, q, ok))
    return results


def check_cxls_right(Lambda, F, G, c, weights=None):
    """Check Q^+_Lambda(t*F + (1-t)*G) == c for each t in weights."""
    if weights is None:
        weights = MIX_WEIGHTS
    results = []
    for t in weights:
        H = MixtureCDF(F, G, t)
        q = compute_right_quantile(H, Lambda)
        ok = _eq(q, c)
        results.append((t, q, ok))
    return results


# ---------------------------------------------------------------------------
# Condition checks for CxLS
# ---------------------------------------------------------------------------

def check_cxls_condition_left(Lambda):
    """Theorem 6.4: Lambda(x) <= Lambda(x+) for all x not in D."""
    D = compute_D(Lambda)
    for bp in Lambda.breakpoints():
        bp_f = Fraction(bp)
        if bp_f in D:
            continue
        if Lambda.evaluate(bp_f) > Lambda.right_limit(bp_f):
            return False
    return True


def check_cxls_condition_right(Lambda):
    """Prop 6.5: Lambda(x) < Lambda(x+) for all x not in D (strict)."""
    D = compute_D(Lambda)
    for bp in Lambda.breakpoints():
        bp_f = Fraction(bp)
        if bp_f in D:
            continue
        if Lambda.evaluate(bp_f) >= Lambda.right_limit(bp_f):
            return False
    return True


# ---------------------------------------------------------------------------
# Main test routine
# ---------------------------------------------------------------------------

def test_cxls_pair(lines, label, Lambda, F, G, c_left, c_right):
    """Test CxLS for a given pair (F, G) with quantiles c_left and c_right."""
    lines.append(f"  {label}")
    lines.append(f"    Q^-(F)={_fmt(c_left)}, Q^+(F)={_fmt(compute_right_quantile(F, Lambda))}")
    lines.append(f"    Q^-(G)={_fmt(compute_left_quantile(G, Lambda))}, Q^+(G)={_fmt(compute_right_quantile(G, Lambda))}")

    res_left  = check_cxls_left(Lambda, F, G, c_left)
    res_right = check_cxls_right(Lambda, F, G, c_right)

    left_ok  = all(ok for _, _, ok in res_left)
    right_ok = all(ok for _, _, ok in res_right)

    for t, q, ok in res_left:
        lines.append(f"    Q^-(t={t}*F+(1-t)*G)={_fmt(q)}  CxLS_left={'✓' if ok else '✗'}")
    for t, q, ok in res_right:
        lines.append(f"    Q^+(t={t}*F+(1-t)*G)={_fmt(q)}  CxLS_right={'✓' if ok else '✗'}")

    cond_l = check_cxls_condition_left(Lambda)
    cond_r = check_cxls_condition_right(Lambda)
    D = compute_D(Lambda)
    lines.append(f"    D={[str(d) for d in D]}, CxLS_cond_left={cond_l}, CxLS_cond_right={cond_r}")
    lines.append(f"    => CxLS_Q^- holds: {left_ok},  CxLS_Q^+ holds: {right_ok}")
    lines.append("")


def main():
    lines = []
    lines.append("=" * 72)
    lines.append("EXPERIMENT 6 — Convex Level Sets under Mixtures")
    lines.append("=" * 72)

    # ==================================================================
    # Lambda 1: Constant (trivially satisfies all CxLS conditions)
    # ==================================================================
    lam_const = ConstantLambda(Fraction(1, 2))
    F1 = UniformCDF(Fraction(0), Fraction(1))      # Q^- = 1/2
    G1 = DiracCDF(Fraction(1, 2))                  # Q^- = 1/2
    c1_left  = compute_left_quantile(F1, lam_const)
    c1_right = compute_right_quantile(F1, lam_const)

    lines.append("\n[Lambda = constant 1/2]  (no breakpoints, trivially CxLS)\n")
    test_cxls_pair(lines, "F=Uniform(0,1), G=DiracCDF(1/2)", lam_const, F1, G1,
                   c1_left, c1_right)

    # ==================================================================
    # Lambda 2: Monotone decreasing step (right-lsc, CxLS condition satisfied for Q^-)
    # ==================================================================
    lam_dec = PiecewiseConstantLambda(
        breakpoints=[Fraction(0)],
        bp_values=[Fraction(3, 10)],
        interval_values=[Fraction(7, 10), Fraction(3, 10)],
        left_ext=Fraction(7, 10),
        right_ext=Fraction(3, 10),
    )
    # Q^-_lam_dec(DiracCDF(0)) = 0  (F(0)=1 >= 3/10)
    # Q^-_lam_dec(DiracCDF(-1)) = -1 (F(-1)=1 >= 7/10)
    F2 = DiracCDF(Fraction(0))
    G2 = DiracCDF(Fraction(0))   # trivially same quantile
    c2_left  = compute_left_quantile(F2, lam_dec)
    c2_right = compute_right_quantile(F2, lam_dec)

    lines.append("\n[Lambda = step-down 0.7->0.3]  (right-lsc, CxLS expected)\n")
    test_cxls_pair(lines, "F=DiracCDF(0), G=DiracCDF(0)", lam_dec, F2, G2, c2_left, c2_right)

    # ==================================================================
    # Lambda 3: Upward step (right-lsc, satisfies CxLS_Q^- but NOT CxLS_Q^+ strictly)
    # Lambda(x) = 1/4 for x < 0, 3/4 for x >= 0
    # ==================================================================
    lam_up = PiecewiseConstantLambda(
        breakpoints=[Fraction(0)],
        bp_values=[Fraction(3, 4)],
        interval_values=[Fraction(1, 4), Fraction(3, 4)],
        left_ext=Fraction(1, 4),
        right_ext=Fraction(3, 4),
    )
    D_up = compute_D(lam_up)
    cond_l_up = check_cxls_condition_left(lam_up)
    cond_r_up = check_cxls_condition_right(lam_up)
    lines.append("\n[Lambda = step-up 1/4 -> 3/4 at 0]  (right-lsc)\n")
    lines.append(f"  D={D_up}, CxLS_cond_left={cond_l_up}, CxLS_cond_right={cond_r_up}")
    lines.append(f"  is_right_lsc={is_right_lsc(lam_up)}")

    # Two CDFs with Q^- = 0 under lam_up
    # DiracCDF(0): F(0)=1 >= 3/4; for x<0 F(x)=0 < 1/4. Q^- = 0.
    # ShiftedBernoulliCDF(0, 1/2): F(0)=1/2 < 3/4. F(x)=1/2 for x in [0,1). Fails.
    # Need F(0) >= 3/4.
    F3 = DiracCDF(Fraction(0))
    # DiscreteCDF with atom at 0 (prob=3/4) and at 1 (prob=1/4): F(0)=3/4 >= 3/4.
    G3 = DiscreteCDF([Fraction(0), Fraction(1)], [Fraction(3, 4), Fraction(1, 4)])
    c3_left  = compute_left_quantile(F3, lam_up)
    c3_right = compute_right_quantile(F3, lam_up)
    qm_G3 = compute_left_quantile(G3, lam_up)
    qp_G3 = compute_right_quantile(G3, lam_up)
    lines.append(
        f"  F=DiracCDF(0): Q^-={_fmt(c3_left)}, Q^+={_fmt(c3_right)}"
    )
    lines.append(
        f"  G=Discrete(0:3/4, 1:1/4): Q^-={_fmt(qm_G3)}, Q^+={_fmt(qp_G3)}"
    )
    if _eq(c3_left, qm_G3):
        test_cxls_pair(lines, "F=DiracCDF(0), G=Discrete(0:3/4,1:1/4)", lam_up, F3, G3,
                       c3_left, c3_right)
    else:
        lines.append(f"  (Q^- values differ: {_fmt(c3_left)} vs {_fmt(qm_G3)}; skipping CxLS test)\n")

    # ==================================================================
    # Lambda 4: Non-monotone with upward jump NOT in D
    # Lambda(x) = 1/2 for x < 0, 3/4 for x >= 0
    # D = {} (right-lsc: Lambda(0)=3/4=Lambda(0+)=3/4, no drop to right)
    # CxLS_cond_left: Lambda(0) <= Lambda(0+) = 3/4 <= 3/4 OK
    # CxLS_cond_right: Lambda(0) < Lambda(0+) = 3/4 < 3/4? NO. Strict fails.
    # ==================================================================
    lam_mid_up = PiecewiseConstantLambda(
        breakpoints=[Fraction(0)],
        bp_values=[Fraction(3, 4)],
        interval_values=[Fraction(1, 2), Fraction(3, 4)],
        left_ext=Fraction(1, 2),
        right_ext=Fraction(3, 4),
    )
    D_mu = compute_D(lam_mid_up)
    cond_l_mu = check_cxls_condition_left(lam_mid_up)
    cond_r_mu = check_cxls_condition_right(lam_mid_up)
    lines.append("\n[Lambda = 1/2 -> 3/4 at 0]  (right-lsc, non-monotone)\n")
    lines.append(f"  D={D_mu}, CxLS_cond_left={cond_l_mu}, CxLS_cond_right={cond_r_mu}")

    # For CxLS_right counterexample: find F, G with same Q^+
    # Q^+_lam_mid_up(F): inf{x: F(x) > Lambda(x)}
    # For UniformCDF(0,1):
    #   x < 0: F(x)=0 < 1/2. Fails.
    #   x=0: F(0)=0 < 3/4. Fails.
    #   x in (0,1): F(x)=x, Lambda=3/4. x > 3/4 iff x > 3/4. Q^+ = 3/4.
    F4 = UniformCDF(Fraction(0), Fraction(1))
    qp_F4 = compute_right_quantile(F4, lam_mid_up)
    # DiracCDF(3/4): F(3/4)=1 > 3/4. For x<3/4: F=0.
    # At x=3/4: DiracCDF evaluates to 1 > 3/4. Q^+ = 3/4.
    G4 = DiracCDF(Fraction(3, 4))
    qp_G4 = compute_right_quantile(G4, lam_mid_up)
    qm_F4 = compute_left_quantile(F4, lam_mid_up)
    qm_G4 = compute_left_quantile(G4, lam_mid_up)
    lines.append(
        f"  F=Uniform(0,1): Q^-={_fmt(qm_F4)}, Q^+={_fmt(qp_F4)}"
    )
    lines.append(
        f"  G=DiracCDF(3/4): Q^-={_fmt(qm_G4)}, Q^+={_fmt(qp_G4)}"
    )
    if _eq(qp_F4, qp_G4):
        res = check_cxls_right(lam_mid_up, F4, G4, qp_F4)
        all_ok = all(ok for _, _, ok in res)
        for t, q, ok in res:
            lines.append(f"  Q^+(t={t}*F+(1-t)*G)={_fmt(q)}  CxLS_right={'✓' if ok else '✗'}")
        lines.append(f"  => CxLS_Q^+ holds: {all_ok}  (expected: {cond_r_mu})")
    else:
        lines.append(f"  (Q^+ values differ: {_fmt(qp_F4)} vs {_fmt(qp_G4)}; skipping)\n")

    # ==================================================================
    # Lambda 5: non-right-lsc — CxLS condition may fail
    # Lambda(x) = 3/4 for x <= 0, 1/4 for x > 0  (drops at 0)
    # D = {0}  (Lambda.right_limit(0)=1/4 < Lambda(0)=3/4)
    # CxLS_cond_left: 0 in D so condition vacuously holds.
    # CxLS_cond_right: 0 in D so condition vacuously holds.
    # ==================================================================
    lam_drop = PiecewiseConstantLambda(
        breakpoints=[Fraction(0)],
        bp_values=[Fraction(3, 4)],
        interval_values=[Fraction(3, 4), Fraction(1, 4)],
        left_ext=Fraction(3, 4),
        right_ext=Fraction(1, 4),
    )
    D_drop = compute_D(lam_drop)
    cond_l_drop = check_cxls_condition_left(lam_drop)
    cond_r_drop = check_cxls_condition_right(lam_drop)
    lines.append("\n[Lambda = 3/4 dropping to 1/4 at 0]  (non-right-lsc)\n")
    lines.append(f"  is_right_lsc={is_right_lsc(lam_drop)}")
    lines.append(f"  D={D_drop}, CxLS_cond_left={cond_l_drop}, CxLS_cond_right={cond_r_drop}")

    # Q^- test: need two CDFs with same Q^- under lam_drop
    # For x<0: Lambda=3/4. For x=0: Lambda=3/4. For x>0: Lambda=1/4.
    # ShiftedBernoulliCDF(0,1/2): F(0)=1/2 < 3/4 fails. (0,1): F=1/2 >= 1/4. Q^- = 0.
    F5 = ShiftedBernoulliCDF(Fraction(0), Fraction(1, 2))
    # UniformCDF(0,2): F(0)=0 < 3/4 fails. F(x)=x/2 for x in (0,2). x/2>=1/4 iff x>=1/2. Q^-=1/2.
    # Hmm not the same as F5.
    # DiracCDF(1): F(0)=0 < 3/4. F(1)=1 >= 1/4. Actually F(x)=0 for x<1, F(1)=1. Q^- needs first crossing.
    # merged bps include 0. At 0: F(0)=0 < 3/4. Right of 0: F.right_limit(0)=0 < 1/4. No.
    # At 1: F(1) = 1 >= 1/4. Q^- = 1.
    G5 = DiracCDF(Fraction(1))
    qm_F5 = compute_left_quantile(F5, lam_drop)
    qm_G5 = compute_left_quantile(G5, lam_drop)
    qp_F5 = compute_right_quantile(F5, lam_drop)
    qp_G5 = compute_right_quantile(G5, lam_drop)
    lines.append(
        f"  F=ShiftedBernoulli(0,1/2): Q^-={_fmt(qm_F5)}, Q^+={_fmt(qp_F5)}"
    )
    lines.append(
        f"  G=DiracCDF(1): Q^-={_fmt(qm_G5)}, Q^+={_fmt(qp_G5)}"
    )
    if _eq(qm_F5, qm_G5):
        res_l = check_cxls_left(lam_drop, F5, G5, qm_F5)
        all_ok = all(ok for _, _, ok in res_l)
        for t, q, ok in res_l:
            lines.append(f"  Q^-(t={t}*F+(1-t)*G)={_fmt(q)}  CxLS_left={'✓' if ok else '✗'}")
        lines.append(f"  => CxLS_Q^- holds: {all_ok}")
    else:
        lines.append(f"  Q^- values differ ({_fmt(qm_F5)} vs {_fmt(qm_G5)}); using different G.")
        # Find a G that gives the same Q^-
        G5b = ShiftedBernoulliCDF(Fraction(0), Fraction(3, 4))
        qm_G5b = compute_left_quantile(G5b, lam_drop)
        qp_G5b = compute_right_quantile(G5b, lam_drop)
        lines.append(
            f"  G=ShiftedBernoulli(0,3/4): Q^-={_fmt(qm_G5b)}, Q^+={_fmt(qp_G5b)}"
        )
        if _eq(qm_F5, qm_G5b):
            res_l = check_cxls_left(lam_drop, F5, G5b, qm_F5)
            all_ok = all(ok for _, _, ok in res_l)
            for t, q, ok in res_l:
                lines.append(f"  Q^-(t={t}*F+(1-t)*G)={_fmt(q)}  CxLS_left={'✓' if ok else '✗'}")
            lines.append(f"  => CxLS_Q^- holds: {all_ok}")

    lines.append("")
    lines.append("[Summary] D and CxLS condition flags for all tested Lambdas")
    lambdas_summary = [
        ("constant_1/2",       lam_const),
        ("step_down 0.7->0.3", lam_dec),
        ("step_up 1/4->3/4",   lam_up),
        ("step_up 1/2->3/4",   lam_mid_up),
        ("drop 3/4->1/4",      lam_drop),
    ]
    hdr = f"  {'Lambda':25s}  {'rlsc':>6}  {'D':>20}  {'CxLS_Q-_cond':>14}  {'CxLS_Q+_cond':>14}"
    lines.append(hdr)
    lines.append("  " + "-" * (len(hdr) - 2))
    for lname, lam in lambdas_summary:
        rlsc = is_right_lsc(lam)
        D    = compute_D(lam)
        cl   = check_cxls_condition_left(lam)
        cr   = check_cxls_condition_right(lam)
        lines.append(
            f"  {lname:25s}  {str(rlsc):>6}  {str([str(d) for d in D]):>20}  {str(cl):>14}  {str(cr):>14}"
        )

    report = "\n".join(lines)
    print(report)
    with open(RESULTS_FILE, "w") as f:
        f.write(report + "\n")
    print(f"\nResults saved to {RESULTS_FILE}")


if __name__ == "__main__":
    main()
