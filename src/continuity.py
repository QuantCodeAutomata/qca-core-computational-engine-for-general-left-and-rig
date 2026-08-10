"""Weak continuity checks for Lambda-quantile functionals.

Implements:
  - WeakConvergenceSequence: container for a sequence of CDFs converging weakly
    to a limit CDF, with verification utilities.
  - Weak USC / LSC checks for the right and left Lambda-quantile functionals.
  - Structural condition checks (Conditions 5.1, 5.2, 5.3 from the theory).
"""

import math
from fractions import Fraction
from typing import Dict, List, Optional, Union

from .cdf import CDF
from .lambda_function import LambdaFunction
from .quantiles import compute_left_quantile, compute_right_quantile

Number = Union[Fraction, float, int]


class WeakConvergenceSequence:
    """Container for a sequence of CDFs converging weakly to a limit CDF.

    Weak convergence F_n => F means F_n(x) -> F(x) at every continuity point
    x of F.

    Parameters
    ----------
    cdfs : list of CDF
        The sequence F_1, F_2, ..., F_n.
    limit : CDF
        The weak limit F.
    test_points : list of Number, optional
        Points at which to verify convergence.  If None, the method
        collect_test_points() is used.
    """

    def __init__(
        self,
        cdfs: List[CDF],
        limit: CDF,
        test_points: Optional[List[Number]] = None,
    ) -> None:
        self.cdfs = cdfs
        self.limit = limit
        self._test_points = test_points

    def collect_test_points(self) -> List[Fraction]:
        """Return candidate continuity points of the limit CDF."""
        bps = set(Fraction(b) for b in self.limit.breakpoints())
        pts = []
        eps = Fraction(1, 100)
        for bp in sorted(bps):
            pts.append(bp - eps)
            pts.append(bp + eps)
        if not pts:
            pts = [Fraction(-1), Fraction(0), Fraction(1)]
        return pts

    def _is_continuity_point(self, x: Fraction) -> bool:
        """Return True if x is a continuity point of the limit CDF."""
        return self.limit.left_limit(x) == self.limit.evaluate(x)

    def verify_convergence(self, tol: float = 1e-8) -> bool:
        """Check that F_n(x) -> F(x) at all continuity points in the test set.

        Parameters
        ----------
        tol : float
            Numerical tolerance for convergence (applied to float comparisons).

        Returns
        -------
        bool
        """
        pts = self._test_points if self._test_points is not None else self.collect_test_points()
        for x in pts:
            x_f = Fraction(x)
            if not self._is_continuity_point(x_f):
                continue
            limit_val = float(self.limit.evaluate(x_f))
            last_val = float(self.cdfs[-1].evaluate(x_f)) if self.cdfs else limit_val
            if abs(last_val - limit_val) > tol:
                return False
        return True

    def quantile_sequence_right(self, Lambda: LambdaFunction) -> List[Number]:
        """Compute Q^+_Lambda(F_n) for each F_n in the sequence."""
        return [compute_right_quantile(f, Lambda) for f in self.cdfs]

    def quantile_sequence_left(self, Lambda: LambdaFunction) -> List[Number]:
        """Compute Q^-_Lambda(F_n) for each F_n in the sequence."""
        return [compute_left_quantile(f, Lambda) for f in self.cdfs]


def check_weak_usc_right_quantile(
    Lambda: LambdaFunction,
    sequences: List[WeakConvergenceSequence],
) -> Dict:
    """Check weak upper semicontinuity of Q^+_Lambda.

    For each convergent sequence F_n => F, weak USC means:
      limsup_n Q^+_Lambda(F_n) <= Q^+_Lambda(F).

    Parameters
    ----------
    Lambda : LambdaFunction
    sequences : list of WeakConvergenceSequence

    Returns
    -------
    dict with keys:
      - 'holds': bool, True if USC holds for all tested sequences
      - 'sequence_results': list of dicts, one per sequence
    """
    results = []
    all_hold = True
    for seq in sequences:
        q_limit = compute_right_quantile(seq.limit, Lambda)
        q_seq = seq.quantile_sequence_right(Lambda)

        # limsup approximated by max of last few terms
        limsup = max(q_seq) if q_seq else -math.inf

        if math.isinf(limsup) and math.isinf(q_limit):
            holds = (limsup <= q_limit)
        elif math.isinf(limsup) or math.isinf(q_limit):
            holds = limsup <= q_limit
        else:
            holds = Fraction(limsup) <= Fraction(q_limit)

        if not holds:
            all_hold = False
        results.append({
            "holds": holds,
            "limsup_sequence": limsup,
            "limit_quantile": q_limit,
        })

    return {"holds": all_hold, "sequence_results": results}


def check_weak_lsc_left_quantile(
    Lambda: LambdaFunction,
    sequences: List[WeakConvergenceSequence],
) -> Dict:
    """Check weak lower semicontinuity of Q^-_Lambda.

    For each convergent sequence F_n => F, weak LSC means:
      liminf_n Q^-_Lambda(F_n) >= Q^-_Lambda(F).

    Parameters
    ----------
    Lambda : LambdaFunction
    sequences : list of WeakConvergenceSequence

    Returns
    -------
    dict with keys:
      - 'holds': bool
      - 'sequence_results': list of dicts
    """
    results = []
    all_hold = True
    for seq in sequences:
        q_limit = compute_left_quantile(seq.limit, Lambda)
        q_seq = seq.quantile_sequence_left(Lambda)

        liminf = min(q_seq) if q_seq else math.inf

        if math.isinf(liminf) and math.isinf(q_limit):
            holds = (liminf >= q_limit)
        elif math.isinf(liminf) or math.isinf(q_limit):
            holds = liminf >= q_limit
        else:
            holds = Fraction(liminf) >= Fraction(q_limit)

        if not holds:
            all_hold = False
        results.append({
            "holds": holds,
            "liminf_sequence": liminf,
            "limit_quantile": q_limit,
        })

    return {"holds": all_hold, "sequence_results": results}


# ---------------------------------------------------------------------------
# Structural conditions
# ---------------------------------------------------------------------------

def check_condition_5_1(Lambda: LambdaFunction) -> bool:
    """Check Condition 5.1: Lambda(x) >= liminf_{y->x+} Lambda(y) for all x.

    For piecewise-constant/linear Lambda this is: evaluate(bp) >= right_limit(bp)
    at every breakpoint (the value at each breakpoint is at least as large as
    the value on the interval immediately to its right).

    This is the opposite of right-lower-semicontinuity: Lambda may only jump
    *down* at breakpoints, never up.
    """
    for bp in Lambda.breakpoints():
        at_val = Lambda.evaluate(bp)
        right_val = Lambda.right_limit(bp)
        if at_val < right_val:
            return False
    return True


def check_condition_5_2(Lambda: LambdaFunction) -> bool:
    """Check Condition 5.2: there exists a such that Lambda = 1 on (-inf, a)
    and Lambda is strictly decreasing on [a, +inf).

    Detection strategy:
    - Find the largest x where Lambda is still 1 (the 'a').
    - Verify Lambda = 1 to the left and strictly decreasing to the right.
    """
    ONE = Fraction(1)
    ZERO = Fraction(0)
    bps = Lambda.breakpoints()

    # Check that right extension is 0 (Lambda eventually reaches 0)
    if Lambda.right_extension() != ZERO:
        return False

    if not bps:
        # Constant Lambda can only be 5.2 if it equals 1 everywhere, which
        # contradicts the strictly decreasing requirement.
        return False

    # Find transition point 'a': Lambda = 1 for x < a, then strictly decreasing
    # Check left extension
    if Lambda.left_extension() != ONE:
        return False

    # Walk through breakpoints to find 'a'
    found_a = False
    in_decreasing = False
    prev_val = ONE

    for bp in bps:
        at_val = Lambda.evaluate(bp)
        right_val = Lambda.right_limit(bp)

        if not in_decreasing:
            # Still looking for the start of the decreasing region
            left_iv = Lambda.left_limit(bp)
            if left_iv == ONE:
                # Haven't left the region Lambda=1 on the left
                if at_val < ONE:
                    # bp is 'a'
                    found_a = True
                    in_decreasing = True
                    if right_val >= at_val:
                        return False
                    prev_val = right_val
                else:
                    prev_val = right_val
                    if right_val < ONE:
                        in_decreasing = True
            else:
                in_decreasing = True
                if at_val >= prev_val:
                    return False
                prev_val = right_val
                if right_val >= at_val:
                    return False
        else:
            if at_val >= prev_val:
                return False
            if right_val >= at_val:
                return False
            prev_val = right_val

    return True


def check_condition_5_3(Lambda: LambdaFunction) -> bool:
    """Check Condition 5.3: Lambda strictly decreasing on (-inf, N_0) and = 0 on [N_0, +inf).

    N_0 = inf{ x : Lambda(x) = 0 }.
    """
    from .properties import compute_N0

    ZERO = Fraction(0)
    N0 = compute_N0(Lambda)

    # Check Lambda = 0 on [N0, +inf)
    if not math.isinf(N0):
        N0_f = Fraction(N0)
        if Lambda.evaluate(N0_f) != ZERO:
            return False
        if Lambda.right_extension() != ZERO:
            return False
        # Check all breakpoints >= N0 have value 0
        for bp in Lambda.breakpoints():
            if bp >= N0_f:
                if Lambda.evaluate(bp) != ZERO or Lambda.right_limit(bp) != ZERO:
                    return False

    # Check strict decrease on (-inf, N0)
    bps_below = [bp for bp in Lambda.breakpoints() if not math.isinf(N0) and bp < Fraction(N0)]
    if not bps_below:
        # Check left extension > 0 and that there's at least some structure
        left_ext = Lambda.left_extension()
        if left_ext == ZERO:
            return False
        return True

    prev_val = Lambda.left_limit(bps_below[0])
    for bp in bps_below:
        at_val = Lambda.evaluate(bp)
        right_val = Lambda.right_limit(bp)
        if at_val >= prev_val:
            return False
        if right_val >= at_val:
            return False
        prev_val = right_val

    return True
