"""Lambda function classes for Lambda-quantile computation.

A Lambda function serves as the threshold function in the definition:
  Q^-_Lambda(F) = inf{ x in R : F(x) >= Lambda(x) }
  Q^+_Lambda(F) = inf{ x in R : F(x) >  Lambda(x) }
"""

import math
import bisect
from abc import ABC, abstractmethod
from fractions import Fraction
from typing import List, Union

Number = Union[Fraction, float, int]


class LambdaFunction(ABC):
    """Abstract base class for Lambda threshold functions."""

    @abstractmethod
    def evaluate(self, x: Number) -> Number:
        """Return Lambda(x), the value at x."""

    @abstractmethod
    def right_limit(self, x: Number) -> Number:
        """Return lim_{y -> x+} Lambda(y), the right-hand limit at x."""

    @abstractmethod
    def left_limit(self, x: Number) -> Number:
        """Return lim_{y -> x-} Lambda(y), the left-hand limit at x."""

    @abstractmethod
    def left_extension(self) -> Number:
        """Return lim_{x -> -inf} Lambda(x)."""

    @abstractmethod
    def right_extension(self) -> Number:
        """Return lim_{x -> +inf} Lambda(x)."""

    @abstractmethod
    def breakpoints(self) -> List[Fraction]:
        """Return sorted list of x-values where Lambda may be discontinuous or change character."""

    def validate(self) -> bool:
        """Validate structural consistency. Raises AssertionError on failure."""
        return True


class PiecewiseConstantLambda(LambdaFunction):
    """Piecewise constant Lambda function with possible jumps at breakpoints.

    Structure:
      - On (-inf, bp[0]):          constant = interval_values[0]
      - At bp[i]:                  value    = bp_values[i]
      - On (bp[i], bp[i+1]):       constant = interval_values[i+1]
      - On (bp[-1], +inf):         constant = interval_values[-1]

    Parameters
    ----------
    breakpoints : list
        Sorted list of x-values x_0 < x_1 < ... < x_{n-1}.
    bp_values : list
        Values AT each breakpoint: bp_values[i] = Lambda(x_i).
    interval_values : list
        Values on each open interval; len == len(breakpoints) + 1.
        interval_values[0]   for (-inf, x_0)
        interval_values[k]   for (x_{k-1}, x_k)
        interval_values[-1]  for (x_{n-1}, +inf)
    left_ext : Number
        Limit as x -> -inf (should equal interval_values[0]).
    right_ext : Number
        Limit as x -> +inf (should equal interval_values[-1]).
    """

    def __init__(
        self,
        breakpoints: list,
        bp_values: list,
        interval_values: list,
        left_ext: Number,
        right_ext: Number,
    ) -> None:
        self._breakpoints = [Fraction(b) for b in breakpoints]
        self._bp_values = [Fraction(v) for v in bp_values]
        self._interval_values = [Fraction(v) for v in interval_values]
        self._left_ext = Fraction(left_ext)
        self._right_ext = Fraction(right_ext)

    def evaluate(self, x: Number) -> Fraction:
        x = Fraction(x)
        idx = bisect.bisect_left(self._breakpoints, x)
        if idx < len(self._breakpoints) and self._breakpoints[idx] == x:
            return self._bp_values[idx]
        # x is in the open interval indexed by idx (number of breakpoints strictly < x)
        return self._interval_values[idx]

    def right_limit(self, x: Number) -> Fraction:
        """lim_{y -> x+} Lambda(y): interval value for the interval immediately right of x."""
        x = Fraction(x)
        # bisect_right gives number of breakpoints <= x, which indexes the interval to the right
        k = bisect.bisect_right(self._breakpoints, x)
        return self._interval_values[k]

    def left_limit(self, x: Number) -> Fraction:
        """lim_{y -> x-} Lambda(y): interval value for the interval immediately left of x."""
        x = Fraction(x)
        # bisect_left gives number of breakpoints < x, which indexes the interval to the left
        k = bisect.bisect_left(self._breakpoints, x)
        return self._interval_values[k]

    def left_extension(self) -> Fraction:
        return self._left_ext

    def right_extension(self) -> Fraction:
        return self._right_ext

    def breakpoints(self) -> List[Fraction]:
        return list(self._breakpoints)

    def validate(self) -> bool:
        n = len(self._breakpoints)
        assert len(self._bp_values) == n, "bp_values length mismatch"
        assert len(self._interval_values) == n + 1, "interval_values length must be len(breakpoints)+1"
        for i in range(n - 1):
            assert self._breakpoints[i] < self._breakpoints[i + 1], "breakpoints must be strictly increasing"
        assert self._interval_values[0] == self._left_ext, "left_ext must equal interval_values[0]"
        assert self._interval_values[-1] == self._right_ext, "right_ext must equal interval_values[-1]"
        return True


class PiecewiseLinearLambda(LambdaFunction):
    """Piecewise linear Lambda function with possible jumps at breakpoints.

    Structure:
      - On (-inf, bp[0]):          constant = left_ext
      - At bp[i]:                  value    = bp_values[i]
      - On (bp[i], bp[i+1]):       linear from interval_values[i+1][0] to interval_values[i+1][1]
      - On (bp[-1], +inf):         constant = right_ext

    Each entry of interval_values is a pair (v_left, v_right) giving the left and right
    limits of the linear segment on that open interval.  For the semi-infinite intervals
    (index 0 and index n), supply a scalar or a 2-tuple with equal components.

    Parameters
    ----------
    breakpoints : list
        Sorted list of x-values.
    bp_values : list
        Values AT each breakpoint.
    interval_values : list of (Number, Number) or Number
        For finite interval (bp[k-1], bp[k]): pair (left_val, right_val).
        For semi-infinite intervals: scalar (constant).
    left_ext : Number
        Constant value on (-inf, bp[0]).
    right_ext : Number
        Constant value on (bp[-1], +inf).
    """

    def __init__(
        self,
        breakpoints: list,
        bp_values: list,
        interval_values: list,
        left_ext: Number,
        right_ext: Number,
    ) -> None:
        self._breakpoints = [Fraction(b) for b in breakpoints]
        self._bp_values = [Fraction(v) for v in bp_values]
        self._left_ext = Fraction(left_ext)
        self._right_ext = Fraction(right_ext)
        # Normalise interval_values to list of (Fraction, Fraction) pairs
        normalised = []
        for iv in interval_values:
            if isinstance(iv, (list, tuple)) and len(iv) == 2:
                normalised.append((Fraction(iv[0]), Fraction(iv[1])))
            else:
                v = Fraction(iv)
                normalised.append((v, v))
        self._interval_values = normalised

    def _eval_interval(self, k: int, x: Fraction) -> Fraction:
        """Evaluate linear function on interval k at point x (k in 1..n-1 are finite)."""
        if k == 0:
            return self._left_ext
        if k == len(self._breakpoints):
            return self._right_ext
        bp_l = self._breakpoints[k - 1]
        bp_r = self._breakpoints[k]
        v_l, v_r = self._interval_values[k]
        t = (x - bp_l) / (bp_r - bp_l)
        return v_l + t * (v_r - v_l)

    def evaluate(self, x: Number) -> Fraction:
        x = Fraction(x)
        idx = bisect.bisect_left(self._breakpoints, x)
        if idx < len(self._breakpoints) and self._breakpoints[idx] == x:
            return self._bp_values[idx]
        return self._eval_interval(idx, x)

    def right_limit(self, x: Number) -> Fraction:
        """lim_{y->x+} Lambda(y). At a breakpoint, returns the left limit of the next interval."""
        x = Fraction(x)
        idx = bisect.bisect_left(self._breakpoints, x)
        at_breakpoint = idx < len(self._breakpoints) and self._breakpoints[idx] == x
        if at_breakpoint:
            k = idx + 1  # interval immediately to the right of bp[idx]
            if k == len(self._breakpoints):
                return self._right_ext
            return self._interval_values[k][0]
        # Inside an open interval: function is continuous there
        return self._eval_interval(idx, x)

    def left_limit(self, x: Number) -> Fraction:
        """lim_{y->x-} Lambda(y). At a breakpoint, returns the right limit of the previous interval."""
        x = Fraction(x)
        idx = bisect.bisect_left(self._breakpoints, x)
        at_breakpoint = idx < len(self._breakpoints) and self._breakpoints[idx] == x
        if at_breakpoint:
            k = idx  # interval immediately to the left of bp[idx]
            if k == 0:
                return self._left_ext
            return self._interval_values[k][1]
        return self._eval_interval(idx, x)

    def left_extension(self) -> Fraction:
        return self._left_ext

    def right_extension(self) -> Fraction:
        return self._right_ext

    def breakpoints(self) -> List[Fraction]:
        return list(self._breakpoints)

    def validate(self) -> bool:
        n = len(self._breakpoints)
        assert len(self._bp_values) == n, "bp_values length mismatch"
        assert len(self._interval_values) == n + 1, "interval_values length must be len(breakpoints)+1"
        for i in range(n - 1):
            assert self._breakpoints[i] < self._breakpoints[i + 1], "breakpoints must be strictly increasing"
        return True


class ConstantLambda(LambdaFunction):
    """Constant Lambda function: Lambda(x) = alpha for all x in R.

    Parameters
    ----------
    alpha : Number
        The constant threshold value (stored as Fraction).
    """

    def __init__(self, alpha: Number) -> None:
        self.alpha = Fraction(alpha)

    def evaluate(self, x: Number) -> Fraction:
        return self.alpha

    def right_limit(self, x: Number) -> Fraction:
        return self.alpha

    def left_limit(self, x: Number) -> Fraction:
        return self.alpha

    def left_extension(self) -> Fraction:
        return self.alpha

    def right_extension(self) -> Fraction:
        return self.alpha

    def breakpoints(self) -> List[Fraction]:
        return []

    def validate(self) -> bool:
        assert Fraction(0) <= self.alpha <= Fraction(1), "alpha must be in [0,1]"
        return True


class SinusoidalLambda(LambdaFunction):
    """Sinusoidal Lambda function: Lambda(x) = 0.5 + (1/3)*sin(2*pi*x).

    Values are real-valued (float); exact Fraction representation is not possible for
    transcendental outputs.  The function is continuous everywhere with no breakpoints.
    """

    _HALF = Fraction(1, 2)
    _THIRD = Fraction(1, 3)

    def _sin_val(self, x: Number) -> float:
        return 0.5 + (1.0 / 3.0) * math.sin(2.0 * math.pi * float(x))

    def evaluate(self, x: Number) -> float:
        return self._sin_val(x)

    def right_limit(self, x: Number) -> float:
        return self._sin_val(x)

    def left_limit(self, x: Number) -> float:
        return self._sin_val(x)

    def left_extension(self) -> float:
        """Limit does not exist (oscillates); returns the long-run average 0.5."""
        return 0.5

    def right_extension(self) -> float:
        """Limit does not exist (oscillates); returns the long-run average 0.5."""
        return 0.5

    def breakpoints(self) -> List[Fraction]:
        """No discontinuities; returns empty list."""
        return []

    def validate(self) -> bool:
        return True
