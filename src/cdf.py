"""Cumulative distribution function (CDF) classes.

All CDF classes represent right-continuous, non-decreasing functions
F: R -> [0, 1] with F(-inf) = 0 and F(+inf) = 1.

Breakpoints/parameters are stored as fractions.Fraction for exact arithmetic.
"""

import math
import bisect
from abc import ABC, abstractmethod
from fractions import Fraction
from typing import List, Union

Number = Union[Fraction, float, int]


class CDF(ABC):
    """Abstract base class for cumulative distribution functions."""

    @abstractmethod
    def evaluate(self, x: Number) -> Number:
        """Return F(x) = P(X <= x)."""

    @abstractmethod
    def right_limit(self, x: Number) -> Number:
        """Return lim_{y -> x+} F(y) = F(x) for right-continuous CDFs."""

    @abstractmethod
    def left_limit(self, x: Number) -> Number:
        """Return lim_{y -> x-} F(y) = P(X < x)."""

    @abstractmethod
    def breakpoints(self) -> List[Fraction]:
        """Return sorted list of x-values where F has a jump or kink."""

    def validate(self) -> bool:
        """Validate structural consistency. Raises AssertionError on failure."""
        return True


class DiracCDF(CDF):
    """CDF of a point mass (Dirac delta) at c.

    F_c(x) = 0  for x < c
    F_c(x) = 1  for x >= c

    Parameters
    ----------
    c : Number
        Location of the point mass (stored as Fraction).
    """

    def __init__(self, c: Number) -> None:
        self.c = Fraction(c)

    def evaluate(self, x: Number) -> Fraction:
        return Fraction(1) if Fraction(x) >= self.c else Fraction(0)

    def right_limit(self, x: Number) -> Fraction:
        """Right-continuous, so equals evaluate(x)."""
        return self.evaluate(x)

    def left_limit(self, x: Number) -> Fraction:
        """P(X < x): 0 if x <= c, else 1."""
        return Fraction(1) if Fraction(x) > self.c else Fraction(0)

    def breakpoints(self) -> List[Fraction]:
        return [self.c]

    def validate(self) -> bool:
        return True


class ShiftedBernoulliCDF(CDF):
    """CDF of a Bernoulli-type distribution supported on {x0, x0+1}.

    B_{x0,p}(t) = 0          for t < x0
    B_{x0,p}(t) = 1 - p      for x0 <= t < x0 + 1
    B_{x0,p}(t) = 1           for t >= x0 + 1

    This represents P(X = x0) = 1-p and P(X = x0+1) = p.

    Parameters
    ----------
    x0 : Number
        Left atom location (stored as Fraction).
    p : Number
        Probability at x0+1, so P(X = x0) = 1-p (stored as Fraction).
    """

    def __init__(self, x0: Number, p: Number) -> None:
        self.x0 = Fraction(x0)
        self.p = Fraction(p)
        self._x1 = self.x0 + Fraction(1)
        self._one_minus_p = Fraction(1) - self.p

    def evaluate(self, x: Number) -> Fraction:
        x = Fraction(x)
        if x < self.x0:
            return Fraction(0)
        if x < self._x1:
            return self._one_minus_p
        return Fraction(1)

    def right_limit(self, x: Number) -> Fraction:
        return self.evaluate(x)

    def left_limit(self, x: Number) -> Fraction:
        x = Fraction(x)
        if x <= self.x0:
            return Fraction(0)
        if x <= self._x1:
            return self._one_minus_p
        return Fraction(1)

    def breakpoints(self) -> List[Fraction]:
        return [self.x0, self._x1]

    def validate(self) -> bool:
        assert Fraction(0) <= self.p <= Fraction(1), "p must be in [0, 1]"
        return True


class UniformCDF(CDF):
    """CDF of the uniform distribution on [a, b].

    F(x) = 0           for x < a
    F(x) = (x-a)/(b-a) for a <= x <= b
    F(x) = 1           for x > b

    Parameters
    ----------
    a : Number
        Left endpoint (stored as Fraction).
    b : Number
        Right endpoint (stored as Fraction), must satisfy b > a.
    """

    def __init__(self, a: Number, b: Number) -> None:
        self.a = Fraction(a)
        self.b = Fraction(b)
        self._width = self.b - self.a

    def evaluate(self, x: Number) -> Fraction:
        x = Fraction(x)
        if x < self.a:
            return Fraction(0)
        if x > self.b:
            return Fraction(1)
        return (x - self.a) / self._width

    def right_limit(self, x: Number) -> Fraction:
        """Right-continuous on the interior; same as evaluate for continuous CDFs."""
        return self.evaluate(x)

    def left_limit(self, x: Number) -> Fraction:
        """Equals evaluate(x) since F is continuous everywhere."""
        return self.evaluate(x)

    def breakpoints(self) -> List[Fraction]:
        """Kink points at a and b where the CDF transitions to/from linearity."""
        return [self.a, self.b]

    def validate(self) -> bool:
        assert self.b > self.a, "b must be strictly greater than a"
        return True


class DiscreteCDF(CDF):
    """CDF of a discrete distribution with finitely many atoms.

    F(x) = sum of probs[i] for all atoms[i] <= x.

    Parameters
    ----------
    atoms : list
        Sorted list of support points (stored as Fraction).
    probs : list
        Probability masses at each atom; must sum to 1 (stored as Fraction).
    """

    def __init__(self, atoms: list, probs: list) -> None:
        pairs = sorted(zip(atoms, probs), key=lambda t: Fraction(t[0]))
        self._atoms = [Fraction(a) for a, _ in pairs]
        self._probs = [Fraction(p) for _, p in pairs]
        # Precompute cumulative probabilities
        self._cumprobs: List[Fraction] = []
        running = Fraction(0)
        for p in self._probs:
            running += p
            self._cumprobs.append(running)

    def evaluate(self, x: Number) -> Fraction:
        """F(x) = P(X <= x)."""
        x = Fraction(x)
        idx = bisect.bisect_right(self._atoms, x) - 1
        if idx < 0:
            return Fraction(0)
        return self._cumprobs[idx]

    def right_limit(self, x: Number) -> Fraction:
        return self.evaluate(x)

    def left_limit(self, x: Number) -> Fraction:
        """P(X < x) = P(X <= x) - P(X = x)."""
        x = Fraction(x)
        idx = bisect.bisect_left(self._atoms, x) - 1
        if idx < 0:
            return Fraction(0)
        return self._cumprobs[idx]

    def breakpoints(self) -> List[Fraction]:
        return list(self._atoms)

    def validate(self) -> bool:
        assert len(self._atoms) == len(self._probs), "atoms and probs must have same length"
        for p in self._probs:
            assert p >= 0, "probabilities must be non-negative"
        total = sum(self._probs)
        assert total == Fraction(1), f"probabilities must sum to 1, got {total}"
        for i in range(len(self._atoms) - 1):
            assert self._atoms[i] < self._atoms[i + 1], "atoms must be strictly increasing"
        return True


class MixtureCDF(CDF):
    """Mixture CDF: H = lam * F + (1 - lam) * G.

    Parameters
    ----------
    F : CDF
        First component CDF.
    G : CDF
        Second component CDF.
    lam : Number
        Mixing weight in [0, 1] (stored as Fraction).
    """

    def __init__(self, F: CDF, G: CDF, lam: Number) -> None:
        self.F = F
        self.G = G
        self.lam = Fraction(lam)
        self._one_minus_lam = Fraction(1) - self.lam

    def evaluate(self, x: Number) -> Number:
        return self.lam * self.F.evaluate(x) + self._one_minus_lam * self.G.evaluate(x)

    def right_limit(self, x: Number) -> Number:
        return self.lam * self.F.right_limit(x) + self._one_minus_lam * self.G.right_limit(x)

    def left_limit(self, x: Number) -> Number:
        return self.lam * self.F.left_limit(x) + self._one_minus_lam * self.G.left_limit(x)

    def breakpoints(self) -> List[Fraction]:
        """Union of breakpoints of both component CDFs."""
        combined = sorted(set(self.F.breakpoints() + self.G.breakpoints()))
        return combined

    def validate(self) -> bool:
        assert Fraction(0) <= self.lam <= Fraction(1), "lam must be in [0, 1]"
        self.F.validate()
        self.G.validate()
        return True
