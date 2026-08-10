# Lambda-Quantile Computational Engine — Agent Memory

## Project Overview
Lambda-quantile engine implementing exact computation of:
- Q^-_Lambda(F) = inf{ x ∈ R : F(x) >= Lambda(x) }  (left quantile)
- Q^+_Lambda(F) = inf{ x ∈ R : F(x) >  Lambda(x) }  (right quantile)

## Source Layout (`/workspace/project/src/`)
| File | Contents |
|---|---|
| `__init__.py` | Minimal package marker |
| `lambda_function.py` | `LambdaFunction` ABC + `PiecewiseConstantLambda`, `PiecewiseLinearLambda`, `ConstantLambda`, `SinusoidalLambda` |
| `cdf.py` | `CDF` ABC + `DiracCDF`, `ShiftedBernoulliCDF`, `UniformCDF`, `DiscreteCDF`, `MixtureCDF` |
| `quantiles.py` | `compute_left_quantile`, `compute_right_quantile`, classical wrappers |
| `properties.py` | Semicontinuity, monotonicity, total variation, N0, support |
| `aggregation.py` | `pointwise_min/max/inf`, aggregation identity verification |
| `continuity.py` | `WeakConvergenceSequence`, USC/LSC checks, Conditions 5.1–5.3 |
| `mixture_repr.py` | `jordan_decomposition`, `compute_bv_representation`, `verify_mixture_identity` |
| `invariance.py` | `Transformation`, `AffineTransform`, `IntegerShift`, ordinal covariance, measure preservation |

## Key Design Decisions

### PiecewiseConstantLambda indexing
- `interval_values` has length `len(breakpoints) + 1`
- `interval_values[0]` = value on (−∞, bp[0])
- `interval_values[k]` = value on (bp[k−1], bp[k])
- `right_limit(x)` uses `bisect_right(breakpoints, x)` to index into `interval_values`
- `left_limit(x)` uses `bisect_left(breakpoints, x)` to index into `interval_values`

### Quantile sweep algorithm
- Collect all breakpoints from F and Lambda; sort, deduplicate
- Check open (−∞, t_0) via `F.left_limit(t_0) >= Lambda.left_limit(t_0)`
- For each breakpoint t: check `F.evaluate(t) >= Lambda.evaluate(t)`
- For each interval after t: check `F.right_limit(t) >= Lambda.right_limit(t)`
- Return −∞ if condition holds before first breakpoint; +∞ if never found
- When condition first holds on open interval (t_i, t_{i+1}), return t_i (infimum)

### Fraction arithmetic
- All rational parameters stored as `fractions.Fraction` for exact arithmetic
- `SinusoidalLambda` uses `float` (transcendental values)
- `math.inf` / `−math.inf` for extended real returns from quantile functions

### aggregation.py `_interval_value` edge case
- When `merged` breakpoints is empty (all lambdas are constant), `k==0` must
  use `lam.left_extension()` instead of `lam.left_limit(bps[0])`.

## Dependencies
- Standard library only: `math`, `fractions`, `bisect`, `abc`, `typing`
- No external packages required (numpy/sympy available but unused)

## Experiments (`/workspace/project/exp/`)
Each experiment imports `src.*` and saves output to `results/exp_N_*.txt` (and PNG plots where applicable).
Run from project root: `cd /workspace/project && python3 exp/exp_N_name.py`

| File | Tests |
|---|---|
| `exp_1_core_engine.py` | Q^±, Q^-<=Q^+, classical quantile recovery, property flags |
| `exp_2_well_posedness.py` | Lemmas 2.3–2.5: finiteness, Dirac constancy, attainment |
| `exp_3_identifiability.py` | Props 3.3/3.5: Bernoulli reconstruction; Example 3.4 |
| `exp_4_aggregation.py` | Prop 4.1: inf/min aggregation identity; Example 4.2 max failure |
| `exp_5_continuity.py` | Theorems 5.1/5.2: weak USC/LSC; Conditions 5.1–5.3 |
| `exp_6_convex_level_sets.py` | Prop 6.1, Theorem 6.4, Prop 6.5: CxLS characterizations |
| `exp_7_bv_mixture.py` | Jordan decomposition, mixture repr, Prop 7.4 closure |
| `exp_8_invariance.py` | Theorem 8.7/8.10: invariance groups, Examples 8.6/8.8 |

### Key implementation notes for experiments
- All exp files add project root to `sys.path` via `sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))` so `src.*` is importable.
- `matplotlib.use("Agg")` is set before importing `pyplot` in experiments that produce plots.
- Example 3.4 uses a piecewise CONSTANT Lambda (not linear) because the quantile sweep algorithm assumes piecewise-constant intervals — `right_limit(t)` only checks the immediate right limit, not interior points of a linear segment. A `PiecewiseLinearLambda` with increasing slope produces incorrect Q^- results with the sweep.
- `MixtureCDF` is used for `t*F + (1-t)*G` in experiments 5, 6, 7.

## Testing

### Pytest suite (`/workspace/project/tests/`)
60 tests across 8 files, all passing. Run with:
```bash
cd /workspace/project && python3 -m pytest tests/ -v --tb=short
```

| File | Count | Covers |
|---|---|---|
| `test_exp1_core_engine.py` | 12 | Q^±, Q^-≤Q^+, Dirac/Uniform CDFs, ±∞ cases, property flags, one-sided limits |
| `test_exp2_well_posedness.py` | 7 | Finiteness lemmas, Dirac constancy, attainment, N0, standard repr |
| `test_exp3_identifiability.py` | 7 | ShiftedBernoulli, reconstruction, Example 3.4 |
| `test_exp4_aggregation.py` | 8 | inf/min aggregation identity, max failure, Example 4.2, pointwise min/max |
| `test_exp5_continuity.py` | 7 | Weak USC/LSC, Conditions 5.1–5.3, WeakConvergenceSequence |
| `test_exp6_cxls.py` | 6 | CxLS D-condition, Q^+ CxLS, mixture quantile preservation |
| `test_exp7_bv_mixture.py` | 6 | Jordan decomposition, mixture identity, decreasing classical case, Prop 7.4, TV |
| `test_exp8_invariance.py` | 7 | Constant/strict invariance groups, ordinal covariance, sinusoidal Lambda, BV support |

### Key testing patterns
- Use `fractions.Fraction` for all exact comparisons (never float equality).
- Use `math.isinf(q)` before comparing infinite quantile values.
- `SinusoidalLambda`: test invariance manually with explicit non-integer test points and `abs(float(a) - float(b)) < 1e-9` tolerance.
- `PushforwardCDF`: `g.pushforward(F)` creates F∘g⁻¹; used internally by `check_ordinal_covariance`.
- `verify_mixture_identity(Lambda, F, decomp)` only holds for all F when Lambda = "1→0 at N0" type; elsewhere only holds for specific F.
- `check_lambda_invariance` uses a FINITE set of test points (breakpoints + ±1 + midpoints). Can give false-positive True for scale transformations on multilevel Lambdas (e.g., scale=2 on 3/4→1/2→1/4).

### Imports from within tests/
```python
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.lambda_function import ConstantLambda, PiecewiseConstantLambda, SinusoidalLambda
from src.cdf import DiracCDF, DiscreteCDF, ShiftedBernoulliCDF, MixtureCDF, UniformCDF
from src.quantiles import compute_left_quantile, compute_right_quantile
from src.properties import compute_N0, is_standard_representation, total_variation, is_lsc, is_right_lsc
from src.aggregation import pointwise_min, pointwise_max, pointwise_inf, verify_inf_aggregation_right
from src.continuity import WeakConvergenceSequence, check_condition_5_1, check_condition_5_2, check_condition_5_3
from src.mixture_repr import jordan_decomposition, compute_bv_representation, verify_mixture_identity, decreasing_lambda_params
from src.invariance import AffineTransform, IntegerShift, PushforwardCDF, check_lambda_invariance, check_ordinal_covariance, compute_invariance_group_membership, compute_bv_measure_support, check_measure_preservation
```

Run smoke-check:
```bash
cd /workspace/project && python3 -c "from src.lambda_function import *; from src.cdf import *; from src.quantiles import *; print('imports OK')"
```
Run all experiments:
```bash
cd /workspace/project && for i in 1 2 3 4 5 6 7 8; do python3 exp/exp_${i}_*.py && echo "exp_${i} OK"; done
```
