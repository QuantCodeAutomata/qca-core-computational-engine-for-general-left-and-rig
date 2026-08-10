# Lambda-Quantile Computational Engine

A pure-Python computational engine for **general (possibly non-monotone) Lambda-quantiles**,
implementing the mathematical theory of Q⁻_Λ(F) and Q⁺_Λ(F) with exact arithmetic.

## Mathematical Background

For a [0,1]-valued function Λ: ℝ → [0,1] (the *Lambda-function*) and a CDF F,
the **left** and **right Lambda-quantiles** are defined as:

```
Q⁻_Λ(F) = inf{ x ∈ ℝ : F(x) ≥ Λ(x) }
Q⁺_Λ(F) = inf{ x ∈ ℝ : F(x) > Λ(x) }
```

These generalise classical quantiles (recovered when Λ ≡ α) and subsume
Value-at-Risk, Expected Shortfall thresholds, and risk-measure level sets.

## Repository Structure

```
.
├── data/                    # Data placeholder (no market data needed — purely synthetic)
├── src/                     # Core implementation
│   ├── lambda_function.py   # LambdaFunction, PiecewiseConstantLambda, ConstantLambda, SinusoidalLambda
│   ├── cdf.py               # DiracCDF, ShiftedBernoulliCDF, UniformCDF, DiscreteCDF, MixtureCDF
│   ├── quantiles.py         # compute_left_quantile, compute_right_quantile
│   ├── properties.py        # is_right_lsc, is_lsc, total_variation, compute_N0, …
│   ├── aggregation.py       # pointwise_min/max, verify_inf_aggregation_right, …
│   ├── continuity.py        # WeakConvergenceSequence, weak USC/LSC checks
│   ├── mixture_repr.py      # jordan_decomposition, BV mixture representation
│   └── invariance.py        # Transformation, check_lambda_invariance, ordinal covariance
├── exp/                     # Experiment scripts (8 experiments)
│   ├── exp_1_core_engine.py
│   ├── exp_2_well_posedness.py
│   ├── exp_3_identifiability.py
│   ├── exp_4_aggregation.py
│   ├── exp_5_continuity.py
│   ├── exp_6_convex_level_sets.py
│   ├── exp_7_bv_mixture.py
│   └── exp_8_invariance.py
├── tests/                   # pytest test suite (60 tests, all passing)
│   ├── test_exp1_core_engine.py
│   ├── test_exp2_well_posedness.py
│   ├── test_exp3_identifiability.py
│   ├── test_exp4_aggregation.py
│   ├── test_exp5_continuity.py
│   ├── test_exp6_cxls.py
│   ├── test_exp7_bv_mixture.py
│   └── test_exp8_invariance.py
└── results/                 # Experiment output: tables, plots, RESULTS.md
    ├── RESULTS.md
    ├── exp_1_crossings.png
    ├── exp_4_aggregation.png
    ├── exp_8_periodicity.png
    └── exp_*_results.txt    (8 text result files)
```

## Experiments

| # | Title | Key result |
|---|---|---|
| 1 | Core Computational Engine | Q⁻ ≤ Q⁺ for all 30 tested pairs; property flags correct |
| 2 | Well-Posedness & Attainment | Lemmas 2.3–2.5 verified; attainment ↔ right-lsc |
| 3 | Identifiability from Bernoullis | Lambda reconstructed exactly; Example 3.4 failure reproduced |
| 4 | Aggregation: inf/min vs max | Proposition 4.1 holds; max-aggregation failure demonstrated |
| 5 | Weak Continuity | Theorems 5.1–5.2 verified; USC/LSC characterized by Λ shape |
| 6 | Convex Level Sets | Theorem 6.4/Prop 6.5: sharp Q⁻ (≤) vs Q⁺ (strict <) boundary |
| 7 | BV Mixture Representation | Theorem 7.1: α = λ = 1/2 for standard decreasing case |
| 8 | Invariance Groups | T_Z for sinusoidal; trivial group for strict monotone |

## Installation

No special packages required beyond the standard scientific Python stack:

```bash
pip install numpy matplotlib
```

(sympy, scipy are optional and not used in core logic)

## Running Tests

```bash
cd /workspace/project
python3 -m pytest tests/ -v
```

Expected output: `60 passed`

## Running Experiments

```bash
cd /workspace/project
python3 exp/exp_1_core_engine.py
python3 exp/exp_2_well_posedness.py
# ... etc.
```

All results are saved to `results/`.

## Design Principles

- **Exact arithmetic:** `fractions.Fraction` for all rational values (1/3, 2/5, etc.)
- **Extended reals:** `math.inf` / `-math.inf` propagated without truncation
- **Strict-vs-non-strict:** Q⁻ uses `≥`, Q⁺ uses `>` — respected at every breakpoint
- **Piecewise representation:** breakpoints + interval values + point values; efficient sweep algorithm
- **No market data:** purely synthetic mathematical objects; no Massive/Yahoo API calls needed
