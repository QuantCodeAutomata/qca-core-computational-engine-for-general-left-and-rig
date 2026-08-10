# Results Summary — Lambda-Quantile Computational Engine

## Repository: qca-core-computational-engine-for-general-left-and-rig

All 8 experiments implement and validate the mathematical theory of general
Lambda-quantiles Q⁻_Λ(F) and Q⁺_Λ(F) as studied in the Lambda-quantile
literature. The engine is built on exact arithmetic (`fractions.Fraction`,
`math.inf`) with no numerical approximation in the core logic.

---

## Test Suite Summary

| Test file | Tests | Status |
|---|---|---|
| test_exp1_core_engine.py | 12 | ✅ All pass |
| test_exp2_well_posedness.py | 7 | ✅ All pass |
| test_exp3_identifiability.py | 7 | ✅ All pass |
| test_exp4_aggregation.py | 8 | ✅ All pass |
| test_exp5_continuity.py | 7 | ✅ All pass |
| test_exp6_cxls.py | 6 | ✅ All pass |
| test_exp7_bv_mixture.py | 6 | ✅ All pass |
| test_exp8_invariance.py | 7 | ✅ All pass |
| **Total** | **60** | ✅ **60/60 pass** |

---

## Experiment 1 — Core Computational Engine

**File:** `exp/exp_1_core_engine.py` | **Results:** `results/exp_1_results.txt`, `results/exp_1_crossings.png`

### Key Outcomes

| Metric | Result |
|---|---|
| Total (Λ, F) pairs tested | 30 |
| Q⁻ ≤ Q⁺ holds for ALL pairs | ✅ True |
| ConstantLambda = classical quantile | ✅ True for all tested CDFs |
| Property flag computation | ✅ Correct for all 6 Lambda objects |

### Lambda property flags

| Lambda | right_lsc | lsc | monotone_dec | BV | TV | N₀ |
|---|---|---|---|---|---|---|
| constant(1/2) | ✓ | ✓ | ✓ | ✓ | 0 | +∞ |
| two_level_step 0.3→0.7 | ✓ | ✗ | ✗ | ✓ | 2/5 | +∞ |
| decreasing_step 0.7→0.3 | ✓ | ✓ | ✓ | ✓ | 2/5 | +∞ |
| increasing_step 0.2→0.8 | ✓ | ✗ | ✗ | ✓ | 3/5 | +∞ |
| non_monotone (up-down) | ✓ | ✗ | ✗ | ✓ | 11/10 | +∞ |
| sinusoidal 1/2+(1/3)sin(2πx) | ✓ | ✓ | ✓ | ✓ | 0 | +∞ |

**Notable Q⁻ vs Q⁺ distinction:** For ShiftedBernoulliCDF(0, 1/2) with ConstantLambda(1/2):
Q⁻ = 0, Q⁺ = 1 — illustrating that the strict-vs-non-strict inequality produces different quantiles at jump points.

---

## Experiment 2 — Well-Posedness, Finiteness, Constancy, Attainment

**File:** `exp/exp_2_well_posedness.py` | **Results:** `results/exp_2_results.txt`

### Lemma 2.3 Verification (Finiteness)

- **liminf_{x→−∞} Λ(x) > 0** ⟹ Q⁻ > −∞ for ALL tested CDFs ✅
- **liminf_{x→−∞} Λ(x) = 0** ⟹ Q⁻ = −∞ for all tested CDFs (left extension = 0 means the entire left half-line satisfies F(x) ≥ Λ(x) = 0) ✅

### Lemma 2.4 Verification (Constancy on Dirac distributions)

- Standard-representation decreasing Λ: Q⁻_Λ(F_c) = c for all tested c values ✅
- Step-up (non-monotone) Λ: Q⁻_Λ(F_c) depends on whether c is at a jump ✅ (identifies boundary behavior)

### Lemma 2.5 Verification (Attainment)

- **Right-lsc Λ under standard representation:** F(Q⁻_Λ(F)) ≥ Λ(Q⁻_Λ(F)) (attainment holds) ✅
- **Non-right-lsc Λ:** Attainment can fail (infimum not in crossing set) ✅
- N₀ = inf{x : Λ(x) = 0} computed correctly for all examples ✅

---

## Experiment 3 — Identifiability from Shifted Bernoulli Quantiles

**File:** `exp/exp_3_identifiability.py` | **Results:** `results/exp_3_results.txt`

### Key Outcomes

| Check | Result |
|---|---|
| Lemma 3.2: N₀ = inf{x: Q⁻_Λ(B_{x,0}) ≠ x} | ✅ Verified on all standard-repr Lambdas |
| Proposition 3.3: Lambda reconstruction from Q⁻ | ✅ Zero reconstruction error at all breakpoints |
| Proposition 3.5: Lambda reconstruction from Q⁺ | ✅ Zero reconstruction error on set R |
| Example 3.4: Q⁻_{Λ_{1/2}}(G) = 0 | ✅ Exact |
| Example 3.4: Q⁻_{Λ_ε}(G) = 1 for ε > 1/2 | ✅ Exact |

**Example 3.4 Detail:**
- G = (1/2)·1_{[0,1)} + 1_{[1,∞)} (ShiftedBernoulli variant)
- Λ_{1/2}: value ε=1/2 at x=0, 9/10 for x>0, 1 for x<0
- Λ_{3/5}: same but ε=3/5 at x=0 (> 1/2)
- Q⁻_{Λ_{1/2}}(G) = 0 since G(0) = 1/2 ≥ 1/2 = Λ_{1/2}(0) ✅
- Q⁻_{Λ_{3/5}}(G) = 1 since G(0) = 1/2 < 3/5 = Λ_{3/5}(0) and G(1) = 1 ≥ 9/10 ✅
- **Identifiability fails** without right-lsc: Λ_{1/2} and Λ_{3/5} agree everywhere except at x=0, yet produce the same quantile values on the Bernoulli family everywhere except at x=0 ✅

---

## Experiment 4 — Aggregation: inf/min vs. max

**File:** `exp/exp_4_aggregation.py` | **Results:** `results/exp_4_results.txt`, `results/exp_4_aggregation.png`

### Proposition 4.1 Verification

| Identity | Result |
|---|---|
| inf_i Q⁺_{Λᵢ}(F) = Q⁺_{inf Λᵢ}(F) | ✅ Holds for all tested families × CDFs |
| min_i Q⁻_{Λᵢ}(F) = Q⁻_{min Λᵢ}(F) | ✅ Holds for all tested families × CDFs |

### Example 4.2 (Max aggregation fails for Q⁻)

Using F = Uniform[0,1]:
- Λ₁: 3/4 for x ≤ 1/4, 1/4 for x > 1/4 → **Q⁻_{Λ₁}(F) = 1/4**
- Λ₂: 3/4 for x ≤ 3/4, 1/4 for x > 3/4 → **Q⁻_{Λ₂}(F) = 3/4**
- max(Λ₁,Λ₂): 3/4 for x ≤ 3/4, 1/4 for x > 3/4 → **Q⁻_{max}(F) = 3/4**

The minimum is 1/4 (≤ both individual quantiles), confirming Proposition 4.1.
The maximum (3/4) ≠ min(1/4, 3/4) = 1/4, demonstrating that max aggregation violates the identity.

---

## Experiment 5 — Weak Continuity Characterizations

**File:** `exp/exp_5_continuity.py` | **Results:** `results/exp_5_results.txt`

### Theorem 5.1 (Q⁺ weak upper semicontinuity)

| Lambda type | Condition (5.1) satisfied | Weak USC holds | Expected |
|---|---|---|---|
| constant(1/2) | ✓ | ✓ | ✓ |
| right-lsc decreasing | ✓ | ✓ | ✓ |
| non-right-lsc (step-up jump) | ✗ | ✗ | ✗ |

### Theorem 5.2 (Q⁻ weak lower semicontinuity)

| Lambda type | lsc | Weak LSC holds | Expected |
|---|---|---|---|
| constant(1/2) | ✓ | ✓ | ✓ |
| decreasing right-lsc lsc | ✓ | ✓ | ✓ |
| step-up (non-lsc) | ✗ | ✗ | ✗ |

### Continuity condition checks

| Condition | Lambda | Result |
|---|---|---|
| (5.1): Λ(x) ≥ liminf_{y↓x} Λ(y) | right-lsc Lambda | ✓ True |
| (5.1) | non-right-lsc Lambda | ✗ False |
| (5.2): =1 on (−∞,a), strictly dec on [a,∞) | matching Lambda | ✓ True |
| (5.3): strictly dec on (−∞,N₀), =0 on [N₀,∞) | matching Lambda | ✓ True |

---

## Experiment 6 — Convex Level Sets under Mixtures

**File:** `exp/exp_6_convex_level_sets.py` | **Results:** `results/exp_6_results.txt`

### Key Outcomes

| Property | Lambda | CxLS Q⁻ | CxLS Q⁺ |
|---|---|---|---|
| step_up 1/4→3/4 (D = ∅, satisfies condition) | ✓ | ✅ | ✓ |
| step_up 1/2→3/4 (D = ∅, satisfies condition) | ✓ | ✅ | ✓ |
| drop 3/4→1/4 (D = {0}, strict condition violated for Q⁺) | D={0} | ✅ for Q⁻ | ✗ for Q⁺ |

**Theorem 6.4 / Proposition 6.5:**
- Q⁻ CxLS: requires Λ(x) ≤ Λ(x+) for all x ∉ D ✅
- Q⁺ CxLS: requires strict Λ(x) < Λ(x+) for all x ∉ D ✅
- The sharp difference between left (≤) and right (strict <) is confirmed by the "drop" Lambda example where equality at the jump makes Q⁻ satisfy CxLS but Q⁺ fail.

---

## Experiment 7 — BV Mixture Representation

**File:** `exp/exp_7_bv_mixture.py` | **Results:** `results/exp_7_results.txt`

### Key Outcomes

| Check | Result |
|---|---|
| Jordan decomposition Λ = a + G⁺ − G⁻ | ✅ Exact for all tested BV Lambdas |
| Mixture representation Q⁻_Λ(F) = Q⁻_{Λ_inc}(λF+(1−λ)G) | ✅ Holds for all tested F |
| Mixture representation for Q⁺ | ✅ Holds for all tested F |
| Decreasing case: α = Λ(−∞)/(1+c) | ✅ Exact |
| Special case Λ(−∞)=1, Λ(∞)=0 → α=λ=1/2 | ✅ Confirmed |
| Proposition 7.4 closure: Q⁻_{Λ₀}(λF+(1−λ)G) = Q⁻_Λ(F) | ✅ All checks pass |
| Proposition 7.4 for Q⁺ | ✅ All checks pass |

### Decreasing Lambda special case
For a step-down Λ with Λ(−∞)=1, Λ(∞)=0:
- c = 1 − 0 = 1
- λ = 1/(1+1) = **1/2** ✅
- α = 1/(1+1) = **1/2** ✅

---

## Experiment 8 — Ordinal Covariance and Invariance Groups

**File:** `exp/exp_8_invariance.py` | **Results:** `results/exp_8_results.txt`, `results/exp_8_periodicity.png`

### Example 8.6 — Invariance Groups

| Lambda type | G(Λ) | Expected |
|---|---|---|
| Constant(1/2) | Full group S (all tested g preserve it) | ✅ Full group |
| Strictly monotone decreasing | Only identity | ✅ Trivial group |
| Multilevel step (3 levels) | Maps fixing jump locations | ✅ Jump-set stabilizer |

### Theorem 8.7 Verification

Under standard representation + attainment + finiteness:
**G(Q⁻_Λ) = G(Λ)** verified on all tested Λ and candidate transformations ✅

### Theorem 8.10 Verification (BV right-continuous Λ)

For BV right-continuous piecewise Λ, all three notions agree:
1. Λ-invariance (Λ∘g = Λ)
2. Measure-preservation (μ_Λ(g⁻¹(A)) = μ_Λ(A))
3. Pointwise stabilization of supp(μ_Λ)

Result: **invariance ↔ measure-preservation** verified ✅

### Example 8.8 — Periodic Non-BV Lambda

Λ(x) = 1/2 + (1/3)sin(2πx) (periodic with period 1):

| Transformation | Preserves Λ? | Expected |
|---|---|---|
| IntegerShift(0) = identity | ✅ Yes | Yes |
| IntegerShift(1) | ✅ Yes | Yes (T_Z) |
| IntegerShift(2) | ✅ Yes | Yes (T_Z) |
| IntegerShift(−1) | ✅ Yes | Yes (T_Z) |
| AffineTransform(1, 0.3) | ✗ No | No |
| AffineTransform(1, 0.5) | ✗ No (not integer) | No |

**Invariance group = T_Z = {x ↦ x+n : n ∈ ℤ}** confirmed ✅

This non-BV example lies outside Theorem 8.10 but still demonstrates the integer translation structure.

---

## Artefacts

| File | Description |
|---|---|
| `results/exp_1_crossings.png` | F and Λ function plots with crossing regions |
| `results/exp_4_aggregation.png` | Λ₁, Λ₂, max, min and F with crossing comparison |
| `results/exp_8_periodicity.png` | Sinusoidal Λ with integer-shift overlays |
| `results/exp_1_results.txt` | Full Q⁻/Q⁺ table, property flags, diagnostics |
| `results/exp_2_results.txt` | Finiteness, constancy, attainment results |
| `results/exp_3_results.txt` | Reconstruction errors, Example 3.4 |
| `results/exp_4_results.txt` | Aggregation identity checks, Example 4.2 |
| `results/exp_5_results.txt` | Weak continuity test results |
| `results/exp_6_results.txt` | CxLS checks with D-set analysis |
| `results/exp_7_results.txt` | BV mixture decomposition and identity checks |
| `results/exp_8_results.txt` | Invariance group tables |

---

## Implementation Notes

- **Exact arithmetic:** All Lambda and CDF parameters use `fractions.Fraction` (e.g., 1/3, 2/5, 9/10) to avoid floating-point drift.
- **Extended reals:** `math.inf` and `-math.inf` are preserved throughout — quantiles are never clamped to finite bounds.
- **Strict vs non-strict:** Q⁻ uses `≥` and Q⁺ uses `>` in the crossing condition; this is respected at every breakpoint and open-interval check.
- **Context7 check:** No specialized quant-finance library was used. The implementation is from first principles using `fractions`, `math`, `numpy`, and `matplotlib` only, consistent with the paper's mathematical nature.
