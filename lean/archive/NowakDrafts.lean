/-
  AUTOMAT: how information survives (drafts after Nowak, Evolutionary Dynamics)

  STATUS: CHECKED 2026-12-09 with Lean v4.36.0 + Mathlib: no errors, standard axioms only.
  Merged into AutomatTheorems.lean as section 9.

  Four ideas:
  1. Error threshold: a memory survives repeated rewriting only if what it pays
     back beats the drift from rewriting it.
  2. Replicator dynamics: memories compete for room in context; ones that pay
     more than average gain share.
  3. Fixation: a running bit with an edge has a survival floor that doesn't
     shrink with the size of the room, unlike a neutral bit (1/N).
  4. Direct reciprocity: cooperation holds when the chance of meeting again
     beats the cost-to-benefit ratio.
-/
import Mathlib

namespace Automat.Survival

/-! ## 1. Error threshold for memory

`A` is a memory's advantage (how much more surprise it saves than the
average episode), `u` the drift per unit each time it is replayed and
rewritten, `L` its length in units. Its expected copies after one round
scale like `A * exp (-(u * L))`. Above 1 it persists; below 1 it fades. -/

theorem memory_survives_below_threshold (A u L : ℝ) (hA : 0 < A)
    (h : L * u < Real.log A) :
    1 < A * Real.exp (-(u * L)) := by
  have hlt : Real.exp (u * L) < A := by
    rw [← Real.exp_log hA]
    exact Real.exp_lt_exp.mpr (by linarith)
  rw [Real.exp_neg, ← div_eq_mul_inv]
  exact (one_lt_div (Real.exp_pos _)).mpr hlt

theorem memory_fades_above_threshold (A u L : ℝ) (hA : 0 < A)
    (h : Real.log A < L * u) :
    A * Real.exp (-(u * L)) < 1 := by
  have hlt : A < Real.exp (u * L) := by
    rw [← Real.exp_log hA]
    exact Real.exp_lt_exp.mpr (by linarith)
  rw [Real.exp_neg, ← div_eq_mul_inv]
  exact (div_lt_one (Real.exp_pos _)).mpr hlt

/-! ## 2. Memories competing for context (replicator dynamics)

`x i` is memory `i`'s share of context, `f i` the surprise it saves. -/

noncomputable def replicator {M : Type*} [Fintype M]
    (x f : M → ℝ) (i : M) : ℝ :=
  x i * f i / ∑ j, x j * f j

theorem context_shares_sum_to_one {M : Type*} [Fintype M]
    (x f : M → ℝ) (havg : 0 < ∑ j, x j * f j) :
    ∑ i, replicator x f i = 1 := by
  unfold replicator
  rw [← Finset.sum_div, div_self havg.ne']

theorem above_average_memory_grows {M : Type*} [Fintype M]
    (x f : M → ℝ) (i : M) (hx : 0 < x i) (havg : 0 < ∑ j, x j * f j)
    (better : ∑ j, x j * f j < f i) :
    x i < replicator x f i := by
  unfold replicator
  rw [lt_div_iff₀ havg]
  exact mul_lt_mul_of_pos_left better hx

/-! ## 3. A running bit spreading through the room (Moran fixation)

With relative fitness `r > 1`, write `s = 1 / r`. Moran fixation is
`(1 - s) / (1 - s ^ N)`. A neutral bit fixes with probability `1 / N`,
which vanishes in a big room; a bit with an edge keeps a floor of `1 - s`. -/

theorem good_bit_has_a_floor (s : ℝ) (N : ℕ) (hs0 : 0 ≤ s) (hs1 : s < 1)
    (hN : N ≠ 0) :
    1 - s ≤ (1 - s) / (1 - s ^ N) := by
  have hp : s ^ N < 1 := pow_lt_one₀ hs0 hs1 hN
  have hq : 0 ≤ s ^ N := pow_nonneg hs0 N
  have hd : 0 < 1 - s ^ N := by linarith
  rw [le_div_iff₀ hd]
  have := mul_nonneg (by linarith : (0 : ℝ) ≤ 1 - s) hq
  nlinarith

/-! ## 4. Direct reciprocity (one of Nowak's five rules)

Each round a guest can pay `c` to give the other `b`; `w` is the chance of
another round. Tit-for-tat against itself earns `(b - c) / (1 - w)`; a
defector against tit-for-tat earns `b` once. Cooperation holds iff
`c ≤ w * b`, Nowak's `w > c / b`. -/

theorem reciprocity_holds_iff (b c w : ℝ) (hw : w < 1) :
    b ≤ (b - c) / (1 - w) ↔ c ≤ w * b := by
  rw [le_div_iff₀ (by linarith)]
  constructor <;> intro h <;> nlinarith

#print axioms memory_survives_below_threshold
#print axioms good_bit_has_a_floor

end Automat.Survival
