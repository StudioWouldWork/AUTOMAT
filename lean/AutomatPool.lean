import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# The pool

The Party Model speaks of surprise, fun and a pool. `AutomatTheorems.lean`
defines the first two in its first section. This file makes the third a
definition, so that the word means one thing in the proofs, the walkthrough
and the papers.

* The **pool** of a slot is the surprise that can still be resolved: surprise
  above the noise floor. It is never negative.
* **Fun** is what leaves the pool: how far surprise fell in one moment.
* The **party pool** is the sum of the slots' pools.
* A pool can be **refilled**: by the learner's own learning (at most `k` per
  bit learned) and from outside (`E`, the deep end: the world, a partner, a
  new game).

Nothing here is new mathematics. `fun_cannot_exceed_the_pool` is
`fun_bounded_by_resolvable_surprise` of section 1, and
`refilled_pool_bound` is `master_ledger_bound` of section 36, each restated
with the pool as the named quantity.
-/

open Finset

namespace AutomatPool

/-- The pool of one slot at moment `n`: surprise above the noise floor, the
part that can still be learned. -/
def pool (surprise : ℕ → ℝ) (noiseFloor : ℝ) (n : ℕ) : ℝ := surprise n - noiseFloor

/-- Fun at moment `n`: how far surprise fell. -/
def funAt (surprise : ℕ → ℝ) (n : ℕ) : ℝ := surprise n - surprise (n + 1)

/-- A pool is never negative: surprise does not go below its floor. -/
theorem pool_nonneg (surprise : ℕ → ℝ) (noiseFloor : ℝ)
    (atFloor : ∀ n, noiseFloor ≤ surprise n) (n : ℕ) : 0 ≤ pool surprise noiseFloor n := by
  unfold pool
  linarith [atFloor n]

/-- Fun drains the pool: the pool a moment later is the pool now, less the
fun had. This is the ledger step with nothing flowing in. -/
theorem fun_drains_the_pool (surprise : ℕ → ℝ) (noiseFloor : ℝ) (n : ℕ) :
    pool surprise noiseFloor (n + 1) = pool surprise noiseFloor n - funAt surprise n := by
  unfold pool funAt
  ring

/-- All the fun so far is exactly what has left the pool. -/
theorem fun_is_what_left_the_pool (surprise : ℕ → ℝ) (noiseFloor : ℝ) (N : ℕ) :
    ∑ n ∈ range N, funAt surprise n = pool surprise noiseFloor 0 - pool surprise noiseFloor N := by
  unfold funAt pool
  rw [Finset.sum_range_sub']
  ring

/-- **The first law, in the pool's words: fun cannot exceed the pool.**
However long the party runs, the fun a slot pays is at most what was in its
pool at the start. -/
theorem fun_cannot_exceed_the_pool (surprise : ℕ → ℝ) (noiseFloor : ℝ)
    (atFloor : ∀ n, noiseFloor ≤ surprise n) (N : ℕ) :
    ∑ n ∈ range N, funAt surprise n ≤ pool surprise noiseFloor 0 := by
  rw [fun_is_what_left_the_pool surprise noiseFloor N]
  linarith [pool_nonneg surprise noiseFloor atFloor N]

/-- An empty pool pays no fun: the noisy TV. A slot that starts at its floor
has nothing to resolve. -/
theorem empty_pool_pays_no_fun (surprise : ℕ → ℝ) (noiseFloor : ℝ)
    (atFloor : ∀ n, noiseFloor ≤ surprise n) (empty : pool surprise noiseFloor 0 = 0)
    (N : ℕ) : ∑ n ∈ range N, funAt surprise n ≤ 0 := by
  have h := fun_cannot_exceed_the_pool surprise noiseFloor atFloor N
  linarith

/-- The party pool: the pools of all the slots, added up. -/
def partyPool {Slot : Type*} (S : Finset Slot) (surprise : Slot → ℕ → ℝ)
    (noiseFloor : Slot → ℝ) (n : ℕ) : ℝ := ∑ s ∈ S, pool (surprise s) (noiseFloor s) n

/-- The party pool is never negative. -/
theorem partyPool_nonneg {Slot : Type*} (S : Finset Slot) (surprise : Slot → ℕ → ℝ)
    (noiseFloor : Slot → ℝ) (atFloor : ∀ s n, noiseFloor s ≤ surprise s n) (n : ℕ) :
    0 ≤ partyPool S surprise noiseFloor n := by
  unfold partyPool
  exact Finset.sum_nonneg (fun s _ => pool_nonneg (surprise s) (noiseFloor s) (atFloor s) n)

/-- **The first law for the whole party.** The fun of every slot, over the
whole party, is at most the party pool at the start. -/
theorem party_fun_cannot_exceed_the_pool {Slot : Type*} (S : Finset Slot)
    (surprise : Slot → ℕ → ℝ) (noiseFloor : Slot → ℝ)
    (atFloor : ∀ s n, noiseFloor s ≤ surprise s n) (N : ℕ) :
    ∑ n ∈ range N, ∑ s ∈ S, funAt (surprise s) n ≤ partyPool S surprise noiseFloor 0 := by
  rw [Finset.sum_comm]
  unfold partyPool
  exact Finset.sum_le_sum
    (fun s _ => fun_cannot_exceed_the_pool (surprise s) (noiseFloor s) (atFloor s) N)

/-- **A pool that is refilled.** Let `P` be any pool (never negative), `L`
what is learned from it, and `C` what flows back in. If learning itself puts
back at most `k` per bit learned and the rest, `E`, comes from outside (the
deep end), then `(1 - k)` times everything learned is at most the pool at the
start plus everything from outside. With `k < 1` and nothing from outside,
the party ends. This is `master_ledger_bound` with the pool named. -/
theorem refilled_pool_bound (P L C E : ℕ → ℝ) (k : ℝ)
    (step : ∀ t, P (t + 1) = P t - L t + C t)
    (fed : ∀ t, C t ≤ k * L t + E t) (nonneg : ∀ t, 0 ≤ P t) (T : ℕ) :
    (1 - k) * ∑ t ∈ range T, L t ≤ P 0 + ∑ t ∈ range T, E t := by
  have key : ∀ T, ∑ t ∈ range T, L t = (P 0 - P T) + ∑ t ∈ range T, C t := by
    intro T
    induction T with
    | zero => simp
    | succ T ih =>
      rw [sum_range_succ, sum_range_succ, ih, step T]
      ring
  have hC : ∑ t ∈ range T, C t ≤ k * ∑ t ∈ range T, L t + ∑ t ∈ range T, E t := by
    rw [mul_sum, ← sum_add_distrib]
    exact sum_le_sum (fun t _ => fed t)
  have h := key T
  nlinarith [nonneg T]

/-- The slot's own pool is the case with nothing flowing in: `L` is fun,
`C = 0`, `k = 0`, `E = 0`. So the first law is the refilled pool with the
taps shut. -/
theorem first_law_is_the_unfilled_pool (surprise : ℕ → ℝ) (noiseFloor : ℝ)
    (atFloor : ∀ n, noiseFloor ≤ surprise n) (N : ℕ) :
    ∑ n ∈ range N, funAt surprise n ≤ pool surprise noiseFloor 0 := by
  have h := refilled_pool_bound (pool surprise noiseFloor) (funAt surprise)
    (fun _ => 0) (fun _ => 0) 0
    (fun t => by rw [fun_drains_the_pool]; ring)
    (fun t => by simp)
    (pool_nonneg surprise noiseFloor atFloor) N
  simpa using h

end AutomatPool
