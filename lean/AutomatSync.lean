import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.Ring.Abs
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# Falling into step: two small facts about followers

Two statements about a follower driven by a leader, in discrete time. They
are the simplest forms of two results from the synchronisation literature,
stated for the Turing test paper's section on partners who fall into step.
Neither is new mathematics.

* `follower_forgets_its_start`: if the follower's update contracts in its own
  state, two copies of the follower driven by the same leader converge, so in
  the long run the follower's state depends only on the leader. This is the
  auxiliary-system test for generalized synchronisation (Abarbanel, Rulkov
  and Sushchik, 1996) in its easiest case.
* `follower_anticipates`: if the leader's next step depends on what it did
  `d` steps ago, a follower that sees the leader now and uses the same rule
  settles onto the leader's state `d` steps ahead. This is a discrete
  analogue of anticipating synchronisation (Voss, 2000): the follower
  predicts and does not mirror.
-/

namespace AutomatSync

/-- **A contracting follower forgets where it started.** Two followers with
the same rule, driven by the same leader `x`, started in different states:
their difference shrinks by the factor `c` every step. -/
theorem follower_forgets_its_start (f : ℝ → ℝ → ℝ) (c : ℝ) (hc0 : 0 ≤ c)
    (contract : ∀ x y y', |f x y - f x y'| ≤ c * |y - y'|)
    (x y y' : ℕ → ℝ) (hy : ∀ t, y (t + 1) = f (x t) (y t))
    (hy' : ∀ t, y' (t + 1) = f (x t) (y' t)) (t : ℕ) :
    |y t - y' t| ≤ c ^ t * |y 0 - y' 0| := by
  induction t with
  | zero => simp
  | succ t ih =>
    rw [hy t, hy' t, pow_succ]
    calc |f (x t) (y t) - f (x t) (y' t)| ≤ c * |y t - y' t| := contract _ _ _
      _ ≤ c * (c ^ t * |y 0 - y' 0|) := mul_le_mul_of_nonneg_left ih hc0
      _ = c ^ t * c * |y 0 - y' 0| := by ring

/-- **A follower that predicts.** The leader's next state is `a` times its
state now plus a function of its state `d` steps ago. The follower uses the
same rule but is fed the leader's state now. Then the follower's distance
from the leader's state `d` steps in the future is multiplied by `a` every
step: exactly, not approximately. With `|a| < 1` the follower comes to hold
the leader's future. -/
theorem follower_anticipates (a : ℝ) (g : ℝ → ℝ) (d : ℕ) (x y : ℕ → ℝ)
    (hx : ∀ t, x (t + d + 1) = a * x (t + d) + g (x t))
    (hy : ∀ t, y (t + 1) = a * y t + g (x t)) (t : ℕ) :
    y t - x (t + d) = a ^ t * (y 0 - x (0 + d)) := by
  induction t with
  | zero => simp
  | succ t ih =>
    have e : t + 1 + d = t + d + 1 := by omega
    have h : a * y t + g (x t) - (a * x (t + d) + g (x t)) = a * (y t - x (t + d)) := by ring
    rw [e, hx t, hy t, pow_succ, h, ih]
    ring

/-- A mirror is always late. A follower that copies what it last saw is, at
every step, exactly where the leader was one step before. -/
theorem mirror_is_one_step_behind (x y : ℕ → ℝ) (hy : ∀ t, y (t + 1) = x t) (t : ℕ) :
    y (t + 1) = x t := hy t

end AutomatSync
