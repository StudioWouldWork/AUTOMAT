/-
AUTOMAT, unified: one ledger, one threshold, one gate, and the cost of a bit.

Lean 4 + Mathlib. This file stands alone: paste it into
https://live.lean-lang.org (pick "Stable Release") to check it. It does not
import the other files. Where it re-derives one of their theorems, the
statement is copied word for word and proved here from a master theorem, so
the claim "X is a corollary of Y" is itself checked by Lean.

Sections 36 to 46 follow on from AutomatGeneral.lean (11 to 24, 31 to 35)
and AutomatCompanion.lean (25 to 30). Plain-language guide, with every
connection labelled proved, assumed or metaphor: UNIFIED.md next to this file.

* 36. One ledger. Every "learning runs out" theorem is one inequality about a
  non-negative potential with an inflow that learning feeds back at gain `k`.
* 37. One threshold. Every "keep it exactly when" theorem is one break-even
  inequality.
* 38. One gate. Keeping exactly what pays is the best of all weightings. The
  trust gate, keep-or-drop and the Hutter code-length rule are this theorem.
* 39. Grounded bits per check. A yes/no check against the world carries at
  most one bit; a blind check carries far less. Learning `H` bits at `ρ` bits
  a check takes `H / ρ` checks.
* 40. Landauer, as a stated assumption. If every check ends by erasing bits,
  energy is at least linear in the number of checks: linear in `N` for blind
  search, but only logarithmic in `N` when checks are structured.
* 41. A divergence of a thing from itself is zero. Two theorems that were
  proved separately (the passed Turing test, independent talk) are one.
* 42. One tree. The threshold is proved from the gate. The gate and the
  ledger come out of one trunk theorem (keep what pays, into the ledger).
  The ledger also needs one law about the world, and Lean shows it can't be
  had from keep-what-pays alone.
* 43. Separate senses freeze where a shared ledger keeps learning, exactly
  when the senses share information (`I > 0`). A machine can match every
  sense one at a time and still fail a judge who binds them.
* 44. The Turing test is a game. Perfect imitation is its Nash equilibrium
  and the only resting point for the machine; the judge learns nothing there,
  so the equilibrium is stuck; binding a new sense breaks it.
* 45. Replicator dynamics under the gate: ungrounded strategies die out
  geometrically once a grounded one is present.
* 46. Checks with any number of answers, and changing base. `k` checks with
  `b` answers tell at most `b ^ k` things apart (section 39 is `b = 2`). An
  exact change of base loses nothing; a fixed number of digits does.
-/
import Mathlib

open Finset

namespace AutomatUnified

/-! ## 36. One ledger

Sections 1, 11, 14, 15, 19, 24, 26 and 27 each prove that some kind of
learning runs out. They are all one statement. There is a potential `Φ`
that is never negative (surprise above the floor, uncertainty, a group's
total gap). Each step, learning `L` takes from it and an inflow `C` adds to
it. Part of the inflow is fed back by learning itself, at most `k` per bit
learned (the loop gain of section 24), and the rest, `E`, comes from outside
the loop (the world, a teacher, a new game). -/

section ledger

/-- The bookkeeping identity under every ledger in the theory: everything
learned equals the drop in the potential plus everything that flowed in. -/
theorem ledger_identity (Φ L C : ℕ → ℝ) (step : ∀ t, Φ (t + 1) = Φ t - L t + C t) (T : ℕ) :
    ∑ t ∈ range T, L t = (Φ 0 - Φ T) + ∑ t ∈ range T, C t := by
  induction T with
  | zero => simp
  | succ T ih =>
    rw [sum_range_succ, sum_range_succ, ih, step T]
    ring

/-- **The master ledger.** If learning feeds back at most `k` of new inflow
per bit learned, plus an outside inflow `E`, then `(1 - k)` times everything
learned is at most the drop in the potential plus everything from outside. -/
theorem master_ledger (Φ L C E : ℕ → ℝ) (k : ℝ)
    (step : ∀ t, Φ (t + 1) = Φ t - L t + C t)
    (fed : ∀ t, C t ≤ k * L t + E t) (T : ℕ) :
    (1 - k) * ∑ t ∈ range T, L t ≤ (Φ 0 - Φ T) + ∑ t ∈ range T, E t := by
  have h := ledger_identity Φ L C step T
  have hC : ∑ t ∈ range T, C t ≤ k * ∑ t ∈ range T, L t + ∑ t ∈ range T, E t := by
    rw [mul_sum, ← sum_add_distrib]
    exact sum_le_sum (fun t _ => fed t)
  linarith

/-- The same with the potential never negative: the final potential drops
out. -/
theorem master_ledger_bound (Φ L C E : ℕ → ℝ) (k : ℝ)
    (step : ∀ t, Φ (t + 1) = Φ t - L t + C t)
    (fed : ∀ t, C t ≤ k * L t + E t) (nonneg : ∀ t, 0 ≤ Φ t) (T : ℕ) :
    (1 - k) * ∑ t ∈ range T, L t ≤ Φ 0 + ∑ t ∈ range T, E t := by
  have := master_ledger Φ L C E k step fed T
  linarith [nonneg T]

/-- **The endless-game theorem.** Learning that grows past every bound needs
either a loop gain of at least one, or an outside inflow that itself grows
past every bound. There is no third way: not more bodies, not a cleverer
network, not chaos. Section 24's `endless_group_needs_gain_one` is the case
with no outside inflow; the flip's new game and a teacher who keeps learning
are the cases with one. -/
theorem endless_needs_gain_or_ground (Φ L C E : ℕ → ℝ) (k : ℝ)
    (step : ∀ t, Φ (t + 1) = Φ t - L t + C t)
    (fed : ∀ t, C t ≤ k * L t + E t) (nonneg : ∀ t, 0 ≤ Φ t)
    (endless : ∀ B : ℝ, ∃ T, B < ∑ t ∈ range T, L t) :
    1 ≤ k ∨ ∀ M : ℝ, ∃ T, M < ∑ t ∈ range T, E t := by
  by_contra hno
  push_neg at hno
  obtain ⟨hk, M, hM⟩ := hno
  have h1k : 0 < 1 - k := by linarith
  obtain ⟨T, hT⟩ := endless ((Φ 0 + M) / (1 - k))
  have hb := master_ledger_bound Φ L C E k step fed nonneg T
  rw [div_lt_iff₀ h1k] at hT
  linarith [hM T]

/-- And the freezing side, as a number: with gain below one and outside
inflow capped at `M`, total learning never exceeds `(Φ₀ + M) / (1 - k)`. -/
theorem gain_below_one_freezes (Φ L C E : ℕ → ℝ) (k M : ℝ) (hk : k < 1)
    (step : ∀ t, Φ (t + 1) = Φ t - L t + C t)
    (fed : ∀ t, C t ≤ k * L t + E t) (nonneg : ∀ t, 0 ≤ Φ t)
    (capped : ∀ T, ∑ t ∈ range T, E t ≤ M) (T : ℕ) :
    ∑ t ∈ range T, L t ≤ (Φ 0 + M) / (1 - k) := by
  have h1k : 0 < 1 - k := by linarith
  rw [le_div_iff₀ h1k]
  have := master_ledger_bound Φ L C E k step fed nonneg T
  linarith [capped T]

/-! ### Corollaries: the earlier theorems, word for word, from the master -/

/-- Section 1 (`fun_bounded_by_resolvable_surprise`): `Φ` is surprise above
the floor, `L` is fun, nothing flows in. -/
theorem fun_bounded_by_resolvable_surprise (surprise : ℕ → ℝ) (noiseFloor : ℝ)
    (atFloor : ∀ n, noiseFloor ≤ surprise n) (N : ℕ) :
    ∑ n ∈ range N, (surprise n - surprise (n + 1)) ≤ surprise 0 - noiseFloor := by
  have h := master_ledger_bound (fun n => surprise n - noiseFloor)
    (fun n => surprise n - surprise (n + 1)) (fun _ => 0) (fun _ => 0) 0
    (fun t => by ring) (fun t => by simp) (fun t => by linarith [atFloor t]) N
  simpa using h

/-- Section 11 (`fun_bounded_by_regions`): the same, summed region by
region. -/
theorem fun_bounded_by_regions {Region : Type*} (R : Finset Region)
    (surprise : Region → ℕ → ℝ) (floor : Region → ℝ)
    (atFloor : ∀ r n, floor r ≤ surprise r n) (visits : Region → ℕ) :
    ∑ r ∈ R, ∑ n ∈ range (visits r), (surprise r n - surprise r (n + 1))
      ≤ ∑ r ∈ R, (surprise r 0 - floor r) :=
  sum_le_sum (fun r _ =>
    fun_bounded_by_resolvable_surprise (surprise r) (floor r) (atFloor r) (visits r))

/-- Section 14 (`uncertainty_ledger`): the identity, with the inflow split
into what the world created and what was forgotten. -/
theorem uncertainty_ledger (uncertainty learned created forgotten : ℕ → ℝ)
    (step : ∀ n, uncertainty (n + 1) = uncertainty n - learned n + created n + forgotten n)
    (N : ℕ) :
    ∑ n ∈ range N, learned n = (uncertainty 0 - uncertainty N)
      + ∑ n ∈ range N, created n + ∑ n ∈ range N, forgotten n := by
  rw [ledger_identity uncertainty learned (fun n => created n + forgotten n)
    (fun n => by rw [step n]; ring) N, sum_add_distrib]
  ring

/-- Section 14 (`learning_is_fed_by_the_world`): gain zero, everything that
flows in counted as outside inflow. -/
theorem learning_is_fed_by_the_world (uncertainty learned created forgotten : ℕ → ℝ)
    (step : ∀ n, uncertainty (n + 1) = uncertainty n - learned n + created n + forgotten n)
    (nonneg : ∀ n, 0 ≤ uncertainty n) (N : ℕ) :
    ∑ n ∈ range N, learned n ≤ uncertainty 0
      + ∑ n ∈ range N, created n + ∑ n ∈ range N, forgotten n := by
  have h := master_ledger_bound uncertainty learned (fun n => created n + forgotten n)
    (fun n => created n + forgotten n) 0 (fun n => by rw [step n]; ring)
    (fun n => by simp) nonneg N
  rw [sum_add_distrib] at h
  linarith

/-- Section 15 (`equilibrium_learning_runs_out`): gain zero, no inflow, the
clock started at `T`. -/
theorem equilibrium_learning_runs_out (uncertainty learned : ℕ → ℝ)
    (step : ∀ n, uncertainty (n + 1) = uncertainty n - learned n)
    (nonneg : ∀ n, 0 ≤ uncertainty n) (T N : ℕ) :
    ∑ n ∈ range N, learned (T + n) ≤ uncertainty T := by
  have h := master_ledger_bound (fun n => uncertainty (T + n)) (fun n => learned (T + n))
    (fun _ => 0) (fun _ => 0) 0
    (fun n => by
      show uncertainty (T + (n + 1)) = uncertainty (T + n) - learned (T + n) + 0
      rw [← add_assoc, step]; ring)
    (fun n => by simp) (fun n => nonneg _) N
  simpa using h

/-- Section 21 (`forgetting_is_fake_fun`): the identity again. -/
theorem forgetting_is_fake_fun (uncertainty learned created forgotten : ℕ → ℝ)
    (step : ∀ n, uncertainty (n + 1) = uncertainty n - learned n + created n + forgotten n)
    (N : ℕ) :
    ∑ n ∈ range N, learned n - ∑ n ∈ range N, forgotten n
      = (uncertainty 0 - uncertainty N) + ∑ n ∈ range N, created n := by
  rw [uncertainty_ledger uncertainty learned created forgotten step N]
  ring

/-- Sections 19 and 26 (`learner_keeps_pace_with_teacher`, proved twice
before, once in each file): gain zero, the teacher's learning is the
outside inflow. -/
theorem learner_keeps_pace_with_teacher (uA learnedA learnedB createdA : ℕ → ℝ)
    (stepA : ∀ n, uA (n + 1) = uA n - learnedA n + createdA n)
    (taught : ∀ n, createdA n ≤ learnedB n)
    (nonneg : ∀ n, 0 ≤ uA n) (N : ℕ) :
    ∑ n ∈ range N, learnedA n ≤ uA 0 + ∑ n ∈ range N, learnedB n := by
  have h := master_ledger_bound uA learnedA createdA learnedB 0 stepA
    (fun n => by simpa using taught n) nonneg N
  simpa using h

/-- Sections 19 and 26 (`finite_teacher_finite_learner`, which section 26
proved again as `still_teacher_closes_the_zone`). -/
theorem finite_teacher_finite_learner (uA learnedA learnedB createdA : ℕ → ℝ)
    (stepA : ∀ n, uA (n + 1) = uA n - learnedA n + createdA n)
    (taught : ∀ n, createdA n ≤ learnedB n)
    (nonneg : ∀ n, 0 ≤ uA n) (L : ℝ) (capped : ∀ N, ∑ n ∈ range N, learnedB n ≤ L)
    (N : ℕ) : ∑ n ∈ range N, learnedA n ≤ uA 0 + L := by
  have h := gain_below_one_freezes uA learnedA createdA learnedB 0 L (by norm_num) stepA
    (fun n => by simpa using taught n) nonneg capped N
  simpa using h

/-- Section 27 (`watching_a_still_person_runs_out`): a teacher who never
learns gives no outside inflow. -/
theorem watching_a_still_person_runs_out (uW learnedW learnedP createdW : ℕ → ℝ)
    (stepW : ∀ n, uW (n + 1) = uW n - learnedW n + createdW n)
    (taught : ∀ n, createdW n ≤ learnedP n)
    (still : ∀ n, learnedP n = 0)
    (nonneg : ∀ n, 0 ≤ uW n) (N : ℕ) :
    ∑ n ∈ range N, learnedW n ≤ uW 0 := by
  have h := finite_teacher_finite_learner uW learnedW learnedP createdW stepW taught nonneg 0
    (fun N => by simp [still]) N
  simpa using h

section bodies

variable {Body : Type*}

/-- Section 24 (`group_learning_is_finite`): `Φ` is the group's total gap,
no outside inflow. -/
theorem group_learning_is_finite (P : Finset Body) (gap learned created : ℕ → Body → ℝ)
    (k : ℝ) (step : ∀ t i, gap (t + 1) i = gap t i - learned t i + created t i)
    (fed : ∀ t, ∑ i ∈ P, created t i ≤ k * ∑ i ∈ P, learned t i)
    (nonneg : ∀ t i, 0 ≤ gap t i) (T : ℕ) :
    (1 - k) * ∑ t ∈ Finset.range T, ∑ i ∈ P, learned t i ≤ ∑ i ∈ P, gap 0 i := by
  have h := master_ledger_bound (fun t => ∑ i ∈ P, gap t i) (fun t => ∑ i ∈ P, learned t i)
    (fun t => ∑ i ∈ P, created t i) (fun _ => 0) k
    (fun t => by
      show ∑ i ∈ P, gap (t + 1) i = ∑ i ∈ P, gap t i - ∑ i ∈ P, learned t i
        + ∑ i ∈ P, created t i
      rw [← sum_sub_distrib, ← sum_add_distrib]
      exact sum_congr rfl (fun i _ => step t i))
    (fun t => by simpa using fed t) (fun t => sum_nonneg (fun i _ => nonneg t i)) T
  simpa using h

/-- Section 24 (`endless_group_needs_gain_one`): the endless-game theorem
with no outside inflow, so only the gain is left. -/
theorem endless_group_needs_gain_one (P : Finset Body) (gap learned created : ℕ → Body → ℝ)
    (k : ℝ) (step : ∀ t i, gap (t + 1) i = gap t i - learned t i + created t i)
    (fed : ∀ t, ∑ i ∈ P, created t i ≤ k * ∑ i ∈ P, learned t i)
    (nonneg : ∀ t i, 0 ≤ gap t i)
    (endless : ∀ B : ℝ, ∃ T, B < ∑ t ∈ Finset.range T, ∑ i ∈ P, learned t i) : 1 ≤ k := by
  have h := endless_needs_gain_or_ground (fun t => ∑ i ∈ P, gap t i)
    (fun t => ∑ i ∈ P, learned t i) (fun t => ∑ i ∈ P, created t i) (fun _ => 0) k
    (fun t => by
      show ∑ i ∈ P, gap (t + 1) i = ∑ i ∈ P, gap t i - ∑ i ∈ P, learned t i
        + ∑ i ∈ P, created t i
      rw [← sum_sub_distrib, ← sum_add_distrib]
      exact sum_congr rfl (fun i _ => step t i))
    (fun t => by simpa using fed t) (fun t => sum_nonneg (fun i _ => nonneg t i)) endless
  rcases h with h | h
  · exact h
  · obtain ⟨T, hT⟩ := h 0
    simp at hT

end bodies

end ledger

/-! ## 37. One threshold

Sections 9d, 10, 13, 15, 25 and 32 each prove "worth it exactly above a
critical value". They are one inequality: `n` uses, each worth `a > 0`,
against a one-off cost `u` and a floor. -/

section threshold

/-- The gate: listen, or keep, if the estimated net value is positive. It is
defined here, before the threshold, because the threshold grows out of it. -/
noncomputable def gate (est : ℝ) : ℝ := if 0 < est then 1 else 0

/-- The gate is open exactly on positive value. -/
theorem gate_open_iff (x : ℝ) : gate x = 1 ↔ 0 < x := by
  unfold gate
  split_ifs with h <;> simp [h]

/-- **Break-even, as the gate's switch point.** `n` uses worth `a` each, less
a one-off cost `u`, clear a floor exactly when the gate is open on the net
value `n·a − u − floor`, which is exactly when `n` passes `(u + floor) / a`.
The threshold is not a second principle: it is where the gate flips when the
value is linear in uses. -/
theorem break_even (n a u floor : ℝ) (ha : 0 < a) :
    floor < n * a - u ↔ (u + floor) / a < n := by
  have g : floor < n * a - u ↔ gate (n * a - u - floor) = 1 := by
    rw [gate_open_iff]
    constructor <;> intro h <;> linarith
  rw [g, gate_open_iff, div_lt_iff₀ ha]
  constructor <;> intro h <;> linarith

/-- Break-even, with "at least" in place of "more than". -/
theorem break_even_le (n a u floor : ℝ) (ha : 0 < a) :
    floor ≤ n * a - u ↔ (u + floor) / a ≤ n := by
  rw [div_le_iff₀ ha]
  constructor <;> intro h <;> linarith

def mdlGain (n saved upkeep : ℝ) : ℝ := n * saved - upkeep

/-- Section 10 (`pattern_nucleates_iff`). -/
theorem pattern_nucleates_iff (n saved upkeep floor : ℝ) (hs : 0 < saved) :
    floor < mdlGain n saved upkeep ↔ (upkeep + floor) / saved < n :=
  break_even n saved upkeep floor hs

/-- Section 13 (`shared_rule_nucleates_iff`): `n` is the uses summed over
tasks. -/
theorem shared_rule_nucleates_iff {Task : Type*} (T : Finset Task)
    (uses : Task → ℝ) (saved upkeep floor : ℝ) (hs : 0 < saved) :
    floor < mdlGain (∑ k ∈ T, uses k) saved upkeep ↔
      (upkeep + floor) / saved < ∑ k ∈ T, uses k :=
  break_even _ saved upkeep floor hs

/-- Section 13 (`meta_learning_pays_iff`): `n` is the number of tasks past
the first, `a` the shared structure. -/
theorem meta_learning_pays_iff (K : ℕ) (shared own upkeep : ℝ) (hsh : 0 < shared) :
    upkeep + shared + K * own < K * (shared + own) ↔ 1 + upkeep / shared < K := by
  have h := break_even ((K : ℝ) - 1) shared upkeep 0 hsh
  rw [add_zero] at h
  constructor
  · intro hl
    have := h.mp (by linarith)
    linarith
  · intro hr
    have := h.mpr (by linarith)
    linarith

/-- Section 15 (`symbol_grounds_iff`): `n` is the bite rate, `a` the bits a
cast is worth. -/
theorem symbol_grounds_iff (casts biteRate saved upkeep floor : ℝ)
    (hc : 0 < casts) (hs : 0 < saved) :
    floor < mdlGain (casts * biteRate) saved upkeep ↔
      (upkeep + floor) / (casts * saved) < biteRate := by
  have e : mdlGain (casts * biteRate) saved upkeep = biteRate * (casts * saved) - upkeep := by
    unfold mdlGain; ring
  rw [e]
  exact break_even biteRate (casts * saved) upkeep floor (mul_pos hc hs)

/-- Section 15 (`rule_beats_context_iff`): `a` is what a rule saves per use
over re-reading the context. -/
theorem rule_beats_context_iff (n perUse ruleUse upkeep : ℝ) (h : ruleUse < perUse) :
    upkeep + n * ruleUse < n * perUse ↔ upkeep / (perUse - ruleUse) < n := by
  have b := break_even n (perUse - ruleUse) upkeep 0 (by linarith)
  rw [add_zero] at b
  rw [← b]
  constructor <;> intro h' <;> linarith

/-- Section 25 (`split_casts_bar`): the same bar, with the casts shared out
over `V` symbols. -/
theorem split_casts_bar (C V b saved upkeep floor : ℝ)
    (hC : 0 < C) (hV : 0 < V) (hs : 0 < saved) :
    floor < mdlGain (C / V * b) saved upkeep ↔
      V * (upkeep + floor) / (C * saved) < b := by
  have ha : 0 < C * saved / V := div_pos (mul_pos hC hs) hV
  have e : mdlGain (C / V * b) saved upkeep = b * (C * saved / V) - upkeep := by
    unfold mdlGain; ring
  have e2 : V * (upkeep + floor) / (C * saved) = (upkeep + floor) / (C * saved / V) := by
    field_simp
  rw [e, e2]
  exact break_even b _ upkeep floor ha

/-- Section 32 (`spot_checks_deter_lies`): `n` is the check rate, `a` the
value of being trusted, `u` the gain from a lie. -/
theorem spot_checks_deter_lies (b q F : ℝ) (hF : 0 < F) :
    b - q * F ≤ 0 ↔ b / F ≤ q := by
  have h := break_even_le q F b 0 hF
  rw [add_zero] at h
  rw [← h]
  constructor <;> intro h' <;> linarith

/-- Section 9d, in its usual form (Nowak's `w > c / b`): cooperation holds
when the chance of another round, as the uses, clears the cost. -/
theorem reciprocity_threshold (b c w : ℝ) (hb : 0 < b) :
    c ≤ w * b ↔ c / b ≤ w := by
  have h := break_even_le w b c 0 hb
  rw [add_zero] at h
  rw [← h]
  constructor <;> intro h' <;> linarith

end threshold

/-! ## 38. One gate

The trust gate (section 31), keep-or-drop over candidate categories (13), the
shortest two-part code (18) and gated broadcast (31) are one theorem: given
items with net values, keeping exactly those with positive value beats every
weighting of them between 0 and 1. And section 37's threshold is the gate's
switch: a rule is kept exactly when the gate is open on its net gain. -/

section gate

/-- What the gate keeps of a value `v` is `max 0 v`: all of it, or nothing. -/
theorem gate_mul_self (v : ℝ) : gate v * v = max 0 v := by
  unfold gate
  split_ifs with h
  · rw [one_mul, max_eq_right h.le]
  · push_neg at h
    rw [zero_mul, max_eq_left h]

/-- **Keep what pays.** For any items `S` with net values `v`, and any way of
weighting them between 0 and 1, the gate earns at least as much. -/
theorem keep_what_pays_is_best {ι : Type*} (S : Finset ι) (v w : ι → ℝ)
    (hw0 : ∀ i, 0 ≤ w i) (hw1 : ∀ i, w i ≤ 1) :
    ∑ i ∈ S, w i * v i ≤ ∑ i ∈ S, gate (v i) * v i := by
  apply sum_le_sum
  intro i _
  rw [gate_mul_self]
  rcases le_total 0 (v i) with hv | hv
  · rw [max_eq_right hv]; nlinarith [hw1 i]
  · rw [max_eq_left hv]; nlinarith [hw0 i]

/-- The gate's total is the total of the items that pay. -/
theorem gated_sum_is_kept_sum {ι : Type*} (S : Finset ι) (v : ι → ℝ) :
    ∑ i ∈ S, gate (v i) * v i = ∑ i ∈ S.filter (fun i => 0 < v i), v i := by
  rw [sum_filter]
  apply sum_congr rfl
  intro i _
  unfold gate
  split_ifs <;> simp

/-- The bridge between sections 37 and 38: a pattern is kept as a rule
exactly when the gate is open on its gain above the floor. Nucleation and the
trust gate are the same switch. -/
theorem nucleation_is_the_gate (n saved upkeep floor : ℝ) (hs : 0 < saved) :
    gate (mdlGain n saved upkeep - floor) = 1 ↔ (upkeep + floor) / saved < n := by
  rw [← pattern_nucleates_iff n saved upkeep floor hs]
  unfold gate
  split_ifs with h
  · simp only [true_iff]; linarith
  · simp only [zero_ne_one, false_iff]; linarith

/-! ### Corollaries -/

/-- Section 31 (`gate_never_hurts`): the weighting that ignores everything. -/
theorem gate_never_hurts (v : ℝ) : 0 ≤ gate v * v := by
  rw [gate_mul_self]; exact le_max_left _ _

/-- Section 31 (`gate_is_best_trust`): one item. -/
theorem gate_is_best_trust (v w : ℝ) (hw0 : 0 ≤ w) (hw1 : w ≤ 1) : w * v ≤ gate v * v := by
  have h := keep_what_pays_is_best ({()} : Finset Unit) (fun _ => v) (fun _ => w)
    (fun _ => hw0) (fun _ => hw1)
  simpa using h

/-- Section 13 (`discovered_beats_handpicked`): a hand-picked library is the
weighting that is 1 on the picked items and 0 elsewhere. -/
theorem discovered_beats_handpicked {Category : Type*} (S A : Finset Category)
    (hA : A ⊆ S) (net : Category → ℝ) :
    ∑ c ∈ A, net c ≤ ∑ c ∈ S.filter (fun c => 0 < net c), net c := by
  classical
  have h := keep_what_pays_is_best S net (fun c => if c ∈ A then 1 else 0)
    (fun c => by split_ifs <;> norm_num) (fun c => by split_ifs <;> norm_num)
  rw [gated_sum_is_kept_sum] at h
  have e : ∑ c ∈ S, (if c ∈ A then (1 : ℝ) else 0) * net c = ∑ c ∈ A, net c := by
    simp only [ite_mul, one_mul, zero_mul]
    rw [← sum_filter, filter_mem_eq_inter, inter_eq_right.mpr hA]
  rw [e] at h
  exact h

/-- Section 18 (`keep_or_drop_minimizes_code_length`). -/
theorem keep_or_drop_minimizes_code_length {Rule : Type*} (S A : Finset Rule)
    (hA : A ⊆ S) (base : ℝ) (saves cost : Rule → ℝ) :
    base - ∑ c ∈ S.filter (fun c => 0 < saves c - cost c), (saves c - cost c)
      ≤ base - ∑ c ∈ A, (saves c - cost c) := by
  have h := discovered_beats_handpicked S A hA (fun c => saves c - cost c)
  linarith

/-- Section 31 (`gated_broadcast_never_hurts`). -/
theorem gated_broadcast_never_hurts {Listener : Type*} (A B : Finset Listener) (hAB : A ⊆ B)
    (v : Listener → ℝ) :
    ∑ l ∈ A, gate (v l) * v l ≤ ∑ l ∈ B, gate (v l) * v l :=
  sum_le_sum_of_subset_of_nonneg hAB (fun l _ _ => gate_never_hurts (v l))

/-- Sections 24 and 31 together (`gated_judge_keeps_gain`): a gated partner
adds a non-negative amount to the loop gain, so it can never move a listener
from the endless side of `endless_needs_gain_or_ground` to the freezing
side. -/
theorem gated_judge_keeps_gain (gW k v : ℝ) (hW : 1 ≤ gW) (hk : 0 ≤ k) :
    1 ≤ gW + k * (gate v * v) := by
  have := mul_nonneg hk (gate_never_hurts v)
  linarith

end gate

/-! ## 39. Grounded bits per check

The quantity the coordinator's question pointed at. A check is a yes/no
question put to the world. Learning that is grounded is learning that came
through checks. So the rate that matters is grounded bits per check, and it
links sections 31 (channel cap), 33 (blind search) and 36 (the ledger).

* Any yes/no check carries at most one bit: telling `N` things apart takes
  `k` checks with `N ≤ 2 ^ k` (`yes_no_checks_carry_at_most_one_bit`).
* A blind check ("is it this one?") carries far less: telling `N` things
  apart takes `k` checks with `N ≤ k + 1` (`blind_checks_carry_little`).
* In general, at `ρ` grounded bits a check, `H` bits take at least `H / ρ`
  checks (`checks_needed`); section 31's channel cap is the case `ρ = cap`.

The gap between `log₂ N` and `N - 1` is what structure, and a partner's true
hint (section 33's `true_hint_bounds_search`), buy. -/

section bits

variable {N : ℕ}

/-- The answers seen after `i` checks when `x` is the truth. `ask h` is the
yes/no question the learner puts to the world after answers `h`. Adaptive,
any question at all. -/
def transcript (ask : List Bool → Fin N → Bool) (x : Fin N) : ℕ → List Bool
  | 0 => []
  | i + 1 => transcript ask x i ++ [ask (transcript ask x i) x]

theorem transcript_length (ask : List Bool → Fin N → Bool) (x : Fin N) (i : ℕ) :
    (transcript ask x i).length = i := by
  induction i with
  | zero => rfl
  | succ i ih => simp [transcript, ih]

/-- A learner has told the `N` candidates apart after `k` checks when no two
of them give the same answers. -/
def Identifies (ask : List Bool → Fin N → Bool) (k : ℕ) : Prop :=
  Function.Injective (fun x => transcript ask x k)

/-- **A yes/no check carries at most one bit.** Any strategy, however
adaptive, that tells `N` candidates apart in `k` checks has `N ≤ 2 ^ k`. -/
theorem yes_no_checks_carry_at_most_one_bit (ask : List Bool → Fin N → Bool) (k : ℕ)
    (h : Identifies ask k) : N ≤ 2 ^ k := by
  let f : Fin N → List.Vector Bool k := fun x => ⟨transcript ask x k, transcript_length ask x k⟩
  have hf : Function.Injective f := by
    intro x y hxy
    apply h
    exact congrArg Subtype.val hxy
  have := Fintype.card_le_of_injective f hf
  simpa using this

/-- A blind check asks only "is it this one?". -/
def blind (next : List Bool → Fin N) : List Bool → Fin N → Bool :=
  fun h y => decide (next h = y)

/-- Until a blind search hits, every answer is "no". -/
theorem blind_noes (next : List Bool → Fin N) (x : Fin N) (k : ℕ)
    (miss : ∀ j < k, next (List.replicate j false) ≠ x) :
    transcript (blind next) x k = List.replicate k false := by
  induction k with
  | zero => rfl
  | succ k ih =>
    have e := ih (fun j hj => miss j (by omega))
    simp only [transcript, e, List.replicate_succ', blind]
    congr
    simpa using miss k (by omega)

/-- **A blind check carries little.** A blind strategy that tells `N`
candidates apart in `k` checks has `N ≤ k + 1`: the candidates it never
names all answer "no" every time, so at most one of them can be left over.
Section 33's `blind_search_misses` is the same count. -/
theorem blind_checks_carry_little (next : List Bool → Fin N) (k : ℕ)
    (h : Identifies (blind next) k) : N ≤ k + 1 := by
  classical
  let named : Finset (Fin N) := (range k).image (fun i => next (List.replicate i false))
  have hnamed : named.card ≤ k := card_image_le.trans (card_range k).le
  have hrest : (univ \ named).card ≤ 1 := by
    rw [card_le_one]
    intro x hx y hy
    have hx' : ∀ j < k, next (List.replicate j false) ≠ x := fun j hj heq =>
      (mem_sdiff.mp hx).2 (mem_image.mpr ⟨j, mem_range.mpr hj, heq⟩)
    have hy' : ∀ j < k, next (List.replicate j false) ≠ y := fun j hj heq =>
      (mem_sdiff.mp hy).2 (mem_image.mpr ⟨j, mem_range.mpr hj, heq⟩)
    apply h
    show transcript (blind next) x k = transcript (blind next) y k
    rw [blind_noes next x k hx', blind_noes next y k hy']
  have hsplit := card_sdiff_add_card_eq_card (subset_univ named)
  rw [card_univ, Fintype.card_fin] at hsplit
  omega

/-- **Checks needed.** If each check yields at most `ρ` grounded bits and
the learner must learn `H`, it needs at least `H / ρ` checks. -/
theorem checks_needed (L : ℕ → ℝ) (ρ H : ℝ) (hρ : 0 < ρ) (rate : ∀ t, L t ≤ ρ) (T : ℕ)
    (learned : H ≤ ∑ t ∈ range T, L t) : H / ρ ≤ T := by
  rw [div_le_iff₀ hρ]
  calc H ≤ ∑ t ∈ range T, L t := learned
    _ ≤ ∑ _t ∈ range T, ρ := sum_le_sum (fun t _ => rate t)
    _ = T * ρ := by rw [sum_const, card_range, nsmul_eq_mul]

/-- Section 31 (`channel_caps_teaching`): the same bound read the other way,
with trust between 0 and 1 and `ρ = cap`. -/
theorem channel_caps_teaching (w s : ℕ → ℝ) (cap : ℝ) (hw0 : ∀ t, 0 ≤ w t) (hw1 : ∀ t, w t ≤ 1)
    (hs0 : ∀ t, 0 ≤ s t) (hcap : ∀ t, s t ≤ cap) (T : ℕ) :
    ∑ t ∈ Finset.range T, w t * s t ≤ T * cap := by
  calc ∑ t ∈ Finset.range T, w t * s t ≤ ∑ _t ∈ Finset.range T, cap :=
        sum_le_sum (fun t _ => by nlinarith [hw0 t, hw1 t, hs0 t, hcap t])
    _ = T * cap := by rw [sum_const, card_range, nsmul_eq_mul]

/-- And the ledger in bits per check: a learner whose only inflow is checks
at `ρ` grounded bits each, with gain `k < 1`, has learned at most
`(Φ₀ + T ρ) / (1 - k)` after `T` checks. The endless game needs `k ≥ 1` or
checks that never stop paying. -/
theorem grounded_ledger (Φ L C : ℕ → ℝ) (k ρ : ℝ) (hk : k < 1)
    (step : ∀ t, Φ (t + 1) = Φ t - L t + C t)
    (fed : ∀ t, C t ≤ k * L t + ρ) (nonneg : ∀ t, 0 ≤ Φ t) (T : ℕ) :
    ∑ t ∈ range T, L t ≤ (Φ 0 + T * ρ) / (1 - k) := by
  have h1k : 0 < 1 - k := by linarith
  rw [le_div_iff₀ h1k]
  have h := master_ledger_bound Φ L C (fun _ => ρ) k step fed nonneg T
  rw [sum_const, card_range, nsmul_eq_mul] at h
  linarith

end bits

/-! ## 40. Landauer, as a stated assumption

Nothing in this section is a fact about physics proved in Lean. Landauer's
principle (1961), that erasing one bit at temperature `T` dissipates at
least `k_B T ln 2`, enters as a hypothesis, `landauer`, on each check. A
second hypothesis, `erases`, says each check ends by erasing at least `b`
bits (resetting the register that held the answer). That one is about the
hardware, not about logic: a reversible computer can in principle check
without erasing, so `b` may be zero. Physical constants are parameters
(`kB`, `ln2`), so no analysis is imported. -/

section landauer

/-- The energy floor of erasing one bit at temperature `temp`. -/
def bitCost (kB temp ln2 : ℝ) : ℝ := kB * temp * ln2

/-- Under the two assumptions, the energy of `K` checks is at least linear in
`K`. -/
theorem energy_linear_in_checks (energy erased : ℕ → ℝ) (kB temp ln2 b : ℝ)
    (hcost : 0 ≤ bitCost kB temp ln2)
    (landauer : ∀ t, bitCost kB temp ln2 * erased t ≤ energy t)
    (erases : ∀ t, b ≤ erased t) (K : ℕ) :
    K * b * bitCost kB temp ln2 ≤ ∑ t ∈ range K, energy t := by
  calc (K : ℝ) * b * bitCost kB temp ln2 = ∑ _t ∈ range K, bitCost kB temp ln2 * b := by
        rw [sum_const, card_range, nsmul_eq_mul]; ring
    _ ≤ ∑ t ∈ range K, energy t :=
        sum_le_sum (fun t _ => (mul_le_mul_of_nonneg_left (erases t) hcost).trans (landauer t))

/-- Blind search: telling `N` things apart with blind checks costs energy
linear in `N`, under the assumptions. -/
theorem blind_search_energy (next : List Bool → Fin N) (k : ℕ)
    (h : Identifies (blind next) k) (energy erased : ℕ → ℝ) (kB temp ln2 b : ℝ)
    (hb : 0 ≤ b) (hcost : 0 ≤ bitCost kB temp ln2)
    (landauer : ∀ t, bitCost kB temp ln2 * erased t ≤ energy t)
    (erases : ∀ t, b ≤ erased t) :
    ((N : ℝ) - 1) * b * bitCost kB temp ln2 ≤ ∑ t ∈ range k, energy t := by
  have hk : (N : ℝ) - 1 ≤ k := by
    have := blind_checks_carry_little next k h
    have : (N : ℝ) ≤ k + 1 := by exact_mod_cast this
    linarith
  have hE := energy_linear_in_checks energy erased kB temp ln2 b hcost landauer erases k
  have : ((N : ℝ) - 1) * b * bitCost kB temp ln2 ≤ k * b * bitCost kB temp ln2 := by
    apply mul_le_mul_of_nonneg_right _ hcost
    exact mul_le_mul_of_nonneg_right hk hb
  linarith

/-- Structured search: with yes/no checks the count is only `k ≥ log₂ N`
(`N ≤ 2 ^ k`), so the same assumptions give a floor of `k b k_B T ln 2`
with `2 ^ k ≥ N`: logarithmic in `N`. The linear floor is a floor on checks;
it is linear in `N` only when the checks are blind. -/
theorem structured_search_energy (ask : List Bool → Fin N → Bool) (k : ℕ)
    (h : Identifies ask k) (energy erased : ℕ → ℝ) (kB temp ln2 b : ℝ)
    (hcost : 0 ≤ bitCost kB temp ln2)
    (landauer : ∀ t, bitCost kB temp ln2 * erased t ≤ energy t)
    (erases : ∀ t, b ≤ erased t) :
    N ≤ 2 ^ k ∧ k * b * bitCost kB temp ln2 ≤ ∑ t ∈ range k, energy t :=
  ⟨yes_no_checks_carry_at_most_one_bit ask k h,
    energy_linear_in_checks energy erased kB temp ln2 b hcost landauer erases k⟩

/-- Colder is cheaper: the floor per bit rises with temperature. -/
theorem colder_is_cheaper (kB ln2 t₁ t₂ : ℝ) (hkB : 0 ≤ kB) (hln : 0 ≤ ln2) (ht : t₁ ≤ t₂) :
    bitCost kB t₁ ln2 ≤ bitCost kB t₂ ln2 := by
  unfold bitCost
  have := mul_le_mul_of_nonneg_left ht hkB
  exact mul_le_mul_of_nonneg_right this hln

/-- Keep-or-drop under the same assumption: dropping a memory of `m` bits
erases them, so it costs at least `m k_B T ln 2`. Keeping it, or moving it to
slower storage, erases nothing now: it postpones the cost, it does not
cancel it, and it pays upkeep instead (sections 10 and 18). -/
theorem dropping_costs_energy (m kB temp ln2 energy : ℝ)
    (landauer : bitCost kB temp ln2 * m ≤ energy) (hcost : 0 < bitCost kB temp ln2)
    (hm : 0 < m) : 0 < energy :=
  lt_of_lt_of_le (mul_pos hcost hm) landauer

end landauer

/-! ## 41. A divergence of a thing from itself is zero

`passing_teaches_the_judge_nothing` (section 19) and
`independent_talk_carries_no_ground` (section 31) were proved separately.
Both say a divergence of a distribution from itself is zero. Here it is once,
for any `f` with `f 1 = 0`: the KL divergence is the case `f = Real.log`,
and every f-divergence (total variation, χ², Hellinger) is another. -/

section divergence

/-- Every f-divergence of a distribution from itself is zero. -/
theorem divergence_from_self {Msg : Type*} [Fintype Msg] (f : ℝ → ℝ) (hf : f 1 = 0)
    (p q : Msg → ℝ) (same : ∀ m, p m = q m) :
    ∑ m, p m * f (p m / q m) = 0 := by
  apply sum_eq_zero
  intro m _
  rw [same m]
  by_cases h : q m = 0
  · simp [h]
  · rw [div_self h, hf, mul_zero]

/-- Section 19 (`passing_teaches_the_judge_nothing`). -/
theorem passing_teaches_the_judge_nothing {Msg : Type*} [Fintype Msg]
    (machine person : Msg → ℝ) (same : ∀ m, machine m = person m) :
    ∑ m, machine m * Real.log (machine m / person m) = 0 :=
  divergence_from_self Real.log Real.log_one machine person same

/-- Section 31 (`independent_talk_carries_no_ground`): the joint over
message and world, against the product, on pairs. -/
theorem independent_talk_carries_no_ground {Msg World : Type*} [Fintype Msg] [Fintype World]
    (joint : Msg → World → ℝ) (pm : Msg → ℝ) (pw : World → ℝ)
    (indep : ∀ m x, joint m x = pm m * pw x) :
    ∑ m, ∑ x, joint m x * Real.log (joint m x / (pm m * pw x)) = 0 := by
  have h := divergence_from_self Real.log Real.log_one (fun mx : Msg × World => joint mx.1 mx.2)
    (fun mx => pm mx.1 * pw mx.2) (fun mx => indep mx.1 mx.2)
  rw [← h, Fintype.sum_prod_type]

end divergence

/-! ## 42. One tree: the threshold folds in, the ledger needs one law

Can the ledger, the threshold and the gate grow from one root? Two of the
three do. Section 37's `break_even` is now proved from the gate: the
threshold is the gate's switch point. The gate and the ledger join in one
trunk theorem about one agent: it keeps what pays, and what it keeps is paid
into its ledger. Both earlier masters come back out of the trunk.

The split that is forced: the gate holds in every world (it is arithmetic),
but the ledger's bound needs a law about the world, that the account `Φ` is
only drawn down by learning and never goes below zero. Keep-what-pays alone
cannot supply that law (`ledger_needs_a_world_law`). So the tree has one
root, keep what pays, planted in one law, an account that cannot be
overdrawn. -/

section tree

/-- **The trunk.** An offer of value `v t` arrives each step. The gate keeps
it or drops it, and what is kept is learned, drawn from the potential `Φ`.
Then, with gain `k ≤ 1`, every other policy `w` between 0 and 1 learns no
more than the gate, and the gate learns no more than the ledger allows. -/
theorem keep_what_pays_into_the_ledger (Φ v C E w : ℕ → ℝ) (k : ℝ) (hk : k ≤ 1)
    (hw0 : ∀ t, 0 ≤ w t) (hw1 : ∀ t, w t ≤ 1)
    (step : ∀ t, Φ (t + 1) = Φ t - gate (v t) * v t + C t)
    (fed : ∀ t, C t ≤ k * (gate (v t) * v t) + E t) (nonneg : ∀ t, 0 ≤ Φ t) (T : ℕ) :
    (1 - k) * ∑ t ∈ range T, w t * v t ≤ (1 - k) * ∑ t ∈ range T, gate (v t) * v t ∧
      (1 - k) * ∑ t ∈ range T, gate (v t) * v t ≤ Φ 0 + ∑ t ∈ range T, E t :=
  ⟨mul_le_mul_of_nonneg_left (keep_what_pays_is_best _ v w hw0 hw1) (by linarith),
    master_ledger_bound Φ (fun t => gate (v t) * v t) C E k step fed nonneg T⟩

/-- The gate, back out of the trunk: one step, a potential that is topped up
by exactly what is kept, gain zero. -/
theorem gate_from_the_trunk (v w : ℝ) (hw0 : 0 ≤ w) (hw1 : w ≤ 1) : w * v ≤ gate v * v := by
  have h := (keep_what_pays_into_the_ledger (fun _ => gate v * v) (fun _ => v)
    (fun _ => gate v * v) (fun _ => gate v * v) (fun _ => w) 0 (by norm_num)
    (fun _ => hw0) (fun _ => hw1) (fun _ => by ring) (fun _ => by simp)
    (fun _ => gate_never_hurts v) 1).1
  simpa using h

/-- The ledger, back out of the trunk, for learning that is never negative:
when every offer is worth taking, the gate takes all of it. -/
theorem ledger_from_the_trunk (Φ L C E : ℕ → ℝ) (k : ℝ) (hk : k ≤ 1) (hL : ∀ t, 0 ≤ L t)
    (step : ∀ t, Φ (t + 1) = Φ t - L t + C t)
    (fed : ∀ t, C t ≤ k * L t + E t) (nonneg : ∀ t, 0 ≤ Φ t) (T : ℕ) :
    (1 - k) * ∑ t ∈ range T, L t ≤ Φ 0 + ∑ t ∈ range T, E t := by
  have e : ∀ t, gate (L t) * L t = L t := fun t => by
    rw [gate_mul_self, max_eq_right (hL t)]
  have h := (keep_what_pays_into_the_ledger Φ L C E (fun _ => 1) k hk
    (fun _ => zero_le_one) (fun _ => le_rfl) (fun t => by rw [e]; exact step t)
    (fun t => by rw [e]; exact fed t) nonneg T).2
  simpa only [e] using h

/-- **Where the split is forced.** A learner that keeps exactly what pays,
with an account that never goes negative, can still learn without bound if
nothing ties the account to the learning. Here every offer is worth one bit,
the gate keeps all of them, the account stays at zero, and learning passes
every bound. So the ledger's bound is not a consequence of keep-what-pays:
it needs the conservation law `step`, a fact about the world. -/
theorem ledger_needs_a_world_law :
    ∃ Φ v : ℕ → ℝ, (∀ t, 0 ≤ Φ t) ∧ (∀ t, gate (v t) * v t = 1) ∧
      ∀ B : ℝ, ∃ T : ℕ, B < ∑ t ∈ range T, gate (v t) * v t := by
  have g : gate 1 * 1 = 1 := by norm_num [gate]
  refine ⟨fun _ => 0, fun _ => 1, fun _ => le_rfl, fun _ => g, ?_⟩
  intro B
  obtain ⟨T, hT⟩ := exists_nat_gt B
  refine ⟨T, ?_⟩
  simp only [g, sum_const, card_range, nsmul_eq_mul, mul_one]
  exact hT

/-- The second, smaller split: the trunk never unlearns. What the gate keeps
is never negative, so the ledger comes back out of the trunk only for
non-negative learning. The general ledger of section 36 also allows negative
steps (unlearning), which a gated learner never takes. -/
theorem trunk_never_unlearns (v : ℝ) : 0 ≤ gate v * v := gate_never_hurts v

end tree

/-! ## 43. Separate senses freeze where a shared ledger keeps learning

Two senses, `A` and `B` (sight and sound, or two encoders). With separate
ledgers, each sense has its own prediction space and can learn only its own
statistics, down to its own floor. A shared ledger predicts the pair, and its
floor is lower by the cross-sense mutual information `I`: what one sense says
about the other. So separate ledgers can both sit in a dark room, with no fun
left, while a shared ledger at the same moment still has exactly `I` to
learn. The condition is `I > 0`. When the senses are independent, `I = 0` and
the shared ledger is frozen too.

Proved: the ledger statements, that `I` is never negative (Gibbs), that it is
exactly the floor gap when the floors are the entropies (the chain rule),
and that it is zero for independent senses. Not proved: that a real encoder
reaches these floors. -/

section senses

/-- Gibbs' inequality: the divergence of `p` from any `q` with total at most
one is never negative. -/
theorem gibbs {α : Type*} [Fintype α] (p q : α → ℝ) (hp : ∀ a, 0 < p a) (hq : ∀ a, 0 < q a)
    (hp1 : ∑ a, p a = 1) (hq1 : ∑ a, q a ≤ 1) :
    0 ≤ ∑ a, p a * Real.log (p a / q a) := by
  have h : ∀ a, p a * Real.log (q a / p a) ≤ q a - p a := by
    intro a
    have hl := Real.log_le_sub_one_of_pos (div_pos (hq a) (hp a))
    have hne : p a ≠ 0 := (hp a).ne'
    calc p a * Real.log (q a / p a) ≤ p a * (q a / p a - 1) :=
          mul_le_mul_of_nonneg_left hl (hp a).le
      _ = q a - p a := by field_simp
  have e : ∀ a, p a * Real.log (p a / q a) = -(p a * Real.log (q a / p a)) := by
    intro a
    rw [show p a / q a = (q a / p a)⁻¹ by rw [inv_div], Real.log_inv]
    ring
  simp only [e, sum_neg_distrib]
  have hs := sum_le_sum (fun a (_ : a ∈ (univ : Finset α)) => h a)
  rw [sum_sub_distrib] at hs
  linarith

/-- **The shared code never loses.** The extra surprise paid by predicting
the senses separately (any product model `pa × pb`) rather than jointly is
never negative. -/
theorem separate_models_pay_extra {A B : Type*} [Fintype A] [Fintype B]
    (joint : A × B → ℝ) (pa : A → ℝ) (pb : B → ℝ) (hj : ∀ x, 0 < joint x)
    (hpa : ∀ a, 0 < pa a) (hpb : ∀ b, 0 < pb b) (hj1 : ∑ x, joint x = 1)
    (ha1 : ∑ a, pa a = 1) (hb1 : ∑ b, pb b = 1) :
    0 ≤ ∑ x, joint x * Real.log (joint x / (pa x.1 * pb x.2)) := by
  apply gibbs joint (fun x => pa x.1 * pb x.2) hj (fun x => mul_pos (hpa x.1) (hpb x.2)) hj1
  rw [Fintype.sum_prod_type]
  simp only [← mul_sum, hb1, mul_one, ha1, le_refl]

/-- **The floor gap is the mutual information** (the chain rule, proved).
With `pa` and `pb` the true marginals, the divergence of the joint from the
product of marginals equals the separate floors (entropies) minus the shared
floor: `H(A) + H(B) − H(A,B)`. -/
theorem floor_gap_is_mutual_information {A B : Type*} [Fintype A] [Fintype B]
    (joint : A × B → ℝ) (pa : A → ℝ) (pb : B → ℝ) (hj : ∀ x, 0 < joint x)
    (hpa : ∀ a, 0 < pa a) (hpb : ∀ b, 0 < pb b)
    (margA : ∀ a, ∑ b, joint (a, b) = pa a) (margB : ∀ b, ∑ a, joint (a, b) = pb b) :
    ∑ x, joint x * Real.log (joint x / (pa x.1 * pb x.2))
      = (-∑ a, pa a * Real.log (pa a)) + (-∑ b, pb b * Real.log (pb b))
        - (-∑ x, joint x * Real.log (joint x)) := by
  have e : ∀ x : A × B, joint x * Real.log (joint x / (pa x.1 * pb x.2))
      = joint x * Real.log (joint x) - joint x * Real.log (pa x.1)
        - joint x * Real.log (pb x.2) := by
    intro x
    rw [Real.log_div (hj x).ne' (mul_pos (hpa x.1) (hpb x.2)).ne',
      Real.log_mul (hpa x.1).ne' (hpb x.2).ne']
    ring
  have hA : ∑ x : A × B, joint x * Real.log (pa x.1) = ∑ a, pa a * Real.log (pa a) := by
    rw [Fintype.sum_prod_type]
    exact sum_congr rfl (fun a _ => by
      show ∑ b, joint (a, b) * Real.log (pa a) = _
      rw [← sum_mul, margA a])
  have hB : ∑ x : A × B, joint x * Real.log (pb x.2) = ∑ b, pb b * Real.log (pb b) := by
    rw [Fintype.sum_prod_type, sum_comm]
    exact sum_congr rfl (fun b _ => by
      show ∑ a, joint (a, b) * Real.log (pb b) = _
      rw [← sum_mul, margB b])
  simp only [e, sum_sub_distrib, hA, hB]
  ring

/-- Independent senses carry no shared structure: when the joint is the
product of the marginals, the mutual information is zero (section 41's
divergence of a thing from itself). -/
theorem independent_senses_share_nothing {A B : Type*} [Fintype A] [Fintype B]
    (joint : A × B → ℝ) (pa : A → ℝ) (pb : B → ℝ) (indep : ∀ x, joint x = pa x.1 * pb x.2) :
    ∑ x, joint x * Real.log (joint x / (pa x.1 * pb x.2)) = 0 :=
  divergence_from_self Real.log Real.log_one joint (fun x => pa x.1 * pb x.2) indep

/-- **Separate ledgers sit in a dark room.** Each sense's surprise has reached
its own floor, so neither earns any more fun, however long it runs. -/
theorem separate_ledgers_freeze (sA sB : ℕ → ℝ) (fA fB : ℝ)
    (atA : ∀ n, fA ≤ sA n) (atB : ∀ n, fB ≤ sB n) (frozenA : sA 0 = fA) (frozenB : sB 0 = fB)
    (N : ℕ) :
    ∑ n ∈ range N, (sA n - sA (n + 1)) ≤ 0 ∧ ∑ n ∈ range N, (sB n - sB (n + 1)) ≤ 0 := by
  have h1 := fun_bounded_by_resolvable_surprise sA fA atA N
  have h2 := fun_bounded_by_resolvable_surprise sB fB atB N
  constructor <;> linarith

/-- **A shared ledger at the same moment keeps learning.** It starts where the
separate ones stopped (surprise `fA + fB`, the product code), and its floor
is lower by the mutual information `I`. A shared learner that reaches its
floor earns exactly `I` of fun. -/
theorem shared_ledger_keeps_learning (s : ℕ → ℝ) (fA fB I : ℝ) (N : ℕ)
    (start : s 0 = fA + fB) (reach : s N = fA + fB - I) :
    ∑ n ∈ range N, (s n - s (n + 1)) = I := by
  rw [sum_range_sub', start, reach]
  ring

/-- And never more than `I`: binding the senses unlocks exactly the shared
structure, no more. So the shared ledger beats the separate ones exactly when
`I > 0`; with independent senses it sits in the same dark room. -/
theorem shared_ledger_gains_at_most (s : ℕ → ℝ) (fA fB I : ℝ) (start : s 0 = fA + fB)
    (atFloor : ∀ n, fA + fB - I ≤ s n) (N : ℕ) :
    ∑ n ∈ range N, (s n - s (n + 1)) ≤ I := by
  have h := fun_bounded_by_resolvable_surprise s (fA + fB - I) atFloor N
  rw [start] at h
  linarith

/-- Binding is nucleation. A shared prediction space costs `upkeep` (a bigger
model) and saves `I` bits on every one of `n` uses. It is worth building
exactly when `n` passes `(upkeep + floor) / I`: section 37's threshold, so the
gate decides it too. -/
theorem shared_space_nucleates_iff (n I upkeep floor : ℝ) (hI : 0 < I) :
    floor < n * I - upkeep ↔ (upkeep + floor) / I < n :=
  break_even n I upkeep floor hI

/-! ### The Turing test, sense by sense

Section 19 showed a judge learns nothing from a machine whose messages match
a person's. Here is the catch: matching each sense separately is not matching
the pair. A machine can pass every separate judge, and still fail a judge
who binds the senses. -/

/-- The person: two senses that always agree (say, lips and voice). -/
noncomputable def person (x : Bool × Bool) : ℝ := if x.1 = x.2 then 1 / 2 else 0

/-- The machine: each sense right on its own, but the two independent. -/
noncomputable def machine (_ : Bool × Bool) : ℝ := 1 / 4

/-- Each sense alone looks the same: both give each value half the time. -/
theorem senses_match_one_at_a_time :
    (∀ a : Bool, ∑ b, person (a, b) = ∑ b, machine (a, b)) ∧
      (∀ b : Bool, ∑ a, person (a, b) = ∑ a, machine (a, b)) := by
  constructor
  · intro a
    cases a <;> simp [person, machine] <;> norm_num
  · intro b
    cases b <;> simp [person, machine] <;> norm_num

/-- **The bound judge still learns.** Watching the person, a judge who
predicts the pair gains `log 2 > 0` of evidence per sample against the
machine, while a judge of either sense alone gains nothing (section 19).
So the game stays open for a judge who keeps binding more senses. -/
theorem bound_judge_still_learns :
    ∑ x : Bool × Bool, person x * Real.log (person x / machine x) = Real.log 2 ∧
      0 < Real.log 2 := by
  refine ⟨?_, Real.log_pos (by norm_num)⟩
  rw [Fintype.sum_prod_type]
  simp [person, machine]
  norm_num

end senses

/-! ## 44. The Turing test is a game: its Nash equilibrium, and why it is stuck

The imitation game as a two-player, zero-sum game. Messages come from a
finite set `M`. The person sends with distribution `p`. The machine picks a
distribution `q`. The judge picks a test `D : M → [0, 1]`, the chance of
saying "person" on each message. The judge's payoff is its advantage, the
chance of saying "person" to the person minus the chance of saying it to the
machine: `Σ p D − Σ q D`. The machine's payoff is the negative.

This is the game a GAN plays (Goodfellow et al., 2014), in its total-variation
form, and the results below are the standard ones for it. What is new here is
reading them through the ledger: the equilibrium is stuck, not grounded, and
binding a new sense reopens it. -/

section imitation

variable {M : Type*} [Fintype M]

/-- The judge's advantage with test `D`. -/
def advantage (p q D : M → ℝ) : ℝ := ∑ m, p m * D m - ∑ m, q m * D m

/-- A distribution. -/
def IsDist (q : M → ℝ) : Prop := (∀ m, 0 ≤ q m) ∧ ∑ m, q m = 1

/-- A judge's test: a chance between 0 and 1 for each message. -/
def IsTest (D : M → ℝ) : Prop := ∀ m, 0 ≤ D m ∧ D m ≤ 1

/-- **Perfect imitation is a Nash equilibrium.** The machine copies the person
(`q = p`) and the judge flips a coin (`D = 1/2`). Neither can gain by moving
alone: no test earns the judge anything against a perfect copy, and against
a coin-flipping judge no machine does better than any other. -/
theorem imitation_is_a_nash_equilibrium (p : M → ℝ) (hp : IsDist p) :
    (∀ D : M → ℝ, advantage p p D ≤ advantage p p (fun _ => 1 / 2)) ∧
      (∀ q : M → ℝ, IsDist q → advantage p p (fun _ => 1 / 2) ≤ advantage p q (fun _ => 1 / 2)) := by
  constructor
  · intro D
    simp [advantage]
  · intro q hq
    simp only [advantage, ← sum_mul, hp.2, hq.2, sub_self, le_refl]

/-- **And it is the only place the machine can rest.** Against any other
distribution, some test gives the judge a positive advantage: say "person"
exactly on the messages the person sends more often than the machine. -/
theorem any_flaw_can_be_caught (p q : M → ℝ) (hp : IsDist p) (hq : IsDist q)
    (differ : ∃ m, q m ≠ p m) :
    ∃ D : M → ℝ, IsTest D ∧ 0 < advantage p q D := by
  classical
  refine ⟨fun m => if q m < p m then 1 else 0, fun m => by dsimp only; split_ifs <;> norm_num, ?_⟩
  have e : advantage p q (fun m => if q m < p m then 1 else 0)
      = ∑ m ∈ univ.filter (fun m => q m < p m), (p m - q m) := by
    rw [sum_filter, advantage, ← sum_sub_distrib]
    exact sum_congr rfl (fun m _ => by split_ifs <;> ring)
  rw [e]
  have total : ∑ m, (p m - q m) = 0 := by rw [sum_sub_distrib, hp.2, hq.2, sub_self]
  have split := sum_filter_add_sum_filter_not univ (fun m => q m < p m) (fun m => p m - q m)
  obtain ⟨m, hm⟩ := differ
  rcases lt_or_gt_of_ne hm with h | h
  · have := single_le_sum (f := fun m => p m - q m)
      (s := univ.filter (fun m => q m < p m))
      (fun i hi => by have := (mem_filter.mp hi).2; linarith)
      (mem_filter.mpr ⟨mem_univ m, h⟩)
    linarith
  · have hneg := single_le_sum (f := fun m => q m - p m)
      (s := univ.filter (fun m => ¬ q m < p m))
      (fun i hi => by have := (mem_filter.mp hi).2; push_neg at this; linarith)
      (mem_filter.mpr ⟨mem_univ m, not_lt.mpr h.le⟩)
    have e2 : ∑ i ∈ univ.filter (fun m => ¬ q m < p m), (q i - p i)
        = -∑ i ∈ univ.filter (fun m => ¬ q m < p m), (p i - q i) := by
      rw [← sum_neg_distrib]; exact sum_congr rfl (fun i _ => by ring)
    rw [e2] at hneg
    linarith

/-- **The judge learns nothing at the equilibrium.** Whatever the judge
believed (`π`, its chance that it faces the person), a message the machine
and the person send equally often leaves that belief exactly where it was.
With no update, the judge's uncertainty about "person or machine?" never
falls: section 19's stuck equilibrium, not a grounded one. -/
theorem judge_belief_never_moves (π pm qm : ℝ) (same : qm = pm) (hp : 0 < pm) :
    π * pm / (π * pm + (1 - π) * qm) = π := by
  rw [same, show π * pm + (1 - π) * pm = pm by ring, mul_div_assoc, div_self hp.ne', mul_one]

/-- So a stuck equilibrium costs words forever (section 19,
`stuck_equilibrium_costs_words_forever`): if each round leaves the judge at
least `u > 0` bits unsure, the bits spent pass every bound. -/
theorem stuck_equilibrium_costs_words_forever (s : ℕ → ℝ) (u : ℝ) (hu : 0 < u)
    (stuck : ∀ n, u ≤ s n) (B : ℝ) : ∃ N : ℕ, B < ∑ n ∈ range N, s n := by
  obtain ⟨N, hN⟩ := exists_nat_gt (B / u)
  refine ⟨N, ?_⟩
  have h1 : (N : ℝ) * u ≤ ∑ n ∈ range N, s n := by
    calc (N : ℝ) * u = ∑ _n ∈ range N, u := by simp
      _ ≤ ∑ n ∈ range N, s n := sum_le_sum (fun n _ => stuck n)
  have h2 : B < N * u := by rwa [div_lt_iff₀ hu] at hN
  linarith

/-- **Binding a new sense breaks the equilibrium.** The person and machine of
section 43 match on each sense alone (`senses_match_one_at_a_time`), so on
either sense by itself the machine is at the equilibrium above. On the
pair, the test "say person when the two senses agree" earns the judge an
advantage of one half. The infinite game is the judge binding new senses
(or the flip finding a new game) each time the machine catches up. -/
theorem binding_breaks_the_equilibrium :
    IsTest (fun x : Bool × Bool => if x.1 = x.2 then (1 : ℝ) else 0) ∧
      advantage person machine (fun x : Bool × Bool => if x.1 = x.2 then (1 : ℝ) else 0) = 1 / 2 := by
  refine ⟨fun x => by dsimp only; split_ifs <;> norm_num, ?_⟩
  simp [advantage, Fintype.sum_prod_type, person, machine]
  norm_num

end imitation

/-! ## 45. Replicator dynamics under the gate: what is not grounded dies out

Section 9b's replicator: strategies (message types, partners, memories) hold
shares `x`, each has a fitness `f`, and each step a share is multiplied by
its fitness over the average. Here the listener gates, so a strategy's
fitness is a baseline `b > 0` plus what passes the gate, `gate v * v`. An
ungrounded strategy (net grounded value `v ≤ 0`: a mimic, a babbler, a
confabulator) earns only the baseline.

Proved: if any grounded strategy (value `g > 0`) has a positive share, every
ungrounded strategy's share falls below any `ε`, geometrically, at rate
`b / (b + g)`. Conditions: fixed fitness (not depending on the shares), a
discrete-time replicator, and a grounded strategy present at the start.
Without the gate, fitness is what a strategy claims, and a mimic that claims
more grows instead. -/

section replicator

variable {S : Type*} [Fintype S]

/-- One replicator step. -/
noncomputable def repStep (f x : S → ℝ) : S → ℝ := fun i => x i * f i / ∑ j, x j * f j

/-- The replicator run from `x0`. -/
noncomputable def repRun (f x0 : S → ℝ) : ℕ → S → ℝ
  | 0 => x0
  | t + 1 => repStep f (repRun f x0 t)

/-- Shares stay shares: non-negative and summing to one, when every fitness
is positive. -/
theorem repRun_isDist (f x0 : S → ℝ) (hf : ∀ i, 0 < f i) (h0 : ∀ i, 0 ≤ x0 i)
    (h1 : ∑ i, x0 i = 1) (t : ℕ) :
    (∀ i, 0 ≤ repRun f x0 t i) ∧ ∑ i, repRun f x0 t i = 1 := by
  induction t with
  | zero => exact ⟨h0, h1⟩
  | succ t ih =>
    obtain ⟨hn, hs⟩ := ih
    have hZ0 : 0 ≤ ∑ j, repRun f x0 t j * f j :=
      sum_nonneg (fun j _ => mul_nonneg (hn j) (hf j).le)
    have hZ : ∑ j, repRun f x0 t j * f j ≠ 0 := by
      intro hz
      have hall := (sum_eq_zero_iff_of_nonneg
        (fun j _ => mul_nonneg (hn j) (hf j).le)).mp hz
      have : ∑ i, repRun f x0 t i = 0 :=
        sum_eq_zero (fun i hi => by
          rcases mul_eq_zero.mp (hall i hi) with h | h
          · exact h
          · exact absurd h (hf i).ne')
      linarith
    refine ⟨fun i => div_nonneg (mul_nonneg (hn i) (hf i).le) hZ0, ?_⟩
    show ∑ i, repRun f x0 t i * f i / ∑ j, repRun f x0 t j * f j = 1
    rw [← Finset.sum_div, div_self hZ]

/-- The ratio law: two strategies' shares keep their starting ratio times the
ratio of their fitnesses to the power `t`. -/
theorem replicator_ratio (f x0 : S → ℝ) (i j : S) (t : ℕ) :
    repRun f x0 t i * x0 j * f j ^ t = repRun f x0 t j * x0 i * f i ^ t := by
  induction t with
  | zero =>
    show x0 i * x0 j * f j ^ 0 = x0 j * x0 i * f i ^ 0
    ring
  | succ t ih =>
    show repRun f x0 t i * f i / (∑ k, repRun f x0 t k * f k) * x0 j * f j ^ (t + 1)
      = repRun f x0 t j * f j / (∑ k, repRun f x0 t k * f k) * x0 i * f i ^ (t + 1)
    rw [pow_succ, pow_succ]
    have := congrArg (fun z => z * f i * f j / ∑ k, repRun f x0 t k * f k) ih
    calc repRun f x0 t i * f i / (∑ k, repRun f x0 t k * f k) * x0 j * (f j ^ t * f j)
        = repRun f x0 t i * x0 j * f j ^ t * f i * f j / ∑ k, repRun f x0 t k * f k := by ring
      _ = repRun f x0 t j * x0 i * f i ^ t * f i * f j / ∑ k, repRun f x0 t k * f k := this
      _ = repRun f x0 t j * f j / (∑ k, repRun f x0 t k * f k) * x0 i * (f i ^ t * f i) := by
          ring

/-- **Under the gate, what is not grounded dies out.** Fitness is a baseline
`b > 0` plus what passes the gate. Strategy `i` is ungrounded (`v i ≤ 0`),
strategy `j` is grounded (`v j = g > 0`) and present at the start. Then the
share of `i` falls below any `ε > 0` and stays there. -/
theorem gated_replicator_drops_the_ungrounded (v x0 : S → ℝ) (b g : ℝ) (hb : 0 < b)
    (h0 : ∀ k, 0 ≤ x0 k) (h1 : ∑ k, x0 k = 1) (i j : S) (hi : v i ≤ 0) (hj : v j = g)
    (hg : 0 < g) (present : 0 < x0 j) (ε : ℝ) (hε : 0 < ε) :
    ∃ T : ℕ, ∀ t, T ≤ t → repRun (fun k => b + gate (v k) * v k) x0 t i < ε := by
  set f : S → ℝ := fun k => b + gate (v k) * v k with hfdef
  have hf : ∀ k, 0 < f k := fun k => by
    show 0 < b + gate (v k) * v k
    linarith [gate_never_hurts (v k)]
  have hfi : f i = b := by
    show b + gate (v i) * v i = b
    rw [gate_mul_self, max_eq_left hi, add_zero]
  have hfj : f j = b + g := by
    show b + gate (v j) * v j = b + g
    rw [gate_mul_self, hj, max_eq_right hg.le]
  set c := b / (b + g) with hc
  have hc0 : 0 ≤ c := div_nonneg hb.le (by linarith)
  have hc1 : c < 1 := (div_lt_one (by linarith)).mpr (by linarith)
  have hxi0 : x0 i ≤ 1 := by
    calc x0 i ≤ ∑ k, x0 k := single_le_sum (fun k _ => h0 k) (mem_univ i)
      _ = 1 := h1
  -- the bound x_i(t) ≤ c^t / x0 j
  have bound : ∀ t, repRun f x0 t i ≤ c ^ t / x0 j := by
    intro t
    have hr := replicator_ratio f x0 i j t
    rw [hfi, hfj] at hr
    obtain ⟨hn, hs⟩ := repRun_isDist f x0 hf h0 h1 t
    have hxj : repRun f x0 t j ≤ 1 := by
      calc repRun f x0 t j ≤ ∑ k, repRun f x0 t k := single_le_sum (fun k _ => hn k) (mem_univ j)
        _ = 1 := hs
    have hbg : 0 < (b + g) ^ t := pow_pos (by linarith) t
    rw [le_div_iff₀ present, hc, div_pow, le_div_iff₀ hbg]
    calc repRun f x0 t i * x0 j * (b + g) ^ t = repRun f x0 t j * x0 i * b ^ t := hr
      _ ≤ 1 * 1 * b ^ t := by
          apply mul_le_mul_of_nonneg_right _ (pow_nonneg hb.le t)
          exact mul_le_mul hxj hxi0 (h0 i) zero_le_one
      _ = b ^ t := by ring
  obtain ⟨T, hT⟩ := exists_pow_lt_of_lt_one (mul_pos hε present) hc1
  refine ⟨T, fun t ht => ?_⟩
  have hct : c ^ t ≤ c ^ T := pow_le_pow_of_le_one hc0 hc1.le ht
  calc repRun f x0 t i ≤ c ^ t / x0 j := bound t
    _ ≤ c ^ T / x0 j := div_le_div_of_nonneg_right hct present.le
    _ < ε := by rw [div_lt_iff₀ present]; exact hT

/-- Without the gate, fitness is what a strategy claims. A mimic that claims
more than a grounded strategy grows against it, whatever its grounded value:
the ratio of mimic to grounded share is multiplied by more than one each
step. -/
theorem ungated_replicator_feeds_the_mimic (b claimMimic claimHonest : ℝ)
    (more : claimHonest < claimMimic) (hb : 0 < b + claimHonest) :
    1 < (b + claimMimic) / (b + claimHonest) :=
  (one_lt_div hb).mpr (by linarith)

end replicator

/-! ## 46. Checks with any number of answers, and changing base

Section 39 counts yes/no checks. Here a check may have `b` answers: a decimal
digit has ten, a bit has two. Three different kinds of statement sit side by side,
and the difference between them is the point.

* **A ceiling.** `k` checks with `b` answers each tell at most `b ^ k` things
  apart (`b_way_checks_carry_at_most_log_b_bits`). One such check carries at most
  `log₂ b` bits. Section 39's yes/no theorem is the case `b = 2`.
* **Conservation, when the change is exact.** Writing a number in base `b` and
  reading it back gives the same number, for every base (`base_change_is_lossless`).
  An exact change of base loses nothing.
* **Loss, when the digits are fixed.** With only `k` digits, more than `b ^ k`
  numbers can't all get different codes, so two must share one
  (`fixed_digits_lose_information`). For example, ten values can't fit in three
  bits (`ten_needs_four_bits`): one decimal digit is about 3.32 bits.

None of this is the ledger's conservation law (section 36). The ledger is a
balance assumed about the world. These are facts about counting. -/

section anyBase

variable {N b : ℕ}

/-- The answers seen after `i` checks with `b` possible answers each, when `x`
is the truth. Adaptive, any questions at all. -/
def transcriptIn (ask : List (Fin b) → Fin N → Fin b) (x : Fin N) : ℕ → List (Fin b)
  | 0 => []
  | i + 1 => transcriptIn ask x i ++ [ask (transcriptIn ask x i) x]

theorem transcriptIn_length (ask : List (Fin b) → Fin N → Fin b) (x : Fin N) (i : ℕ) :
    (transcriptIn ask x i).length = i := by
  induction i with
  | zero => rfl
  | succ i ih => simp [transcriptIn, ih]

/-- **A check with `b` answers carries at most `log₂ b` bits.** Any strategy,
however adaptive, that tells `N` candidates apart in `k` such checks has
`N ≤ b ^ k`. -/
theorem b_way_checks_carry_at_most_log_b_bits (ask : List (Fin b) → Fin N → Fin b) (k : ℕ)
    (h : Function.Injective (fun x => transcriptIn ask x k)) : N ≤ b ^ k := by
  let f : Fin N → List.Vector (Fin b) k :=
    fun x => ⟨transcriptIn ask x k, transcriptIn_length ask x k⟩
  have hf : Function.Injective f := by
    intro x y hxy
    apply h
    exact congrArg Subtype.val hxy
  have := Fintype.card_le_of_injective f hf
  simpa using this

/-- **An exact change of base conserves information.** Writing `n` in base `b`
and reading the digits back returns `n`. -/
theorem base_change_is_lossless (b n : ℕ) : Nat.ofDigits b (Nat.digits b n) = n :=
  Nat.ofDigits_digits b n

/-- **Fixed digits lose information.** With `k` digits in base `b`, if there
are more than `b ^ k` numbers, some two of them get the same code. -/
theorem fixed_digits_lose_information (k : ℕ) (hN : b ^ k < N) (code : Fin N → (Fin k → Fin b)) :
    ∃ x y, x ≠ y ∧ code x = code y := by
  by_contra hc
  have hinj : Function.Injective code := fun x y hxy => by
    by_contra hne
    exact hc ⟨x, y, hne, hxy⟩
  have := Fintype.card_le_of_injective code hinj
  simp at this
  omega

/-- Ten values don't fit in three bits: some two decimal digits share a 3-bit code. -/
theorem ten_needs_four_bits (code : Fin 10 → (Fin 3 → Fin 2)) :
    ∃ x y, x ≠ y ∧ code x = code y :=
  fixed_digits_lose_information 3 (by norm_num) code

end anyBase

end AutomatUnified
