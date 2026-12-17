/-
AUTOMAT, generalised: theorems for any MDP or POMDP, the Pareto front,
and meta-learning across tasks.

Lean 4 + Mathlib. This file stands alone: paste it into
https://live.lean-lang.org (pick "Stable Release") to check it. It does not
need AutomatTheorems.lean; the one definition it shares (`mdlGain`) is
repeated here under its own namespace, so the two files can be pasted
separately without a clash.

Plain-language guide: GENERALISED.md next to this file.
-/
import Mathlib

open Finset

namespace AutomatGeneral

/-! ## 11. Any MDP or POMDP: fun is bounded region by region

In a game or a room the robot moves, so what it is surprised about changes.
Split the world into regions (a map tile, a menu, a person, a slot in a
conversation). In a POMDP a region is a context in the robot's belief, not
a true state: it is whatever the robot can tell apart. `surprise r n` is
the robot's expected surprise about region `r` after its `n`-th visit, and
`floor r` is that region's noise floor. -/

/-- Fun measured region by region is bounded by the resolvable surprise of
the regions visited. This holds for any policy, any order of visits and any
environment, MDP or POMDP: it only uses each region's own telescoping sum.
More fun therefore needs new learnable regions, which is curiosity. -/
theorem fun_bounded_by_regions {Region : Type*} (R : Finset Region)
    (surprise : Region → ℕ → ℝ) (floor : Region → ℝ)
    (atFloor : ∀ r n, floor r ≤ surprise r n) (visits : Region → ℕ) :
    ∑ r ∈ R, ∑ n ∈ range (visits r), (surprise r n - surprise r (n + 1))
      ≤ ∑ r ∈ R, (surprise r 0 - floor r) := by
  apply Finset.sum_le_sum
  intro r _
  rw [Finset.sum_range_sub']
  linarith [atFloor r (visits r)]

/-- Measured along the trajectory instead (one surprise signal, whatever
the robot is looking at), fun splits into two parts: real resolution (the
drop in surprise above the floor) plus the change in the floor itself.
Here `floor n` is the noise floor of wherever the robot is at step `n`. -/
theorem trajectory_fun_splits (surprise floor : ℕ → ℝ) (N : ℕ) :
    ∑ n ∈ range N, (surprise n - surprise (n + 1))
      = ∑ n ∈ range N, ((surprise n - floor n) - (surprise (n + 1) - floor (n + 1)))
        + (floor 0 - floor N) := by
  have h1 := Finset.sum_range_sub' surprise N
  have h2 := Finset.sum_range_sub' (fun n => surprise n - floor n) N
  rw [h1, h2]
  ring

/-- The dark room pays. A robot that learns nothing (its surprise stays a
fixed `gap` above the floor) but walks from a noisy place to a quiet one
still earns trajectory fun equal to the drop in floor. Walking into a
noisier or less known place costs the same amount. So in an MDP, fun must
be measured per region (theorem above), or on a fixed probe, never as the
drop in one running surprise signal. -/
theorem dark_room_pays (floor : ℕ → ℝ) (gap : ℝ) (N : ℕ) :
    ∑ n ∈ range N, ((floor n + gap) - (floor (n + 1) + gap)) = floor 0 - floor N := by
  have h := Finset.sum_range_sub' (fun n => floor n + gap) N
  rw [h]
  ring

/-- The Bayesian version holds in any POMDP with no floor to estimate.
`uncertainty n` is the robot's remaining uncertainty (entropy) about the
fixed unknowns of the world (the map, the rules, how a person tends to
react) after `n` steps. Information gain per step is its drop. Since
uncertainty is never negative, total information gain is at most the
starting uncertainty. Pure noise is independent of those unknowns, so it
adds nothing to the gain: the noisy TV is handled by construction. -/
theorem info_gain_bounded_by_prior_uncertainty (uncertainty : ℕ → ℝ)
    (nonneg : ∀ n, 0 ≤ uncertainty n) (N : ℕ) :
    ∑ n ∈ range N, (uncertainty n - uncertainty (n + 1)) ≤ uncertainty 0 := by
  rw [Finset.sum_range_sub']
  linarith [nonneg N]

/-! ## 12. The Pareto front: memory cost against surprise

A design `d` (a memory budget, a context length, an upkeep price, a model
size) has a cost and a residual surprise. Nucleation, and free energy's
complexity-minus-accuracy split, both choose a design by minimising
`surprise + price * cost` for one price. -/

/-- Every price picks a point on the Pareto front: a design that minimises
`surprise + price * cost` with a positive price is not dominated. No other
design is at least as cheap and at least as unsurprised, and strictly better
on one of the two. So sweeping the upkeep price traces the front. -/
theorem price_picks_pareto_point {Design : Type*} (cost surprise : Design → ℝ)
    (price : ℝ) (hprice : 0 < price) (d : Design)
    (best : ∀ e, surprise d + price * cost d ≤ surprise e + price * cost e) :
    ¬ ∃ e, cost e ≤ cost d ∧ surprise e ≤ surprise d ∧
      (cost e < cost d ∨ surprise e < surprise d) := by
  rintro ⟨e, hc, hs, hstrict⟩
  have hb := best e
  rcases hstrict with h | h
  · linarith [mul_lt_mul_of_pos_left h hprice]
  · linarith [mul_le_mul_of_nonneg_left hc hprice.le]

/-- But not every point on the front has a price. Three designs, as
(cost, surprise): A = (0, 2), B = (1, 3/2), C = (2, 0). B is on the front
(nothing beats it on both), yet no price makes B the cheapest: it sits
above the straight line from A to C. Sweeping one price finds only the
convex part of the front, so measure the front directly as well. -/
theorem some_pareto_points_have_no_price (price : ℝ) :
    ¬ ((3 / 2 : ℝ) + price * 1 ≤ 2 + price * 0 ∧
       (3 / 2 : ℝ) + price * 1 ≤ 0 + price * 2) := by
  rintro ⟨h1, h2⟩
  linarith

/-! ## 13. Meta-learning: categories that no single task can find

Nucleation from section 10, repeated so this file stands alone: a pattern
used `n` times, saving `saved` bits each time, with `upkeep` bits to keep,
has MDL gain `n * saved - upkeep`, and becomes a rule when that gain clears
the noise floor. -/

def mdlGain (n saved upkeep : ℝ) : ℝ := n * saved - upkeep

/-- Across tasks, the uses add up and the upkeep is paid once. A rule
shared by several tasks nucleates exactly when its uses summed over all of
them pass the critical frequency. -/
theorem shared_rule_nucleates_iff {Task : Type*} (T : Finset Task)
    (uses : Task → ℝ) (saved upkeep floor : ℝ) (hs : 0 < saved) :
    floor < mdlGain (∑ k ∈ T, uses k) saved upkeep ↔
      (upkeep + floor) / saved < ∑ k ∈ T, uses k := by
  unfold mdlGain
  rw [div_lt_iff₀ hs]
  constructor <;> intro h <;> linarith

/-- A category no single task can find. Three tasks each use a pattern
once; it saves one bit per use and costs two to keep. Inside any one task it
never pays, so a learner that resets between tasks never forms it. Across
the three it pays. This is why categories should be discovered across a
life, not handed in: the category exists only at the level of the task
stream. -/
theorem category_invisible_in_any_one_task :
    ∃ (uses : Fin 3 → ℝ) (saved upkeep floor : ℝ),
      (∀ k, mdlGain (uses k) saved upkeep ≤ floor) ∧
      floor < mdlGain (∑ k, uses k) saved upkeep := by
  refine ⟨fun _ => 1, 1, 2, 0, ?_, ?_⟩
  · intro k
    norm_num [mdlGain]
  · norm_num [mdlGain]

/-- When learning once beats learning every time. `K` tasks share
structure worth `shared` bits of surprise and each has `own` bits of its
own. Learned separately, the shared part is paid `K` times. Learned once as
a rule, it is paid once, plus upkeep. Meta-learning pays exactly when
`K > 1 + upkeep / shared`: the nucleation threshold, counted in tasks. -/
theorem meta_learning_pays_iff (K : ℕ) (shared own upkeep : ℝ) (hsh : 0 < shared) :
    upkeep + shared + K * own < K * (shared + own) ↔ 1 + upkeep / shared < K := by
  constructor
  · intro h
    have h2 : upkeep / shared < (K : ℝ) - 1 := by
      rw [div_lt_iff₀ hsh]
      linarith
    linarith
  · intro h
    have h2 : upkeep / shared < (K : ℝ) - 1 := by linarith
    rw [div_lt_iff₀ hsh] at h2
    linarith

/-- The information-theoretic version. Tasks share a hidden structure
`φ` (the rules of the world) with `Hphi` bits of uncertainty, and each task
has `Hcond` bits left once `φ` is known; `info` is what one task tells you
about `φ`, so a task learned alone costs `Hcond + info`. If the total
surprise over `K` tasks is at most `Hphi + K * Hcond` (the chain rule of
information, assumed here, not derived), then meta-learning saves at least
`K * info - Hphi`: it pays once the tasks together have said more about the
shared structure than it held. -/
theorem meta_learning_gain (K : ℕ) (Hphi Hcond info total : ℝ)
    (chain : total ≤ Hphi + K * Hcond) :
    (K : ℝ) * info - Hphi ≤ K * (Hcond + info) - total := by
  linarith

/-- A head start persists, and faster learning compounds it. `step` is
one round of learning without the library (surprise now to surprise next)
and `stepLib` one round with it. If learning is monotone (less surprised
now means no more surprised next), the library learns at least as fast
(`stepLib s ≤ step s`) and it starts no more surprised, then the robot with
the library is no more surprised at every step of the new task. -/
theorem library_never_slower (step stepLib : ℝ → ℝ) (mono : Monotone step)
    (faster : ∀ s, stepLib s ≤ step s) (withLib without : ℕ → ℝ)
    (hw : ∀ n, withLib (n + 1) = stepLib (withLib n))
    (ho : ∀ n, without (n + 1) = step (without n))
    (start : withLib 0 ≤ without 0) : ∀ n, withLib n ≤ without n := by
  intro n
  induction n with
  | zero => exact start
  | succ k ih =>
    rw [hw, ho]
    exact (faster _).trans (mono ih)

/-- So the robot with the library reaches any surprise level no later,
and its total surprise over the new task (the online-learning cost, the
area under the surprise curve) is no larger. -/
theorem library_lowers_total_surprise (step stepLib : ℝ → ℝ) (mono : Monotone step)
    (faster : ∀ s, stepLib s ≤ step s) (withLib without : ℕ → ℝ)
    (hw : ∀ n, withLib (n + 1) = stepLib (withLib n))
    (ho : ∀ n, without (n + 1) = step (without n))
    (start : withLib 0 ≤ without 0) (N : ℕ) :
    ∑ n ∈ range N, withLib n ≤ ∑ n ∈ range N, without n :=
  Finset.sum_le_sum (fun n _ =>
    library_never_slower step stepLib mono faster withLib without hw ho start n)

/-- Discovered beats hand-picked. From a set `S` of candidate categories,
each with a net value over the task stream (savings minus upkeep), the
nucleated library keeps exactly those that pay. Any hand-picked library `A`
drawn from the same candidates is worth no more. A hand-picked category
that the stream does not support pays its upkeep anyway; a nucleated one
exists only because it pays. -/
theorem discovered_beats_handpicked {Category : Type*} (S A : Finset Category)
    (hA : A ⊆ S) (net : Category → ℝ) :
    ∑ c ∈ A, net c ≤ ∑ c ∈ S.filter (fun c => 0 < net c), net c := by
  have split := Finset.sum_filter_add_sum_filter_not A (fun c => 0 < net c) net
  have h1 : ∑ c ∈ A.filter (fun c => ¬ 0 < net c), net c ≤ 0 :=
    Finset.sum_nonpos (fun c hc => not_lt.mp (Finset.mem_filter.mp hc).2)
  have h2 : ∑ c ∈ A.filter (fun c => 0 < net c), net c
      ≤ ∑ c ∈ S.filter (fun c => 0 < net c), net c :=
    Finset.sum_le_sum_of_subset_of_nonneg (Finset.filter_subset_filter _ hA)
      (fun c hc _ => (Finset.mem_filter.mp hc).2.le)
  linarith

/-! ## 14. The laws of AUTOMAT: a ledger and an exact free-energy equation

Information is not conserved like energy: the world keeps creating new
uncertainty (a moving hidden state, a new person, a random encounter), and
forgetting destroys what was learned. So the law is a ledger with inflows and
outflows, like the first law for an open system. -/

/-- The ledger, one step at a time: uncertainty next = uncertainty now
- what was learned + what the world created + what forgetting lost. Summed
over a run, everything learned is accounted for: it equals the drop in
uncertainty plus everything the world created plus everything forgotten. -/
theorem uncertainty_ledger (uncertainty learned created forgotten : ℕ → ℝ)
    (step : ∀ n, uncertainty (n + 1) = uncertainty n - learned n + created n + forgotten n)
    (N : ℕ) :
    ∑ n ∈ range N, learned n = (uncertainty 0 - uncertainty N)
      + ∑ n ∈ range N, created n + ∑ n ∈ range N, forgotten n := by
  induction N with
  | zero => simp
  | succ k ih =>
    rw [Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ, ih, step k]
    ring

/-- So learning is fed by the world. Since uncertainty is never negative,
the total ever learned is at most the starting uncertainty plus what the
world created plus what was forgotten (and has to be learned again). In a
closed world with perfect memory, this is the fun bound of section 1. -/
theorem learning_is_fed_by_the_world (uncertainty learned created forgotten : ℕ → ℝ)
    (step : ∀ n, uncertainty (n + 1) = uncertainty n - learned n + created n + forgotten n)
    (nonneg : ∀ n, 0 ≤ uncertainty n) (N : ℕ) :
    ∑ n ∈ range N, learned n ≤ uncertainty 0
      + ∑ n ∈ range N, created n + ∑ n ∈ range N, forgotten n := by
  rw [uncertainty_ledger uncertainty learned created forgotten step N]
  linarith [nonneg N]

/-- The exact free-energy equation. Section 5 proved free energy is at
least surprise. Exactly: free energy = surprise + how wrong the belief is
(the Kullback-Leibler gap between the belief `q` and the true posterior
`joint / Z`). Lowering free energy either lowers surprise or makes the
belief more right, and nothing else. -/
theorem free_energy_is_surprise_plus_error {Cause : Type*} [Fintype Cause]
    (q joint : Cause → ℝ) (hq : ∀ s, 0 < q s) (hj : ∀ s, 0 < joint s)
    (hZ : 0 < ∑ s, joint s) (hqs : ∑ s, q s = 1) :
    ∑ s, q s * (Real.log (q s) - Real.log (joint s))
      = -Real.log (∑ s, joint s)
        + ∑ s, q s * Real.log (q s / (joint s / ∑ s', joint s')) := by
  set Z := ∑ s, joint s with hZdef
  have e : ∀ s, q s * Real.log (q s / (joint s / Z)) =
      q s * (Real.log (q s) - Real.log (joint s)) + q s * Real.log Z := by
    intro s
    rw [Real.log_div (hq s).ne' (div_pos (hj s) hZ).ne', Real.log_div (hj s).ne' hZ.ne']
    ring
  simp only [e, Finset.sum_add_distrib, ← Finset.sum_mul, hqs, one_mul]
  ring

/-! ## 15. Grounding is a fishing game, context is a crutch, and games

Symbol grounding as fishing: the robot casts a symbol (a word, a gesture, a
callback) and checks what bites (a laugh, the right reply, the right move).
A bite means the partner shares what the symbol points to. The symbol is
kept as a rule, grounded, only when it gets enough bites to pay its upkeep:
the keep-or-drop rule with the bite rate in place of the frequency. -/

/-- A symbol cast `casts` times, bitten with chance `biteRate` per cast,
saving `saved` bits per bite, grounds exactly when its bite rate clears a
critical value. -/
theorem symbol_grounds_iff (casts biteRate saved upkeep floor : ℝ)
    (hc : 0 < casts) (hs : 0 < saved) :
    floor < mdlGain (casts * biteRate) saved upkeep ↔
      (upkeep + floor) / (casts * saved) < biteRate := by
  unfold mdlGain
  rw [div_lt_iff₀ (mul_pos hc hs)]
  have e : casts * biteRate * saved = biteRate * (casts * saved) := by ring
  rw [e]
  constructor <;> intro h <;> linarith

/-- A symbol nobody bites on never grounds, however often it is cast. With
a partner who lacks the shared episode (`outsider_gains_nothing` in the main
file), the bite rate is zero. -/
theorem unbitten_symbol_never_grounds (casts saved upkeep floor : ℝ)
    (hu : 0 ≤ upkeep) (hf : 0 ≤ floor) :
    mdlGain (casts * 0) saved upkeep ≤ floor := by
  unfold mdlGain
  simp only [mul_zero, zero_mul, zero_sub]
  linarith

/-- Context is a crutch. Keeping an episode in the context window costs
`perUse` every time it is read (its length times the price of attending to
it). Nucleating it into a rule costs `upkeep` once and `ruleUse` per use,
with `ruleUse < perUse`. The rule is cheaper exactly when the episode is
reused more than `upkeep / (perUse - ruleUse)` times. Context wins for
one-off details; anything used often should become a rule. -/
theorem rule_beats_context_iff (n perUse ruleUse upkeep : ℝ) (h : ruleUse < perUse) :
    upkeep + n * ruleUse < n * perUse ↔ upkeep / (perUse - ruleUse) < n := by
  rw [div_lt_iff₀ (by linarith)]
  constructor <;> intro h' <;> linarith

/-- Games: every player keeps its own ledger, and the party's total learning
is the sum of them. In a game, the other players' changing strategies are
part of what the world creates in each player's ledger. -/
theorem party_ledger {Player : Type*} (P : Finset Player)
    (uncertainty learned created forgotten : Player → ℕ → ℝ)
    (step : ∀ p n, uncertainty p (n + 1) =
      uncertainty p n - learned p n + created p n + forgotten p n) (N : ℕ) :
    ∑ p ∈ P, ∑ n ∈ range N, learned p n =
      ∑ p ∈ P, ((uncertainty p 0 - uncertainty p N)
        + ∑ n ∈ range N, created p n + ∑ n ∈ range N, forgotten p n) :=
  Finset.sum_congr rfl (fun p _ =>
    uncertainty_ledger (uncertainty p) (learned p) (created p) (forgotten p) (step p) N)

/-- Equilibria run out of things to learn. Once everyone's strategy has
settled (from step `T` on, nobody creates new uncertainty for anyone) and
nothing is forgotten, all the learning left is at most the uncertainty
remaining at `T`. So a curious robot finds a settled game boring, and fun
has to come from new players, new games or someone changing strategy. -/
theorem equilibrium_learning_runs_out (uncertainty learned : ℕ → ℝ)
    (step : ∀ n, uncertainty (n + 1) = uncertainty n - learned n)
    (nonneg : ∀ n, 0 ≤ uncertainty n) (T N : ℕ) :
    ∑ n ∈ range N, learned (T + n) ≤ uncertainty T := by
  have h := learning_is_fed_by_the_world (fun n => uncertainty (T + n))
    (fun n => learned (T + n)) (fun _ => 0) (fun _ => 0)
    (fun n => by
      show uncertainty (T + (n + 1)) = uncertainty (T + n) - learned (T + n) + 0 + 0
      rw [add_zero, add_zero, ← add_assoc]
      exact step (T + n))
    (fun n => nonneg _) N
  simpa using h

/-! ## 16. The flip: leaving a stale basin

Uncertainty (or free energy) is a Lyapunov function for learning: by the
second law it never goes up on average, so learning settles. But it can
settle in a poor place, the dark room, where nothing is left to learn
nearby. The flip is a rule for leaving. Pressure integrates boredom, like
the I term of a PID controller: it counts consecutive moments whose fun
(the drop in surprise) is at most `ε`, and resets to zero at any moment of
real learning. When pressure reaches a threshold `θ`, the robot flips:
it moves on, resets, or drops part of its structure. -/

/-- Pressure: consecutive moments of near-zero fun, reset by real learning. -/
noncomputable def pressure (fn : ℕ → ℝ) (ε : ℝ) : ℕ → ℕ
  | 0 => 0
  | n + 1 => if fn n ≤ ε then pressure fn ε n + 1 else 0

/-- Pressure rises by at most one per moment. -/
theorem pressure_step_le (fn : ℕ → ℝ) (ε : ℝ) (n : ℕ) :
    pressure fn ε (n + 1) ≤ pressure fn ε n + 1 := by
  simp only [pressure]
  split_ifs <;> omega

/-- Pressure is never more than the time elapsed. -/
theorem pressure_le_self (fn : ℕ → ℝ) (ε : ℝ) (n : ℕ) : pressure fn ε n ≤ n := by
  induction n with
  | zero => simp [pressure]
  | succ k ih => have := pressure_step_le fn ε k; omega

/-- A moment of real learning resets pressure, and it then grows by at
most one per moment. -/
theorem pressure_after_learning (fn : ℕ → ℝ) (ε : ℝ) (m : ℕ) (h : ε < fn m) (j : ℕ) :
    pressure fn ε (m + 1 + j) ≤ j := by
  induction j with
  | zero =>
    have : pressure fn ε (m + 1) = 0 := by simp [pressure, not_le.mpr h]
    simp [this]
  | succ k ih =>
    have := pressure_step_le fn ε (m + 1 + k)
    rw [← add_assoc]
    omega

/-- The flip is guaranteed to leave any stale basin. If fun stays at most
`ε` for `K` moments in a row, pressure is at least `K` by the end, so once
`K` reaches the threshold the flip fires, whatever the basin is. -/
theorem stale_basin_triggers_flip (fn : ℕ → ℝ) (ε : ℝ) (θ T K : ℕ) (hK : θ ≤ K)
    (stale : ∀ k < K, fn (T + k) ≤ ε) : θ ≤ pressure fn ε (T + K) := by
  suffices h : ∀ J ≤ K, J ≤ pressure fn ε (T + J) from le_trans hK (h K le_rfl)
  intro J
  induction J with
  | zero => intro _; exact Nat.zero_le _
  | succ j ih =>
    intro hj
    have hfj : fn (T + j) ≤ ε := stale j (by omega)
    have ih' := ih (by omega)
    show j + 1 ≤ pressure fn ε (T + j + 1)
    simp only [pressure, hfj, ↓reduceIte]
    omega

/-- And it never fires while real learning is happening. If there is a
moment of real learning (fun above `ε`) in every window of `θ` moments,
pressure stays below `θ` forever, so the flip never fires. -/
theorem learning_holds_off_flip (fn : ℕ → ℝ) (ε : ℝ) (θ : ℕ)
    (learns : ∀ n, θ ≤ n → ∃ m, n - θ ≤ m ∧ m < n ∧ ε < fn m) (n : ℕ) :
    pressure fn ε n < θ := by
  by_cases hn : θ ≤ n
  · obtain ⟨m, h1, h2, h3⟩ := learns n hn
    have e : n = m + 1 + (n - m - 1) := by omega
    have hp := pressure_after_learning fn ε m h3 (n - m - 1)
    rw [← e] at hp
    omega
  · have := pressure_le_self fn ε n
    omega

/-! ## 17. Bridge to epiplexity (Finzi et al., 2026)

"From Entropy to Epiplexity" splits what a compute-bounded learner sees into
epiplexity (structure it can learn) and time-bounded entropy (what stays
random to it). Their simplest estimate of epiplexity is the area under the
loss curve above its final level; the final level, times the number of
samples, estimates time-bounded entropy. Here `s i` is the surprise (loss)
on the `i`-th sample and `s M` the final level. -/

/-- The code-length split: total surprise over a run = the final level for
every sample (the time-bounded entropy estimate, the noise floor) + the
area above it (the epiplexity estimate, the structure learned). -/
theorem code_length_splits (s : ℕ → ℝ) (M : ℕ) :
    ∑ i ∈ range M, s i = M * s M + ∑ i ∈ range M, (s i - s M) := by
  rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_range, nsmul_eq_mul]
  ring

/-- Area versus height. The first law says total fun (the summed drops) is
the height `s 0 - s M`. The epiplexity estimate is the area, and it equals
fun weighted by when it happened: a drop at step `j` counts `j + 1` times,
once for every earlier sample that paid the excess. Structure learned late
in a run is structure that cost more to carry. -/
theorem area_above_final_is_weighted_fun (s : ℕ → ℝ) (M : ℕ) :
    ∑ i ∈ range M, (s i - s M) = ∑ j ∈ range M, ((j : ℝ) + 1) * (s j - s (j + 1)) := by
  rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_range, nsmul_eq_mul]
  induction M with
  | zero => simp
  | succ k ih =>
    rw [Finset.sum_range_succ, Finset.sum_range_succ, ← ih]
    push_cast
    ring

/-! ## 18. Compression is intelligence: the Hutter Prize

The Hutter Prize scores a compressor of Wikipedia by total size: the
decompressor plus the compressed file, within fixed time and memory limits.
That is a two-part code: model bits plus data-given-model bits. -/

/-- The keep-or-drop rule minimizes two-part code length. Start from a
baseline code of `base` bits. Each candidate rule `c` adds `cost c` bits to
the decompressor (its upkeep) and saves `saves c` bits on the data. Keeping
a set `A` of rules gives a total of `base - ∑ (saves - cost)` over `A`.
Keeping exactly the rules that pay gives the shortest total of any choice.
This assumes the rules' savings add up without interacting. -/
theorem keep_or_drop_minimizes_code_length {Rule : Type*} (S A : Finset Rule)
    (hA : A ⊆ S) (base : ℝ) (saves cost : Rule → ℝ) :
    base - ∑ c ∈ S.filter (fun c => 0 < saves c - cost c), (saves c - cost c)
      ≤ base - ∑ c ∈ A, (saves c - cost c) := by
  have h := discovered_beats_handpicked S A hA (fun c => saves c - cost c)
  linarith

/-- An online compressor's code length is its summed surprise (the prequential
code). With a decompressor of `program` bits, the Hutter score splits into
three parts: the program, the noise floor paid on every symbol, and the
structure learned along the way (the epiplexity estimate). -/
theorem hutter_score_splits (program : ℝ) (s : ℕ → ℝ) (M : ℕ) :
    program + ∑ i ∈ range M, s i
      = program + M * s M + ∑ i ∈ range M, (s i - s M) := by
  rw [code_length_splits s M]
  ring

/-- No compressor beats the floor. If a bounded learner's surprise never goes
below `floor` on any symbol, its compressed size is at least `M * floor`,
whatever it learns. A bigger time or memory budget is the only way to lower
the floor itself. -/
theorem no_compressor_beats_the_floor (s : ℕ → ℝ) (floor : ℝ)
    (atFloor : ∀ i, floor ≤ s i) (M : ℕ) :
    M * floor ≤ ∑ i ∈ range M, s i := by
  calc (M : ℝ) * floor = ∑ _i ∈ range M, floor := by simp
    _ ≤ ∑ i ∈ range M, s i := Finset.sum_le_sum (fun i _ => atFloor i)

/-! ## 19. The infinite game: the Turing test, teachers and silence

Carse: a finite game is played to win, an infinite game is played to keep
playing. The Turing test is a finite game: the machine wins by becoming
indistinguishable from a person. Read through the ledger, winning it ends
the play. -/

/-- Passing teaches the judge nothing. The evidence a judge gets per message
about "machine or person?" is, on average, the KL divergence between the
machine's and the person's message distributions. A machine that passes
perfectly sends messages distributed like a person's, so the judge learns
nothing: zero learning progress, and from then on `equilibrium_learning_runs_out`
applies. Winning the finite game ends the infinite one. -/
theorem passing_teaches_the_judge_nothing {Msg : Type*} [Fintype Msg]
    (machine person : Msg → ℝ) (same : ∀ m, machine m = person m) :
    ∑ m, machine m * Real.log (machine m / person m) = 0 := by
  apply Finset.sum_eq_zero
  intro m _
  rw [same m]
  by_cases h : person m = 0
  · simp [h]
  · rw [div_self h, Real.log_one, mul_zero]

/-- An infinite learner needs an infinite teacher. Learner A's new
uncertainty comes from B changing, and B changes only by learning, so what
the world creates for A is at most what B learned. Then A's total learning
is at most its starting uncertainty plus B's total learning: A can keep
learning only while B does. The same holds the other way round, so in a pair
each is the other's teacher. -/
theorem learner_keeps_pace_with_teacher (uA learnedA learnedB createdA : ℕ → ℝ)
    (stepA : ∀ n, uA (n + 1) = uA n - learnedA n + createdA n)
    (taught : ∀ n, createdA n ≤ learnedB n)
    (nonneg : ∀ n, 0 ≤ uA n) (N : ℕ) :
    ∑ n ∈ range N, learnedA n ≤ uA 0 + ∑ n ∈ range N, learnedB n := by
  have h := learning_is_fed_by_the_world uA learnedA createdA (fun _ => (0 : ℝ))
    (fun n => by
      show uA (n + 1) = uA n - learnedA n + createdA n + 0
      rw [stepA n, add_zero])
    nonneg N
  have h2 : ∑ n ∈ range N, createdA n ≤ ∑ n ∈ range N, learnedB n :=
    Finset.sum_le_sum (fun n _ => taught n)
  have h3 : ∑ n ∈ range N, (fun _ => (0 : ℝ)) n = 0 := by simp
  linarith

/-- So a teacher who stops learning caps the learner. If B's total learning
never exceeds `L`, A's never exceeds its starting uncertainty plus `L`. -/
theorem finite_teacher_finite_learner (uA learnedA learnedB createdA : ℕ → ℝ)
    (stepA : ∀ n, uA (n + 1) = uA n - learnedA n + createdA n)
    (taught : ∀ n, createdA n ≤ learnedB n)
    (nonneg : ∀ n, 0 ≤ uA n) (L : ℝ) (capped : ∀ N, ∑ n ∈ range N, learnedB n ≤ L)
    (N : ℕ) : ∑ n ∈ range N, learnedA n ≤ uA 0 + L := by
  have h := learner_keeps_pace_with_teacher uA learnedA learnedB createdA stepA taught nonneg N
  linarith [capped N]

/-- Two equilibria. Each message costs the receiver's surprise in bits. In a
stuck equilibrium, surprise stays at some `u > 0` that nobody learns away,
and the words needed grow without bound. -/
theorem stuck_equilibrium_costs_words_forever (s : ℕ → ℝ) (u : ℝ) (hu : 0 < u)
    (stuck : ∀ n, u ≤ s n) (B : ℝ) : ∃ N : ℕ, B < ∑ n ∈ range N, s n := by
  obtain ⟨N, hN⟩ := exists_nat_gt (B / u)
  refine ⟨N, ?_⟩
  have h1 := no_compressor_beats_the_floor s u stuck N
  have h2 : B < N * u := by rwa [div_lt_iff₀ hu] at hN
  linarith

/-- In a grounded equilibrium, every message is already predicted, and no
words are needed at all. Both equilibria have zero fun, so the flip fires in
both (`stale_basin_triggers_flip`): from the stuck one it is an escape, and
from the grounded one it is the move to a new game. The flip is what keeps
the game infinite. -/
theorem grounded_equilibrium_needs_no_words (s : ℕ → ℝ) (grounded : ∀ n, s n = 0)
    (N : ℕ) : ∑ n ∈ range N, s n = 0 :=
  Finset.sum_eq_zero (fun n _ => grounded n)

/-! ## 20. Asimov's laws next to the laws of learning

Asimov's Three Laws of Robotics prescribe: they say what a robot must do.
The laws of learning describe: they say what happens to any learner. In
"Runaround" (1942), the robot Speedy is ordered to fetch selenium (Second Law,
weakly given) from a spot that endangers him (Third Law, strengthened). The
two pulls balance, and he circles the pool at the radius where they cancel:
a stuck equilibrium. Powell breaks it by putting himself in danger, which
invokes the First Law: a flip from outside. -/

/-- Weighted laws can stall. If the net pull of two weighted laws is
continuous, points toward the goal far away (`0 ≤ pull a`) and away from it
up close (`pull b ≤ 0`), there is a point in between where the pulls cancel:
Speedy's circle. Laws traded off by weights, rather than by strict priority,
always admit such a balance point. -/
theorem weighted_laws_can_stall (pull : ℝ → ℝ) (hp : Continuous pull) (a b : ℝ)
    (hab : a ≤ b) (far : 0 ≤ pull a) (near : pull b ≤ 0) :
    ∃ x ∈ Set.Icc a b, pull x = 0 := by
  have h := intermediate_value_Icc' hab hp.continuousOn ⟨near, far⟩
  obtain ⟨x, hx, hfx⟩ := h
  exact ⟨x, hx, hfx⟩

/-- A partner law, stated as a consequence rather than a command: to keep
a partner learning forever, keep learning yourself. If the partner `A` is
taught only by the robot `B` changing (as in `learner_keeps_pace_with_teacher`),
and `A`'s total learning grows past any bound, so does the robot's. A robot
that stops learning becomes, for its partner, a dark room. -/
theorem to_teach_forever_learn_forever (uA learnedA learnedB createdA : ℕ → ℝ)
    (stepA : ∀ n, uA (n + 1) = uA n - learnedA n + createdA n)
    (taught : ∀ n, createdA n ≤ learnedB n)
    (nonneg : ∀ n, 0 ≤ uA n)
    (partnerGrows : ∀ B : ℝ, ∃ N, B < ∑ n ∈ range N, learnedA n) :
    ∀ B : ℝ, ∃ N, B < ∑ n ∈ range N, learnedB n := by
  intro B
  obtain ⟨N, hN⟩ := partnerGrows (B + uA 0)
  refine ⟨N, ?_⟩
  have h := learner_keeps_pace_with_teacher uA learnedA learnedB createdA stepA taught nonneg N
  linarith

/-! ## 21. What the flip should be

Section 16 proved when the flip fires. These say what it should do. -/

/-- Forgetting is fake fun. Real new structure learned, which is what was
learned minus what had to be relearned because it was forgotten, equals the
drop in uncertainty plus what the world created. Forgetting does not appear
on the right. A flip that deletes structure (pruning the map) only inflates
the learning counter: the robot is paid again for relearning what it knew. -/
theorem forgetting_is_fake_fun (uncertainty learned created forgotten : ℕ → ℝ)
    (step : ∀ n, uncertainty (n + 1) = uncertainty n - learned n + created n + forgotten n)
    (N : ℕ) :
    ∑ n ∈ range N, learned n - ∑ n ∈ range N, forgotten n
      = (uncertainty 0 - uncertainty N) + ∑ n ∈ range N, created n := by
  rw [uncertainty_ledger uncertainty learned created forgotten step N]
  ring

/-- A flip to a region with a gap pays. Suppose that in the region the
flip moves to, surprise sits `gap > 0` above that region's floor and learning
shrinks the gap by a fixed fraction each step (`c < 1`). Then the fun earned
there over any `K > 0` steps is positive: `gap * (1 - c ^ K)`. A flip lands
somewhere better than a stale basin (fun at most `ε` a step) exactly when
that beats `K * ε`. Moving to a region with no gap left pays nothing. -/
theorem flip_to_a_gap_pays (floor gap c : ℝ) (hg : 0 < gap) (hc0 : 0 ≤ c) (hc1 : c < 1)
    (K : ℕ) (hK : 0 < K) :
    0 < ∑ n ∈ range K, ((floor + c ^ n * gap) - (floor + c ^ (n + 1) * gap)) := by
  have h := Finset.sum_range_sub' (fun n => floor + c ^ n * gap) K
  rw [h]
  have hcK : c ^ K < 1 := pow_lt_one₀ hc0 hc1 (by omega)
  simp only [pow_zero, one_mul]
  nlinarith [mul_pos hg (sub_pos.mpr hcK)]

/-! ## 22. A shared global workspace

Baars's global workspace: many specialists (here the JEPA levels, the
speech-and-vision model, the slow consult model) compete for a small
workspace, and whatever wins is broadcast back to all of them. Dehaene's
"ignition" is the threshold at which a content wins and is broadcast. The
version here is a workspace two partners share: context as building
material, the blocks both can build with. -/

/-- Something always wins the workspace: among any nonempty set of
bidders, one has the highest bid (its precision-weighted surprise). -/
theorem workspace_has_a_winner {Specialist : Type*} (S : Finset Specialist)
    (hS : S.Nonempty) (bid : Specialist → ℝ) :
    ∃ w ∈ S, ∀ x ∈ S, bid x ≤ bid w :=
  Finset.exists_max_image S bid hS

/-- Broadcasting never hurts. If each listener's gain from the winning
content is never negative (memory never hurts on average), sending it to
more listeners never lowers the total. Broadcast is the "tell" square and
`sharing_the_key_never_hurts` at the scale of one mind's specialists, or of
two partners sharing one workspace. -/
theorem broadcasting_never_hurts {Listener : Type*} (A B : Finset Listener) (hAB : A ⊆ B)
    (gain : Listener → ℝ) (nonneg : ∀ l, 0 ≤ gain l) :
    ∑ l ∈ A, gain l ≤ ∑ l ∈ B, gain l :=
  Finset.sum_le_sum_of_subset_of_nonneg hAB (fun l _ _ => nonneg l)

/-- Taking the blocks. Two partners share a workspace of fixed size; `mine`
slots are mine and the rest theirs. I learn `rMe` per slot and they learn
`rThem`. Moving `δ` slots from them to me changes what the pair learns by
`δ * (rMe - rThem)`. So on a reward paid in the pair's learning, taking
the blocks pays only if I learn more from them than my partner would. "Are
you taking my blocks because you want to play?" has an answer: only if your
play teaches more than mine. -/
theorem taking_the_blocks (capacity mine δ rMe rThem : ℝ) :
    (rMe * (mine + δ) + rThem * (capacity - (mine + δ)))
      - (rMe * mine + rThem * (capacity - mine)) = δ * (rMe - rThem) := by
  ring

/-- So taking blocks from a partner who learns at least as fast never
helps the pair. -/
theorem taking_from_a_faster_learner_never_pays (capacity mine δ rMe rThem : ℝ)
    (hδ : 0 ≤ δ) (faster : rMe ≤ rThem) :
    rMe * (mine + δ) + rThem * (capacity - (mine + δ))
      ≤ rMe * mine + rThem * (capacity - mine) := by
  nlinarith [mul_nonneg hδ (sub_nonneg.mpr faster)]

/-! ## 23. Two partners dance: neither freezing nor drifting apart

"Every robot is a thermostat whose set point is its own surprise." These
theorems join two of them. Each partner has a gap: its surprise above its own
noise floor, the part it can still learn. Each step it learns a fraction
`1 - c` of its gap, and a fraction `k` of what its partner learned arrives
as new surprise for it, because its partner has changed. That is the partner
law of section 19 made concrete (`createdA = k * learnedB ≤ learnedB`).

Poincaré–Bendixson is not in Mathlib (it needs the Jordan curve theorem),
so nothing here leans on it. The model is discrete-time, like the learners,
and the results are proved directly:

* the pair stays in a bounded box (it never drifts off), and the partners
  fall into step with each other;
* coupling alone freezes: the only rest point is the frozen one, the total
  gap runs down toward it, and with `k = 1` surprise is only passed back and
  forth, with zero joint fun;
* with the flip of section 16, the pair never freezes and never settles:
  it flips again and again, joint fun is high again after every flip, the
  rate of learning has no limit, and total fun grows past any bound;
* when every flip lands in the same kind of new game, the dance is an exact
  cycle. -/

/-- The state of a pair: each partner's gap, and the pressure counter. -/
structure Pair where
  x : ℝ
  y : ℝ
  p : ℕ

/-- Partner A's gap after one step: it keeps `c` of its own gap and gets
`k` of what B just learned, `(1 - c) * y`. -/
def learnX (c k : ℝ) (s : Pair) : ℝ := c * s.x + k * ((1 - c) * s.y)

/-- Partner B's gap after one step. -/
def learnY (c k : ℝ) (s : Pair) : ℝ := c * s.y + k * ((1 - c) * s.x)

/-- Joint fun: the drop in the pair's total gap over one step. -/
def jointFun (c k : ℝ) (s : Pair) : ℝ := (1 - k) * (1 - c) * (s.x + s.y)

/-- The step is the ledger: A's new gap is its old gap, minus what A
learned, plus what B's learning created for it, which is a `k` share of
what B learned. And joint fun is exactly the drop in the total gap. -/
theorem pair_step_is_the_ledger (c k : ℝ) (s : Pair) :
    learnX c k s = s.x - (1 - c) * s.x + k * ((1 - c) * s.y) ∧
      s.x + s.y - (learnX c k s + learnY c k s) = jointFun c k s := by
  unfold learnX learnY jointFun
  constructor <;> ring

/-- Never drifting off. If both gaps start between `0` and `G`, they stay
there. Each new gap is a weighted average that never puts more than weight
one on a number at most `G`. -/
theorem pair_stays_in_box (c k G : ℝ) (hc0 : 0 ≤ c) (hc1 : c ≤ 1) (hk0 : 0 ≤ k)
    (hk1 : k ≤ 1) (s : Pair) (hx0 : 0 ≤ s.x) (hxG : s.x ≤ G) (hy0 : 0 ≤ s.y)
    (hyG : s.y ≤ G) :
    (0 ≤ learnX c k s ∧ learnX c k s ≤ G) ∧ (0 ≤ learnY c k s ∧ learnY c k s ≤ G) := by
  unfold learnX learnY
  have h1c : 0 ≤ 1 - c := by linarith
  have ax : 0 ≤ (1 - c) * s.x := mul_nonneg h1c hx0
  have ay : 0 ≤ (1 - c) * s.y := mul_nonneg h1c hy0
  have bx : k * ((1 - c) * s.x) ≤ (1 - c) * G := by
    calc k * ((1 - c) * s.x) ≤ 1 * ((1 - c) * s.x) := by gcongr
      _ ≤ (1 - c) * G := by rw [one_mul]; gcongr
  have b_y : k * ((1 - c) * s.y) ≤ (1 - c) * G := by
    calc k * ((1 - c) * s.y) ≤ 1 * ((1 - c) * s.y) := by gcongr
      _ ≤ (1 - c) * G := by rw [one_mul]; gcongr
  have cx : c * s.x ≤ c * G := by gcongr
  have cy : c * s.y ≤ c * G := by gcongr
  refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩⟩
  · have := mul_nonneg hc0 hx0; have := mul_nonneg hk0 ay; linarith
  · linarith
  · have := mul_nonneg hc0 hy0; have := mul_nonneg hk0 ax; linarith
  · linarith

/-- Coupling alone has one rest point, and it is the frozen one. If both
partners still learn (`c < 1`) and not all of a partner's learning comes
back as surprise (`k < 1`), a pair that does not move has both gaps at
zero: nothing left to learn, the dark room for two. -/
theorem only_rest_point_is_frozen (c k : ℝ) (hc1 : c < 1) (hk1 : k < 1) (s : Pair)
    (hx0 : 0 ≤ s.x) (hy0 : 0 ≤ s.y) (restX : learnX c k s = s.x)
    (restY : learnY c k s = s.y) : s.x = 0 ∧ s.y = 0 := by
  have hl := (pair_step_is_the_ledger c k s).2
  rw [restX, restY, sub_self] at hl
  unfold jointFun at hl
  have hpos : 0 < (1 - k) * (1 - c) := mul_pos (by linarith) (by linarith)
  have hsum : s.x + s.y = 0 := by
    rcases mul_eq_zero.mp hl.symm with h | h
    · linarith
    · exact h
  constructor <;> linarith

/-- And coupling alone runs down toward it. The pair's total gap shrinks by
the factor `r = c + k * (1 - c)` every step, and `r < 1`. Strong coupling
(`k` near one) slows the freeze but does not stop it. -/
theorem coupling_alone_runs_down (c k : ℝ) (hc0 : 0 ≤ c) (hc1 : c < 1) (hk0 : 0 ≤ k)
    (hk1 : k < 1) (s : Pair) :
    learnX c k s + learnY c k s = (c + k * (1 - c)) * (s.x + s.y) ∧
      0 ≤ c + k * (1 - c) ∧ c + k * (1 - c) < 1 := by
  refine ⟨by unfold learnX learnY; ring, ?_, ?_⟩
  · have : 0 ≤ k * (1 - c) := mul_nonneg hk0 (by linarith)
    linarith
  · nlinarith [mul_pos (sub_pos.mpr hk1) (sub_pos.mpr hc1)]

/-- With `k = 1` nothing runs down, and nothing is gained either. Each
partner keeps learning `(1 - c)` of its gap every step, but every bit it
learns comes straight back to its partner as surprise. The total gap is
conserved and joint fun is zero: learning without fun, a conversation
that only passes the same surprise back and forth. -/
theorem pure_exchange_has_no_fun (c : ℝ) (s : Pair) :
    learnX c 1 s + learnY c 1 s = s.x + s.y ∧ jointFun c 1 s = 0 := by
  unfold learnX learnY jointFun
  constructor <;> ring

/-- Partners fall into step. The difference between their gaps shrinks by a
factor `c - k * (1 - c)` every step, whose size is below one: whatever
gaps they start with, they come to stand at the same distance from their
floors. Neither drifts away from the other. -/
theorem partners_fall_into_step (c k : ℝ) (hc0 : 0 ≤ c) (hc1 : c < 1) (hk0 : 0 ≤ k)
    (hk1 : k < 1) (s : Pair) :
    learnX c k s - learnY c k s = (c - k * (1 - c)) * (s.x - s.y) ∧
      |c - k * (1 - c)| < 1 := by
  refine ⟨by unfold learnX learnY; ring, abs_lt.mpr ⟨?_, ?_⟩⟩
  · nlinarith [mul_pos (sub_pos.mpr hk1) (sub_pos.mpr hc1)]
  · nlinarith [mul_nonneg hk0 (sub_nonneg.mpr hc1.le)]

/-! ### Adding the flip

Pressure is section 16's counter, kept in the state: it counts steps of
joint fun at most `ε` and resets at any step of real learning. When it would
reach `θ`, the pair flips into a new shared game, where the gaps are
`gA n` and `gB n` (the world chooses them; only their range is assumed). -/

/-- One step of the pair with the flip. -/
noncomputable def flipStep (c k ε : ℝ) (θ : ℕ) (a b : ℝ) (s : Pair) : Pair :=
  if jointFun c k s ≤ ε then
    (if θ ≤ s.p + 1 then ⟨a, b, 0⟩ else ⟨learnX c k s, learnY c k s, s.p + 1⟩)
  else ⟨learnX c k s, learnY c k s, 0⟩

/-- The dance: the pair's state at every step. -/
noncomputable def dance (c k ε : ℝ) (θ : ℕ) (gA gB : ℕ → ℝ) (s0 : Pair) : ℕ → Pair
  | 0 => s0
  | n + 1 => flipStep c k ε θ (gA n) (gB n) (dance c k ε θ gA gB s0 n)

/-- The pair flips at a state: fun is stale and pressure has reached `θ`. -/
def Flips (c k ε : ℝ) (θ : ℕ) (s : Pair) : Prop := jointFun c k s ≤ ε ∧ θ ≤ s.p + 1

/-- The assumptions, in one place. Both partners learn (`c < 1`), coupling
is partial (`k < 1`), the flip needs at least one stale step (`1 ≤ θ`), the
pair starts in the box `[0, G]`, every new game has gaps between `g` and `G`,
and a fresh game is worth more than the boredom threshold: its joint fun,
at least `(1 - k) * (1 - c) * 2g`, is above `ε`. -/
structure DanceRules (c k ε g G : ℝ) (θ : ℕ) (gA gB : ℕ → ℝ) (s0 : Pair) : Prop where
  c0 : 0 ≤ c
  c1 : c < 1
  k0 : 0 ≤ k
  k1 : k < 1
  θ1 : 1 ≤ θ
  ε0 : 0 < ε
  fresh : ε < (1 - k) * (1 - c) * (2 * g)
  gA_lo : ∀ n, g ≤ gA n
  gA_hi : ∀ n, gA n ≤ G
  gB_lo : ∀ n, g ≤ gB n
  gB_hi : ∀ n, gB n ≤ G
  x0 : 0 ≤ s0.x
  xG : s0.x ≤ G
  y0 : 0 ≤ s0.y
  yG : s0.y ≤ G

section dance

variable {c k ε g G : ℝ} {θ : ℕ} {gA gB : ℕ → ℝ} {s0 : Pair}

theorem dance_succ (n : ℕ) :
    dance c k ε θ gA gB s0 (n + 1) = flipStep c k ε θ (gA n) (gB n) (dance c k ε θ gA gB s0 n) :=
  rfl

theorem DanceRules.g_pos (h : DanceRules c k ε g G θ gA gB s0) : 0 < g := by
  have hpos : 0 < (1 - k) * (1 - c) := mul_pos (by linarith [h.k1]) (by linarith [h.c1])
  by_contra hg
  push_neg at hg
  have : (1 - k) * (1 - c) * (2 * g) ≤ 0 :=
    mul_nonpos_of_nonneg_of_nonpos hpos.le (by linarith)
  linarith [h.fresh, h.ε0]

/-- The dance never drifts off: both gaps stay in `[0, G]` forever. -/
theorem dance_stays_in_box (h : DanceRules c k ε g G θ gA gB s0) (n : ℕ) :
    (0 ≤ (dance c k ε θ gA gB s0 n).x ∧ (dance c k ε θ gA gB s0 n).x ≤ G) ∧
      (0 ≤ (dance c k ε θ gA gB s0 n).y ∧ (dance c k ε θ gA gB s0 n).y ≤ G) := by
  induction n with
  | zero => exact ⟨⟨h.x0, h.xG⟩, ⟨h.y0, h.yG⟩⟩
  | succ n ih =>
    have hb := pair_stays_in_box c k G h.c0 h.c1.le h.k0 h.k1.le _ ih.1.1 ih.1.2 ih.2.1 ih.2.2
    have g0 := h.g_pos
    rw [dance_succ]
    unfold flipStep
    split_ifs
    · exact ⟨⟨by linarith [h.gA_lo n], h.gA_hi n⟩, ⟨by linarith [h.gB_lo n], h.gB_hi n⟩⟩
    · exact hb
    · exact hb

theorem jointFun_nonneg (h : DanceRules c k ε g G θ gA gB s0) (n : ℕ) :
    0 ≤ jointFun c k (dance c k ε θ gA gB s0 n) := by
  have hb := dance_stays_in_box h n
  unfold jointFun
  have : 0 ≤ (1 - k) * (1 - c) := mul_nonneg (by linarith [h.k1]) (by linarith [h.c1])
  exact mul_nonneg this (by linarith [hb.1.1, hb.2.1])

/-- Between flips, the pair just learns. -/
theorem no_flip_learns (n : ℕ) (hn : ¬ Flips c k ε θ (dance c k ε θ gA gB s0 n)) :
    (dance c k ε θ gA gB s0 (n + 1)).x = learnX c k (dance c k ε θ gA gB s0 n) ∧
      (dance c k ε θ gA gB s0 (n + 1)).y = learnY c k (dance c k ε θ gA gB s0 n) := by
  rw [dance_succ]
  unfold flipStep
  unfold Flips at hn
  split_ifs with h1 h2
  · exact absurd ⟨h1, h2⟩ hn
  · exact ⟨rfl, rfl⟩
  · exact ⟨rfl, rfl⟩

/-- A flip lands in a fresh game: gaps `gA n`, `gB n`, and no pressure. -/
theorem flip_lands_fresh (n : ℕ) (hn : Flips c k ε θ (dance c k ε θ gA gB s0 n)) :
    dance c k ε θ gA gB s0 (n + 1) = ⟨gA n, gB n, 0⟩ := by
  rw [dance_succ]
  unfold flipStep
  rw [if_pos hn.1, if_pos hn.2]

/-- The dance never freezes. From any moment, the pair flips again within
a fixed number of steps `M`: coupling runs the joint fun down below `ε`,
boredom builds, and the flip fires. -/
theorem dance_never_freezes (h : DanceRules c k ε g G θ gA gB s0) :
    ∃ M : ℕ, ∀ N, ∃ j < M, Flips c k ε θ (dance c k ε θ gA gB s0 (N + j)) := by
  set r := c + k * (1 - c) with hr
  set q := (1 - k) * (1 - c) with hq
  have hq0 : 0 < q := mul_pos (by linarith [h.k1]) (by linarith [h.c1])
  have hr0 : 0 ≤ r := (coupling_alone_runs_down c k h.c0 h.c1 h.k0 h.k1 s0).2.1
  have hr1 : r < 1 := (coupling_alone_runs_down c k h.c0 h.c1 h.k0 h.k1 s0).2.2
  have hG : 0 < G := lt_of_lt_of_le h.g_pos (le_trans (h.gA_lo 0) (h.gA_hi 0))
  have hθ := h.θ1
  have h2G : (0 : ℝ) < q * (2 * G) := mul_pos hq0 (by linarith)
  obtain ⟨m, hm⟩ := exists_pow_lt_of_lt_one (div_pos h.ε0 h2G) hr1
  have hm' : q * (r ^ m * (2 * G)) ≤ ε := by
    rw [lt_div_iff₀ h2G] at hm
    nlinarith
  refine ⟨m + θ, fun N => ?_⟩
  by_contra hno
  push_neg at hno
  -- with no flip, the total gap shrinks geometrically
  have total : ∀ j ≤ m + θ,
      (dance c k ε θ gA gB s0 (N + j)).x + (dance c k ε θ gA gB s0 (N + j)).y
        = r ^ j * ((dance c k ε θ gA gB s0 N).x + (dance c k ε θ gA gB s0 N).y) := by
    intro j
    induction j with
    | zero => intro _; simp
    | succ j ih =>
      intro hj
      have hl := no_flip_learns (N + j) (hno j (by omega))
      rw [← add_assoc, hl.1, hl.2, (coupling_alone_runs_down c k h.c0 h.c1 h.k0 h.k1 _).1,
        ih (by omega), pow_succ]
      ring
  have hbN := dance_stays_in_box h N
  -- so after `m` steps joint fun is at most `ε`
  have stale : ∀ j, m ≤ j → j ≤ m + θ → jointFun c k (dance c k ε θ gA gB s0 (N + j)) ≤ ε := by
    intro j hj1 hj2
    unfold jointFun
    rw [total j hj2]
    have hrj : r ^ j ≤ r ^ m := pow_le_pow_of_le_one hr0 hr1.le hj1
    have hS : (dance c k ε θ gA gB s0 N).x + (dance c k ε θ gA gB s0 N).y ≤ 2 * G := by
      linarith [hbN.1.2, hbN.2.2]
    have hS0 : 0 ≤ (dance c k ε θ gA gB s0 N).x + (dance c k ε θ gA gB s0 N).y := by
      linarith [hbN.1.1, hbN.2.1]
    have hrj0 : 0 ≤ r ^ j := pow_nonneg hr0 j
    calc q * (r ^ j * ((dance c k ε θ gA gB s0 N).x + (dance c k ε θ gA gB s0 N).y))
        ≤ q * (r ^ m * (2 * G)) := by gcongr
      _ ≤ ε := hm'
  -- and pressure builds by one a step
  have builds : ∀ i, i + 1 ≤ θ → i ≤ (dance c k ε θ gA gB s0 (N + m + i)).p := by
    intro i
    induction i with
    | zero => intro _; exact Nat.zero_le _
    | succ i ih =>
      intro hi
      have hs := stale (m + i) (by omega) (by omega)
      have hnf := hno (m + i) (by omega)
      rw [← add_assoc] at hs hnf
      have ih' := ih (by omega)
      rw [← add_assoc, dance_succ]
      unfold flipStep
      unfold Flips at hnf
      rw [if_pos hs]
      have hlt : ¬ θ ≤ (dance c k ε θ gA gB s0 (N + m + i)).p + 1 := fun h2 => hnf ⟨hs, h2⟩
      rw [if_neg hlt]
      show i + 1 ≤ (dance c k ε θ gA gB s0 (N + m + i)).p + 1
      exact Nat.succ_le_succ ih'
  have hp := builds (θ - 1) (by omega)
  have hs := stale (m + (θ - 1)) (by omega) (by omega)
  rw [← add_assoc] at hs
  exact hno (m + (θ - 1)) (by omega) (by rw [← add_assoc]; exact ⟨hs, by omega⟩)

/-- Flips happen again and again: after any moment there is another. -/
theorem dance_flips_forever (h : DanceRules c k ε g G θ gA gB s0) (N : ℕ) :
    ∃ n, N ≤ n ∧ Flips c k ε θ (dance c k ε θ gA gB s0 n) := by
  obtain ⟨M, hM⟩ := dance_never_freezes h
  obtain ⟨j, -, hj⟩ := hM N
  exact ⟨N + j, by omega, hj⟩

/-- After every flip the pair learns for real: joint fun is above `ε`. -/
theorem fresh_game_pays (h : DanceRules c k ε g G θ gA gB s0) (n : ℕ)
    (hn : Flips c k ε θ (dance c k ε θ gA gB s0 n)) :
    ε < jointFun c k (dance c k ε θ gA gB s0 (n + 1)) := by
  rw [flip_lands_fresh n hn]
  unfold jointFun
  have hq0 : 0 ≤ (1 - k) * (1 - c) := mul_nonneg (by linarith [h.k1]) (by linarith [h.c1])
  have : (1 - k) * (1 - c) * (2 * g) ≤ (1 - k) * (1 - c) * (gA n + gB n) := by
    gcongr; linarith [h.gA_lo n, h.gB_lo n]
  linarith [h.fresh]

/-- The dance never settles. Joint fun is at most `ε` at every flip and
above `(1 - k) * (1 - c) * 2g` just after, again and again, so the rate of
learning has no limit of any kind: the pair neither freezes (fun tending to
zero) nor locks into any steady rate. -/
theorem dance_never_settles (h : DanceRules c k ε g G θ gA gB s0) :
    ¬ ∃ L : ℝ, ∀ δ > 0, ∃ N, ∀ n ≥ N, |jointFun c k (dance c k ε θ gA gB s0 n) - L| < δ := by
  rintro ⟨L, hL⟩
  have hgap : 0 < (1 - k) * (1 - c) * (2 * g) - ε := by linarith [h.fresh]
  obtain ⟨N, hN⟩ := hL (((1 - k) * (1 - c) * (2 * g) - ε) / 2) (by linarith)
  obtain ⟨n, hn, hf⟩ := dance_flips_forever h N
  have a := hN n hn
  have b := hN (n + 1) (by omega)
  have lo := hf.1
  have hi : (1 - k) * (1 - c) * (2 * g) ≤ jointFun c k (dance c k ε θ gA gB s0 (n + 1)) := by
    rw [flip_lands_fresh n hf]
    unfold jointFun
    have hq0 : 0 ≤ (1 - k) * (1 - c) := mul_nonneg (by linarith [h.k1]) (by linarith [h.c1])
    show (1 - k) * (1 - c) * (2 * g) ≤ (1 - k) * (1 - c) * (gA n + gB n)
    gcongr; linarith [h.gA_lo n, h.gB_lo n]
  rw [abs_lt] at a b
  linarith [a.1, a.2, b.1, b.2]

/-- The infinite game for two. Total joint fun grows past any bound. -/
theorem dance_fun_unbounded (h : DanceRules c k ε g G θ gA gB s0) (B : ℝ) :
    ∃ N, B < ∑ n ∈ Finset.range N, jointFun c k (dance c k ε θ gA gB s0 n) := by
  have step : ∀ K : ℕ, ∃ N,
      (K : ℝ) * ε ≤ ∑ n ∈ Finset.range N, jointFun c k (dance c k ε θ gA gB s0 n) := by
    intro K
    induction K with
    | zero => exact ⟨0, by simp⟩
    | succ K ih =>
      obtain ⟨N, hN⟩ := ih
      obtain ⟨n, hn, hf⟩ := dance_flips_forever h N
      refine ⟨n + 2, ?_⟩
      have hpay := fresh_game_pays h n hf
      have hsub : ∑ i ∈ Finset.range N, jointFun c k (dance c k ε θ gA gB s0 i)
          ≤ ∑ i ∈ Finset.range (n + 1), jointFun c k (dance c k ε θ gA gB s0 i) :=
        Finset.sum_le_sum_of_subset_of_nonneg
          (fun i hi => by simp only [Finset.mem_range] at hi ⊢; omega)
          (fun i _ _ => jointFun_nonneg h i)
      rw [Finset.sum_range_succ]
      push_cast
      linarith
  obtain ⟨K, hK⟩ := exists_nat_gt (B / ε)
  obtain ⟨N, hN⟩ := step K
  refine ⟨N, ?_⟩
  have : B < K * ε := by rwa [div_lt_iff₀ h.ε0] at hK
  linarith

/-- The dance is a cycle. If every flip lands in the same kind of new game
(the same gaps `a` and `b`), the pair's motion repeats exactly from the first
flip on: a periodic orbit with period `T > 0`, the discrete-time version of a
limit cycle, proved here without Poincaré–Bendixson. -/
theorem dance_is_a_cycle {a b : ℝ}
    (h : DanceRules c k ε g G θ (fun _ => a) (fun _ => b) s0) :
    ∃ n0 T : ℕ, 0 < T ∧ ∀ j,
      dance c k ε θ (fun _ => a) (fun _ => b) s0 (n0 + T + j)
        = dance c k ε θ (fun _ => a) (fun _ => b) s0 (n0 + j) := by
  obtain ⟨n1, -, h1⟩ := dance_flips_forever h 0
  obtain ⟨n2, hn2, h2⟩ := dance_flips_forever h (n1 + 1)
  refine ⟨n1 + 1, n2 - n1, by omega, fun j => ?_⟩
  induction j with
  | zero =>
    have e : n1 + 1 + (n2 - n1) + 0 = n2 + 1 := by omega
    rw [e, flip_lands_fresh n2 h2, add_zero, flip_lands_fresh n1 h1]
  | succ j ih =>
    rw [← add_assoc, dance_succ, ih]
    rfl

end dance

/-! ## 24. Three bodies, or any number: the count does not matter, the gain does

Poincaré–Bendixson stops at two dimensions. With three or more bodies,
continuous dynamics can be chaotic (the three-body problem). So could three
or more partners keep each other surprised forever, with no flip? These
theorems say: not through learning alone, whatever the number. The ledger is
a Lyapunov function in every dimension. What matters is the loop gain `k`:
how much new surprise, summed over the whole group, each bit learned creates.

* Gain below one: the group's total learning is finite, so it freezes, for
  any group size and any coupling network (`group_learning_is_finite`).
* So an endless game needs gain at least one (`endless_group_needs_gain_one`).
  At exactly one, surprise is passed around with nothing lost
  (`pure_exchange_has_no_fun` for two).
* Whatever the gain, chaos included: if the group's total gap stays bounded,
  its net fun over any stretch is bounded too, so on average it is zero
  (`bounded_group_fun_averages_out`). Bounded chaos is learning without fun:
  a noisy TV the group plays for itself. -/

section bodies

variable {Body : Type*}

/-- A group's total learning is finite when its gain is below one. Each
body's gap follows the ledger (`gap` next = `gap` − learned + created), and
across the whole group, what learning creates is at most `k < 1` times what
was learned. Then `(1 − k)` times everything the group ever learns is at most
its starting total gap. The number of bodies and the network between them do
not appear. -/
theorem group_learning_is_finite (P : Finset Body) (gap learned created : ℕ → Body → ℝ)
    (k : ℝ) (step : ∀ t i, gap (t + 1) i = gap t i - learned t i + created t i)
    (fed : ∀ t, ∑ i ∈ P, created t i ≤ k * ∑ i ∈ P, learned t i)
    (nonneg : ∀ t i, 0 ≤ gap t i) (T : ℕ) :
    (1 - k) * ∑ t ∈ Finset.range T, ∑ i ∈ P, learned t i ≤ ∑ i ∈ P, gap 0 i := by
  have key : ∀ T, (1 - k) * ∑ t ∈ Finset.range T, ∑ i ∈ P, learned t i
      ≤ ∑ i ∈ P, gap 0 i - ∑ i ∈ P, gap T i := by
    intro T
    induction T with
    | zero => simp
    | succ T ih =>
      have hs : ∑ i ∈ P, gap (T + 1) i
          = ∑ i ∈ P, gap T i - ∑ i ∈ P, learned T i + ∑ i ∈ P, created T i := by
        rw [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
        exact Finset.sum_congr rfl (fun i _ => step T i)
      rw [Finset.sum_range_succ, mul_add, hs]
      linarith [fed T]
  have h0 : 0 ≤ ∑ i ∈ P, gap T i := Finset.sum_nonneg (fun i _ => nonneg T i)
  linarith [key T]

/-- So a group with gain below one freezes: lively moments are few. For
any `ε > 0`, the number of steps on which the group learns at least `ε` is
at most `gap₀ / ((1 − k) ε)`, however long it runs. -/
theorem group_lively_steps_are_few (P : Finset Body) (gap learned created : ℕ → Body → ℝ)
    (k ε : ℝ) (hk : k < 1) (hε : 0 < ε)
    (step : ∀ t i, gap (t + 1) i = gap t i - learned t i + created t i)
    (fed : ∀ t, ∑ i ∈ P, created t i ≤ k * ∑ i ∈ P, learned t i)
    (nonneg : ∀ t i, 0 ≤ gap t i) (learns : ∀ t, 0 ≤ ∑ i ∈ P, learned t i) (T : ℕ) :
    ((Finset.range T).filter (fun t => ε ≤ ∑ i ∈ P, learned t i)).card * ε
      ≤ (∑ i ∈ P, gap 0 i) / (1 - k) := by
  have hfin := group_learning_is_finite P gap learned created k step fed nonneg T
  have h1k : 0 < 1 - k := by linarith
  rw [le_div_iff₀ h1k]
  have hcount : ((Finset.range T).filter (fun t => ε ≤ ∑ i ∈ P, learned t i)).card * ε
      ≤ ∑ t ∈ Finset.range T, ∑ i ∈ P, learned t i := by
    calc ((Finset.range T).filter (fun t => ε ≤ ∑ i ∈ P, learned t i)).card * ε
        = ∑ t ∈ (Finset.range T).filter (fun t => ε ≤ ∑ i ∈ P, learned t i), ε := by
          rw [Finset.sum_const, nsmul_eq_mul]
      _ ≤ ∑ t ∈ (Finset.range T).filter (fun t => ε ≤ ∑ i ∈ P, learned t i),
            ∑ i ∈ P, learned t i := Finset.sum_le_sum (fun t ht => (Finset.mem_filter.mp ht).2)
      _ ≤ ∑ t ∈ Finset.range T, ∑ i ∈ P, learned t i :=
          Finset.sum_le_sum_of_subset_of_nonneg (Finset.filter_subset _ _)
            (fun t _ _ => learns t)
  nlinarith

/-- An endless game needs gain at least one. If a group's total learning
grows past every bound (the infinite game), then whatever bounds the surprise
its learning creates, that bound is at least one. Adding bodies does not
help; only a gain of one or more, or surprise from outside the group (the
flip's new game), keeps learning going. -/
theorem endless_group_needs_gain_one (P : Finset Body) (gap learned created : ℕ → Body → ℝ)
    (k : ℝ) (step : ∀ t i, gap (t + 1) i = gap t i - learned t i + created t i)
    (fed : ∀ t, ∑ i ∈ P, created t i ≤ k * ∑ i ∈ P, learned t i)
    (nonneg : ∀ t i, 0 ≤ gap t i)
    (endless : ∀ B : ℝ, ∃ T, B < ∑ t ∈ Finset.range T, ∑ i ∈ P, learned t i) : 1 ≤ k := by
  by_contra hk
  push_neg at hk
  have h1k : 0 < 1 - k := by linarith
  obtain ⟨T, hT⟩ := endless ((∑ i ∈ P, gap 0 i) / (1 - k))
  have hfin := group_learning_is_finite P gap learned created k step fed nonneg T
  rw [div_lt_iff₀ h1k] at hT
  linarith

/-- Bounded chaos is learning without fun. Whatever the dynamics (any number
of bodies, any gain, chaotic or not), if the group's total gap `S` stays
between `lo` and `hi`, its net fun (the summed drops in `S`) over any stretch
of `T` steps lies between `-(hi - lo)` and `hi - lo`. So averaged over time,
fun goes to zero: a group that stays surprised forever without new surprise
from outside is paying itself in surprise it never keeps. -/
theorem bounded_group_fun_averages_out (S : ℕ → ℝ) (lo hi : ℝ)
    (bounded : ∀ t, lo ≤ S t ∧ S t ≤ hi) (T : ℕ) :
    -(hi - lo) ≤ ∑ t ∈ Finset.range T, (S t - S (t + 1)) ∧
      ∑ t ∈ Finset.range T, (S t - S (t + 1)) ≤ hi - lo := by
  rw [Finset.sum_range_sub']
  constructor <;> linarith [bounded 0, bounded T]

end bodies

/-! ## 31. A noisy channel: the trust gate

Sections 19, 23 and 24 count everything a partner's learning creates as
surprise worth learning. A partner that confabulates also creates surprise,
but believing it does not teach the ground: it costs. Here each bit of
surprise a partner sends splits into a grounded part `s` (it checks out
against the world) and noise `n` (it does not), and believing a bit of noise
costs `h` in grounded surprise (a wrong symbol that has to be unlearned).
The net value of believing one message is `s - h * n`.

The trust gate is precision weighting earned against the ground: the
grounded model listens (`w = 1`) only when its estimate of that net value is
positive, and otherwise tells the partner to be quiet (`w = 0`). Shannon's
noisy-channel theorem is not in Mathlib and is not used; a channel's capacity
enters as a stated cap on the grounded bits per exchange. -/

section channel

/-- The gate: listen if the estimated net value of believing is positive. -/
noncomputable def gate (est : ℝ) : ℝ := if 0 < est then 1 else 0

/-- Believing a confabulator hurts. If noise outweighs signal (`s < h * n`),
any positive trust lowers what the listener knows about the ground. -/
theorem believing_noise_hurts (s n h w : ℝ) (hw : 0 < w) (confab : s < h * n) :
    w * (s - h * n) < 0 :=
  mul_neg_of_pos_of_neg hw (by linarith)

/-- The gate never hurts: with the net value known, what gated listening
adds is never negative. -/
theorem gate_never_hurts (v : ℝ) : 0 ≤ gate v * v := by
  unfold gate
  split_ifs with h
  · linarith
  · simp

/-- And the gate is the best trust there is. No fixed trust `w` between 0
and 1 earns more from a partner than the gate does. -/
theorem gate_is_best_trust (v w : ℝ) (hw0 : 0 ≤ w) (hw1 : w ≤ 1) : w * v ≤ gate v * v := by
  unfold gate
  split_ifs with h
  · nlinarith
  · push_neg at h
    simp only [zero_mul]
    nlinarith

/-- A gate earned from imperfect checks. If the listener's estimate of the
net value is off by at most `δ` (it has checked the partner against the
ground often enough), the gate loses at most `δ` against perfect trust. It
only errs on messages worth less than `δ` either way. -/
theorem gate_with_error (v est δ : ℝ) (herr : |est - v| ≤ δ) :
    max 0 v - δ ≤ gate est * v := by
  have h := abs_le.mp herr
  unfold gate
  split_ifs with hp
  · rcases le_total 0 v with hv | hv
    · rw [max_eq_right hv]; linarith
    · rw [max_eq_left hv]; linarith
  · push_neg at hp
    rcases le_total 0 v with hv | hv
    · rw [max_eq_right hv]; simp; linarith
    · rw [max_eq_left hv]; simp; linarith

/-- The gated judge keeps its gain. Suppose the ground alone (the world, the
flip's new games) gives the listener a gain `gW` of at least one, the gain
section 24 says an endless game needs. A partner adds `k` times the net value
of what is believed. With the gate, no partner, however unreliable or
confabulating, pulls the gain below `gW`, so it stays at or above one. -/
theorem gated_judge_keeps_gain (gW k v : ℝ) (hW : 1 ≤ gW) (hk : 0 ≤ k) :
    1 ≤ gW + k * (gate v * v) := by
  have := mul_nonneg hk (gate_never_hurts v)
  linarith

/-- Without the gate it fails. A listener that believes everything, with a
partner whose net value is low enough (`v < (1 - gW) / k`), has gain below
one: the freezing side of section 24, however long they talk. -/
theorem ungated_listener_can_freeze (gW k v : ℝ) (hk : 0 < k) (low : v < (1 - gW) / k) :
    gW + k * v < 1 := by
  rw [lt_div_iff₀ hk] at low
  linarith

/-- The cap on bits per exchange. If each exchange can carry at most `cap`
grounded bits (the channel's capacity, taken here as given) and trust is
between 0 and 1, then over `T` exchanges a partner can teach at most
`T * cap` grounded bits, whatever it says. Talking more cannot raise this;
only more exchanges or a better channel can. -/
theorem channel_caps_teaching (w s : ℕ → ℝ) (cap : ℝ) (hw0 : ∀ t, 0 ≤ w t) (hw1 : ∀ t, w t ≤ 1)
    (hs0 : ∀ t, 0 ≤ s t) (hcap : ∀ t, s t ≤ cap) (T : ℕ) :
    ∑ t ∈ Finset.range T, w t * s t ≤ T * cap := by
  calc ∑ t ∈ Finset.range T, w t * s t ≤ ∑ _t ∈ Finset.range T, cap :=
        Finset.sum_le_sum (fun t _ => by nlinarith [hw0 t, hw1 t, hs0 t, hcap t])
    _ = T * cap := by rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]

/-- Talk that is independent of the ground carries none of it. The grounded
signal in a partner's messages is the mutual information between message and
ground: the KL divergence between their joint distribution and the product
of the two. If the partner's messages do not depend on the ground (the joint
is the product), that is zero: confabulation teaches nothing, however much of
it there is. -/
theorem independent_talk_carries_no_ground {Msg World : Type*} [Fintype Msg] [Fintype World]
    (joint : Msg → World → ℝ) (pm : Msg → ℝ) (pw : World → ℝ)
    (indep : ∀ m x, joint m x = pm m * pw x) :
    ∑ m, ∑ x, joint m x * Real.log (joint m x / (pm m * pw x)) = 0 := by
  apply Finset.sum_eq_zero
  intro m _
  apply Finset.sum_eq_zero
  intro x _
  rw [indep m x]
  by_cases h : pm m * pw x = 0
  · simp [h]
  · rw [div_self h, Real.log_one, mul_zero]

/-- Gated broadcast never hurts. Section 22's `broadcasting_never_hurts`
assumed each listener gains from the workspace's content. With a partner who
can confabulate, that fails (`believing_noise_hurts`). If every listener gates
the content, each one's gain is never negative again, so broadcasting to more
listeners never lowers the total. The agent holding the ground holds the
gate. -/
theorem gated_broadcast_never_hurts {Listener : Type*} (A B : Finset Listener) (hAB : A ⊆ B)
    (v : Listener → ℝ) :
    ∑ l ∈ A, gate (v l) * v l ≤ ∑ l ∈ B, gate (v l) * v l :=
  Finset.sum_le_sum_of_subset_of_nonneg hAB (fun l _ _ => gate_never_hurts (v l))

end channel

/-! ## 32. Cheap talk: a partner that chooses what to say

Section 31's partner is noisy: its reliability is fixed. In cheap talk
(Crawford and Sobel, 1982) the sender is strategic: messages cost nothing and
it says whatever serves it. Four results connect the gate to that setting. -/

section cheapTalk

/-- Babbling is always an equilibrium. If the listener ignores the partner
(`w = 0`), nothing the partner says changes the partner's payoff, so any
message, independent of the world or not, is a best reply. And if the
partner's talk carries no grounded value (`v = 0`, as for talk independent of
the world), every trust earns the listener the same: ignoring is a best reply.
Neither side gains by moving first. -/
theorem babbling_is_an_equilibrium (pay : ℝ → ℝ) (v w : ℝ) (hv : v = 0) :
    (∀ m m' : ℝ, 0 * pay m = 0 * pay m') ∧ w * v ≤ gate v * v ∧ 0 * v = w * v := by
  subst hv
  refine ⟨fun m m' => by simp, by simp, by simp⟩

/-- No check-based gate can catch a selective liar. If the listener's trust
depends only on what it can check, two partners who say the same on every
checkable message get the same trust, whatever they say elsewhere, one of
them truthful and the other lying on everything unchecked. -/
theorem selective_liar_gets_same_trust {Msg : Type*} (checkable : Msg → Prop)
    (trust : (Msg → ℝ) → ℝ)
    (onlyChecks : ∀ a b : Msg → ℝ, (∀ m, checkable m → a m = b m) → trust a = trust b)
    (honest liar : Msg → ℝ) (agree : ∀ m, checkable m → honest m = liar m) :
    trust honest = trust liar :=
  onlyChecks honest liar agree

/-- An aligned partner tells the truth. If the partner is paid in the
listener's grounded learning (the partner law: what it gets is what the other
learns), then with any trust `w ≥ 0`, sending noise `n ≥ 0` (cost `h ≥ 0` a bit
when believed) never pays better than sending none. Truth is a best reply:
when interests line up, talk stops being cheap. -/
theorem aligned_partner_tells_the_truth (s n h w : ℝ) (hn : 0 ≤ n) (hh : 0 ≤ h) (hw : 0 ≤ w) :
    w * (s - h * n) ≤ w * (s - h * 0) := by
  have : 0 ≤ w * (h * n) := mul_nonneg hw (mul_nonneg hh hn)
  nlinarith

/-- Random spot checks deter a misaligned liar. Suppose a lie gains the
partner `b` (its own bias, as in Crawford and Sobel), each message is checked
with probability `q` that the partner cannot predict, and a caught lie closes
the gate, costing the partner `F`, the value of being listened to from then
on. A lie's expected payoff, `b - q * F`, is at most that of the truth (zero)
exactly when `q * F ≥ b`. So the check rate a listener needs is `b / F`:
smaller when being trusted is worth more. -/
theorem spot_checks_deter_lies (b q F : ℝ) (hF : 0 < F) :
    b - q * F ≤ 0 ↔ b / F ≤ q := by
  rw [div_le_iff₀ hF]
  constructor <;> intro h <;> linarith

end cheapTalk

/-! ## 33. Blind search: no learner escapes the cost of looking

A learner looks for one thing among `N` (the one move that works, the one
word that bites, the one region with something left to learn), and the
only way to tell is to check one candidate at a time against the world.
That is unstructured search. This section proves the classical query lower
bound for it: with no structure and no partner, any strategy, however
clever and however adaptive, needs about `N` checks. Thinking harder does
not help; only structure or a partner does.

A strategy is adaptive: `next h` is the candidate it checks after seeing the
answers `h` so far. The world answers `true` exactly when the candidate is
the marked one, `x`. -/

section search

variable {N : ℕ}

/-- The answers a strategy has seen after `i` checks, when `x` is marked. -/
def searchAnswers (next : List Bool → Fin N) (x : Fin N) : ℕ → List Bool
  | 0 => []
  | i + 1 => searchAnswers next x i ++ [decide (next (searchAnswers next x i) = x)]

/-- The strategy checks the marked item within `k` checks. -/
def foundWithin (next : List Bool → Fin N) (x : Fin N) (k : ℕ) : Prop :=
  ∃ i < k, next (searchAnswers next x i) = x

instance (next : List Bool → Fin N) (x : Fin N) (k : ℕ) : Decidable (foundWithin next x k) :=
  inferInstanceAs (Decidable (∃ i < k, next (searchAnswers next x i) = x))

theorem searchAnswers_length (next : List Bool → Fin N) (x : Fin N) (i : ℕ) :
    (searchAnswers next x i).length = i := by
  induction i with
  | zero => rfl
  | succ i ih => simp [searchAnswers, ih]

/-- Adaptivity buys nothing in blind search. Until it succeeds, every answer
a strategy sees is "no", so its `i`-th check is `next` applied to `i` noes:
the same whatever is marked. Every strategy is a fixed list in disguise. -/
theorem blind_search_is_a_fixed_list (next : List Bool → Fin N) (x : Fin N) (k : ℕ) :
    foundWithin next x k ↔ x ∈ (Finset.range k).image (fun i => next (List.replicate i false)) := by
  constructor
  · intro ⟨i, hi, hx⟩
    by_contra hnot
    have miss : ∀ j < k, next (List.replicate j false) ≠ x := by
      intro j hj heq
      exact hnot (Finset.mem_image.mpr ⟨j, Finset.mem_range.mpr hj, heq⟩)
    have noes : ∀ j ≤ k, searchAnswers next x j = List.replicate j false := by
      intro j
      induction j with
      | zero => intro _; rfl
      | succ j ih =>
        intro hj
        have e := ih (by omega)
        simp only [searchAnswers, e, List.replicate_succ']
        congr
        simpa using miss j (by omega)
    rw [noes i (by omega)] at hx
    exact miss i hi hx
  · intro hx
    obtain ⟨i, hi, hx⟩ := Finset.mem_image.mp hx
    rw [Finset.mem_range] at hi
    by_contra hnot
    have miss : ∀ j < k, next (searchAnswers next x j) ≠ x := fun j hj heq => hnot ⟨j, hj, heq⟩
    have noes : ∀ j ≤ k, searchAnswers next x j = List.replicate j false := by
      intro j
      induction j with
      | zero => intro _; rfl
      | succ j ih =>
        intro hj
        have e := ih (by omega)
        have m := miss j (by omega)
        rw [e] at m
        simp only [searchAnswers, e, List.replicate_succ']
        congr
        simpa using m
    exact miss i hi (by rw [noes i (by omega)]; exact hx)

/-- At most `k` items can be found within `k` checks, by any strategy. -/
theorem blind_search_finds_at_most (next : List Bool → Fin N) (k : ℕ) :
    (Finset.univ.filter (fun x => foundWithin next x k)).card ≤ k := by
  classical
  calc (Finset.univ.filter (fun x => foundWithin next x k)).card
      ≤ ((Finset.range k).image (fun i => next (List.replicate i false))).card := by
        apply Finset.card_le_card
        intro x hx
        exact (blind_search_is_a_fixed_list next x k).mp (Finset.mem_filter.mp hx).2
    _ ≤ (Finset.range k).card := Finset.card_image_le
    _ = k := Finset.card_range k

/-- The classical lower bound for blind search, worst case. Any strategy
allowed fewer than `N` checks misses some item entirely: an adversary hides
the mark there. -/
theorem blind_search_misses (next : List Bool → Fin N) (k : ℕ) (hk : k < N) :
    ∃ x, ¬ foundWithin next x k := by
  classical
  by_contra h
  push_neg at h
  have hall : Finset.univ.filter (fun x => foundWithin next x k) = Finset.univ := by
    ext x; simp [h x]
  have := blind_search_finds_at_most next k
  rw [hall, Finset.card_univ, Fintype.card_fin] at this
  omega

/-- The same bound on average, for random strategies too. A random strategy
is a mixture of fixed ones, strategy `j` used with probability `p j`. With
the mark placed uniformly at random, its chance of success within `k` checks
is at most `k / N` (Yao's principle, in the one line it needs here). -/
theorem random_search_succeeds_at_most {J : Type*} (S : Finset J) (p : J → ℝ)
    (hp0 : ∀ j, 0 ≤ p j) (hp1 : ∑ j ∈ S, p j = 1) (next : J → List Bool → Fin N) (k : ℕ)
    (hN : 0 < N) :
    ∑ j ∈ S, p j * ((Finset.univ.filter (fun x => foundWithin (next j) x k)).card / (N : ℝ))
      ≤ k / N := by
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  calc ∑ j ∈ S, p j * ((Finset.univ.filter (fun x => foundWithin (next j) x k)).card / (N : ℝ))
      ≤ ∑ j ∈ S, p j * (k / N) := by
        apply Finset.sum_le_sum
        intro j _
        apply mul_le_mul_of_nonneg_left _ (hp0 j)
        apply div_le_div_of_nonneg_right _ hN'.le
        exact_mod_cast blind_search_finds_at_most (next j) k
    _ = k / N := by rw [← Finset.sum_mul, hp1, one_mul]

/-- So finding the mark at least half the time takes at least `N / 2`
checks, even for a random strategy. -/
theorem half_the_time_needs_half (N k : ℕ) (hN : 0 < N)
    (succ : ℝ) (hsucc : succ ≤ k / N) (half : 1 / 2 ≤ succ) : (N : ℝ) / 2 ≤ k := by
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  have h := le_trans half hsucc
  rw [le_div_iff₀ hN'] at h
  linarith

/-- A partner's hint is what pays. If a partner says the mark is in `S`, and
the hint is true, checking `S` in order finds it within `S.card` checks,
however large `N` is. Every true bit a partner sends can halve `S`. A false
hint is the selective liar of section 32: only checks against the ground
catch it. -/
theorem true_hint_bounds_search (S : Finset (Fin N)) (x x₀ : Fin N) (hx : x ∈ S) :
    foundWithin (fun h => (S.toList[h.length]?).getD x₀) x S.card := by
  refine ⟨S.toList.idxOf x, ?_, ?_⟩
  · rw [← Finset.length_toList]
    exact List.idxOf_lt_length_of_mem (Finset.mem_toList.mpr hx)
  · have hl : S.toList.idxOf x < S.toList.length :=
      List.idxOf_lt_length_of_mem (Finset.mem_toList.mpr hx)
    simp only [searchAnswers_length, List.getElem?_eq_getElem hl, Option.getD_some]
    exact List.getElem_idxOf hl

end search

/-! ## 34. Checking is cheaper than finding: what the trust gate assumes

Sections 31 and 32 make a partner worth having by checking it: the gate
listens only to what survives checks against the ground, and random spot
checks at rate `q ≥ b / F` deter a lying partner. That quietly assumes a gap.
Checking one claim (cost `c`) must be cheaper than producing the answer
yourself (cost `g`). Otherwise checking a partner costs as much as doing
without one.

In blind search the gap is proved, not assumed. Checking a claimed answer is
one query; finding it costs `N / 2` or more (section 33). In general it is
an assumption, and it is the assumption behind P versus NP, which asks
whether every problem whose answers are easy to check also has answers easy
to find. Nothing here proves or disproves that, and the blind-search gap does
not settle it: the query model hides the problem's structure, and P versus NP
is about whether structure can always be exploited. So `c < g` enters here
as a parameter. -/

section checkVsFind

/-- Checking a partner pays exactly when the deterring check rate times the
cost of a check is less than the cost of finding the answer alone. With
`q = b / F` from `spot_checks_deter_lies`, that is `b * c < g * F`. -/
theorem checked_partner_pays_iff (b F c g : ℝ) (hF : 0 < F) :
    b / F * c < g ↔ b * c < g * F := by
  rw [div_mul_eq_mul_div, div_lt_iff₀ hF]

/-- No gap, no partner. If checking costs at least as much as finding
(`g ≤ c`) and a lie is worth at least as much to the partner as being
trusted (`F ≤ b`, so every message must be checked), a checked partner
never pays. Partnership with a possible liar needs checking to be cheaper
than finding. -/
theorem no_gap_no_partner (b F c g : ℝ) (hF : 0 < F) (hc : 0 ≤ c) (hgc : g ≤ c) (hbF : F ≤ b) :
    ¬ (b / F * c < g) := by
  have h1 : 1 ≤ b / F := by rw [le_div_iff₀ hF]; linarith
  have : c ≤ b / F * c := by nlinarith
  linarith

/-- An aligned partner needs no checks (`b ≤ 0`, section 32), so it pays
whenever finding costs anything at all, gap or no gap. -/
theorem aligned_partner_always_pays (b F c g : ℝ) (hF : 0 < F) (hc : 0 ≤ c) (hb : b ≤ 0)
    (hg : 0 < g) : b / F * c < g := by
  have : b / F ≤ 0 := div_nonpos_of_nonpos_of_nonneg hb hF.le
  nlinarith

end checkVsFind

/-! ## 35. Optimal learners: the quantum limit and the diagonal

Two limits that no learner, however built, gets past. Neither is a full
formalisation; each is labelled with what is proved and what is assumed.

Quantum search. Grover's algorithm (1996) finds the mark in about `√N`
queries, and Bennett, Bernstein, Brassard and Vazirani (1997) proved no
quantum algorithm does better; Zalka (1999) made the constant exact. That
lower bound is not proved here: quantum mechanics is not formalised in
Mathlib. It enters as a hypothesis on the quantum query cost `Q N`,
squared to avoid square roots: `c² · N ≤ Q N²`. What follows from it is
proved. -/

section optimal

/-- Quantum blind search is still unbounded. Given the BBBV lower bound as a
hypothesis, any budget `B` is exceeded once `N > B² / c²`: no quantum
learner finds an arbitrary needle for a fixed cost. -/
theorem quantum_search_still_unbounded (Q : ℕ → ℝ) (c : ℝ) (hc : 0 < c)
    (hQ0 : ∀ N, 0 ≤ Q N) (bbbv : ∀ N, c ^ 2 * N ≤ Q N ^ 2) (B : ℝ) (N : ℕ)
    (big : B ^ 2 / c ^ 2 < N) : B < Q N := by
  have hc2 : 0 < c ^ 2 := by positivity
  rw [div_lt_iff₀ hc2] at big
  have hQ := bbbv N
  by_contra h
  push_neg at h
  have hQN := hQ0 N
  nlinarith

/-- And the speedup is at most quadratic. Classical blind search costs `N`
(section 33); under the same hypothesis the quantum cost is at least `c √N`,
so the classical cost is at most `√N / c` times the quantum one, stated in
squares. Quantum helps, but it does not make blind search cheap. -/
theorem quantum_speedup_at_most_quadratic (Q : ℕ → ℝ) (c : ℝ) (hc : 0 < c)
    (bbbv : ∀ N, c ^ 2 * N ≤ Q N ^ 2) (N : ℕ) :
    (N : ℝ) ^ 2 ≤ (N / c ^ 2) * Q N ^ 2 := by
  have hc2 : 0 < c ^ 2 := by positivity
  have hN : (0 : ℝ) ≤ N := Nat.cast_nonneg N
  calc (N : ℝ) ^ 2 = (N / c ^ 2) * (c ^ 2 * N) := by field_simp
    _ ≤ (N / c ^ 2) * Q N ^ 2 :=
        mul_le_mul_of_nonneg_left (bbbv N) (div_nonneg hN hc2.le)

/-- The sequence built against a predictor: each bit is the opposite of what
the predictor expects after the bits so far. -/
def againstPredictor (p : List Bool → Bool) : ℕ → List Bool
  | 0 => []
  | n + 1 => againstPredictor p n ++ [!(p (againstPredictor p n))]

/-- Every predictor has a sequence it gets wrong at every step (Legg, 2006).
The sequence is built from the predictor, so it is computable whenever the
predictor is (by inspection of the definition; computability is not
formalised here). So no computable predictor learns every computable
sequence, and an optimal learner over all of them, such as Hutter's AIXI,
cannot be computable. Every real learner, AUTOMAT included, is a bounded
approximation. -/
theorem every_predictor_can_be_fooled (p : List Bool → Bool) (n : ℕ) :
    againstPredictor p (n + 1) = againstPredictor p n ++ [!(p (againstPredictor p n))] ∧
      p (againstPredictor p n) ≠ !(p (againstPredictor p n)) := by
  refine ⟨rfl, ?_⟩
  cases p (againstPredictor p n) <;> decide

end optimal

end AutomatGeneral
