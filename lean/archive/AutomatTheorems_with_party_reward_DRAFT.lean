/-
AUTOMAT: small theorems behind the theory, in the Party Model's own words.

Lean 4 + Mathlib. Paste this whole file into https://live.lean-lang.org
(pick "Stable Release", which has Mathlib) to check it. Every theorem is
proved; there is no `sorry` in the file. All 47 theorems were checked (1–34 on 2026-12-08, 35–40 on 2026-12-09, 41–47 on 2026-12-10)
with Lean v4.36.0 and Mathlib: no errors, and `#print axioms` shows only
Lean's three standard axioms (propext, Classical.choice, Quot.sound).

What is and is not proved is spelled out in README.md next to this file.
In short: these theorems check the *logic* of three claims in AUTOMAT:
Theory. Whether the robot's real signals behave like the idealized ones
assumed here is measured, not proved.
-/
-- DRAFT COPY: sections 1-10 as checked on 2026-12-10, plus a new section 11
-- (the party reward theorem) that has NOT been checked yet. Check it at
-- live.lean-lang.org before merging it into AutomatTheorems.lean.
import Mathlib

open Finset

namespace Automat

/-! ## 1. Fun has a noise floor

`surprise n` is how surprised the robot expects to be about one slot of the
party at moment `n`. `noiseFloor` is the surprise no model can remove,
because that slot is partly random: the noisy TV in the corner, the chatter
by the bar. Surprise never drops below it.

Fun at moment `n` is resolution: how much the surprise fell,
`surprise n - surprise (n+1)`.
-/

/-- However long the party runs, the fun a slot can pay is at most the
surprise that was resolvable in the first place. -/
theorem fun_bounded_by_resolvable_surprise (surprise : ℕ → ℝ) (noiseFloor : ℝ)
    (atFloor : ∀ n, noiseFloor ≤ surprise n) (N : ℕ) :
    ∑ n ∈ range N, (surprise n - surprise (n + 1)) ≤ surprise 0 - noiseFloor := by
  rw [Finset.sum_range_sub']
  linarith [atFloor N]

/-- The noisy TV pays no fun: a slot that is pure noise starts at its floor,
has nothing to resolve, and never pays positive fun. -/
theorem noisy_tv_pays_no_fun (surprise : ℕ → ℝ) (noiseFloor : ℝ)
    (atFloor : ∀ n, noiseFloor ≤ surprise n) (pureNoise : surprise 0 = noiseFloor)
    (N : ℕ) :
    ∑ n ∈ range N, (surprise n - surprise (n + 1)) ≤ 0 := by
  have h := fun_bounded_by_resolvable_surprise surprise noiseFloor atFloor N
  linarith

/-- The contrast: a robot rewarded for raw surprise earns at least
`N * noiseFloor` from staring at the same noisy TV, without limit. -/
theorem raw_surprise_pays_the_noisy_tv (surprise : ℕ → ℝ) (noiseFloor : ℝ)
    (atFloor : ∀ n, noiseFloor ≤ surprise n) (N : ℕ) :
    (N : ℝ) * noiseFloor ≤ ∑ n ∈ range N, surprise n := by
  calc (N : ℝ) * noiseFloor = ∑ _n ∈ range N, noiseFloor := by simp
    _ ≤ ∑ n ∈ range N, surprise n := Finset.sum_le_sum (fun n _ => atFloor n)

/-- Jitter: surprise that only flickers above its floor (floor, floor+1,
floor, floor+1, ...). Nothing ever resolves for good. -/
def jitter (noiseFloor : ℝ) (n : ℕ) : ℝ := noiseFloor + ((n % 2 : ℕ) : ℝ)

/-- Counting only the drops ("resolution strokes", the positive part) pays
jitter one unit of fun every two moments, forever. -/
theorem jitter_earns_resolution_strokes (noiseFloor : ℝ) (N : ℕ) :
    ∑ n ∈ range (2 * N), max (jitter noiseFloor n - jitter noiseFloor (n + 1)) 0 = N := by
  induction N with
  | zero => simp
  | succ k ih =>
    have e : 2 * (k + 1) = 2 * k + 1 + 1 := by ring
    rw [e, Finset.sum_range_succ, Finset.sum_range_succ, ih]
    have a : (2 * k) % 2 = 0 := by omega
    have b : (2 * k + 1) % 2 = 1 := by omega
    have c : (2 * k + 1 + 1) % 2 = 0 := by omega
    simp only [jitter, a, b, c]
    push_cast
    norm_num

/-- So resolution strokes need the floor first: there is a surprise signal
that starts at its floor, never goes below it, and still earns `N` strokes
in `2N` moments. Precision weighting (or subtracting the floor) has to come
before the positive part is taken, not after. -/
theorem resolution_strokes_need_the_floor_first (noiseFloor : ℝ) :
    ∃ surprise : ℕ → ℝ, (∀ n, noiseFloor ≤ surprise n) ∧ surprise 0 = noiseFloor ∧
      ∀ N, ∑ n ∈ range (2 * N), max (surprise n - surprise (n + 1)) 0 = N := by
  refine ⟨jitter noiseFloor, ?_, ?_, jitter_earns_resolution_strokes noiseFloor⟩
  · intro n
    simp only [jitter]
    have : (0 : ℝ) ≤ ((n % 2 : ℕ) : ℝ) := Nat.cast_nonneg _
    linarith
  · simp [jitter]

/-! ## 2. Keeping a memory never hurts, on average

An episode the robot keeps is scored by how much less surprised it is by
what comes next with the episode than without it. Averaged over how
episodes and what follows them really occur together, that score is never
negative.
-/

/-- Gibbs' inequality, a standard result (Mathlib has its own version in
`InformationTheory.KullbackLeibler`): one model's surprise at the truth,
minus the truth's own, is never negative. All chances are taken strictly
positive to keep the logs finite. -/
theorem gibbs_inequality {α : Type*} [Fintype α] (truth model : α → ℝ)
    (hp : ∀ i, 0 < truth i) (hq : ∀ i, 0 < model i)
    (hps : ∑ i, truth i = 1) (hqs : ∑ i, model i ≤ 1) :
    0 ≤ ∑ i, truth i * Real.log (truth i / model i) := by
  have h : ∀ i, truth i - model i ≤ truth i * Real.log (truth i / model i) := by
    intro i
    have hpi := hp i
    have hqi := hq i
    have h1 := Real.log_le_sub_one_of_pos (div_pos hqi hpi)
    have h2 : Real.log (truth i / model i) = - Real.log (model i / truth i) := by
      rw [← Real.log_inv, inv_div]
    have h3 : truth i * (model i / truth i - 1) = model i - truth i := by
      field_simp
    have h4 : truth i * Real.log (model i / truth i) ≤ model i - truth i := by
      calc truth i * Real.log (model i / truth i)
          ≤ truth i * (model i / truth i - 1) := mul_le_mul_of_nonneg_left h1 hpi.le
        _ = model i - truth i := h3
    rw [h2, mul_neg]
    linarith
  calc (0 : ℝ) ≤ ∑ i, truth i - ∑ i, model i := by linarith
    _ = ∑ i, (truth i - model i) := by rw [Finset.sum_sub_distrib]
    _ ≤ ∑ i, truth i * Real.log (truth i / model i) :=
        Finset.sum_le_sum (fun i _ => h i)

/-- Keeping a memory never hurts on average.

`howOften (episode, next)` is how often a kept episode and what comes next
occur together. `∑ n', howOften (e, n')` is how often the episode occurs;
`∑ e', howOften (e', n)` is how often that next thing occurs. The sum below
is the average of
`log (prediction of next with the episode) - log (prediction without it)`,
the surprise the episode saves, when both predictions are calibrated. -/
theorem keeping_a_memory_never_hurts_on_average {Episode Next : Type*}
    [Fintype Episode] [Fintype Next]
    (howOften : Episode × Next → ℝ) (hp : ∀ z, 0 < howOften z)
    (hsum : ∑ z, howOften z = 1) :
    0 ≤ ∑ z : Episode × Next, howOften z * Real.log (howOften z /
      ((∑ n', howOften (z.1, n')) * (∑ e', howOften (e', z.2)))) := by
  have hE : ∑ e, ∑ n, howOften (e, n) = 1 := by
    rw [← hsum, Fintype.sum_prod_type]
  have hN : ∑ n, ∑ e, howOften (e, n) = 1 := by
    rw [Finset.sum_comm, hE]
  have hq : ∀ z : Episode × Next,
      0 < (∑ n', howOften (z.1, n')) * (∑ e', howOften (e', z.2)) := by
    intro z
    apply mul_pos
    · exact Finset.sum_pos (fun i _ => hp _) ⟨z.2, Finset.mem_univ _⟩
    · exact Finset.sum_pos (fun i _ => hp _) ⟨z.1, Finset.mem_univ _⟩
  have hqs : ∑ z : Episode × Next,
      (∑ n', howOften (z.1, n')) * (∑ e', howOften (e', z.2)) ≤ 1 := by
    rw [Fintype.sum_prod_type]
    simp only
    rw [← Finset.sum_mul_sum, hE, hN]
    norm_num
  exact gibbs_inequality howOften
    (fun z => (∑ n', howOften (z.1, n')) * (∑ e', howOften (e', z.2))) hp hq hsum hqs

/-! ## 3. Every moment lands in exactly one square

After a shared surprise, two continuous signals: `mine`, how far the robot
has resolved it, and `theirs`, how far it reads a guest as having resolved
it. Each has a threshold. The four squares of Theory's "Other minds"
section are the four ways the two can fall.
-/

inductive Square
  | landedTogether  -- both resolved: the shared laugh
  | tell            -- the robot only: hand the compression over
  | ask             -- the guest only: receive it
  | stillOpen       -- neither: a gap no one has closed yet
  deriving DecidableEq, Repr

/-- What each square means, as a statement about the two signals. -/
def Square.means (myBar theirBar mine theirs : ℝ) : Square → Prop
  | .landedTogether => myBar ≤ mine ∧ theirBar ≤ theirs
  | .tell           => myBar ≤ mine ∧ theirs < theirBar
  | .ask            => mine < myBar ∧ theirBar ≤ theirs
  | .stillOpen      => mine < myBar ∧ theirs < theirBar

/-- How the robot reads the room after a shared surprise. -/
noncomputable def readTheRoom (myBar theirBar mine theirs : ℝ) : Square :=
  if myBar ≤ mine then (if theirBar ≤ theirs then .landedTogether else .tell)
  else (if theirBar ≤ theirs then .ask else .stillOpen)

/-- Every moment has a square: the one the robot reads really holds. -/
theorem every_moment_has_a_square (myBar theirBar mine theirs : ℝ) :
    (readTheRoom myBar theirBar mine theirs).means myBar theirBar mine theirs := by
  unfold readTheRoom
  split_ifs with h1 h2 h2 <;> simp only [Square.means] <;>
    exact ⟨by linarith, by linarith⟩

/-- Squares never overlap: if any square holds, it is the one the robot reads. -/
theorem squares_never_overlap (myBar theirBar mine theirs : ℝ) (s : Square)
    (hs : s.means myBar theirBar mine theirs) :
    s = readTheRoom myBar theirBar mine theirs := by
  cases s <;> simp only [Square.means] at hs <;> obtain ⟨ha, hb⟩ := hs <;>
    unfold readTheRoom <;> split_ifs <;> first | rfl | (exfalso; linarith)

/-- Exactly one square holds for any pair of signals. -/
theorem exactly_one_square (myBar theirBar mine theirs : ℝ) :
    ∃! s : Square, s.means myBar theirBar mine theirs :=
  ⟨readTheRoom myBar theirBar mine theirs,
    every_moment_has_a_square myBar theirBar mine theirs,
    fun s hs => squares_never_overlap myBar theirBar mine theirs s hs⟩

/-- Once it lands together, it stays landed: if both signals only rise,
a shared laugh is not undone. -/
theorem landed_together_stays_landed (myBar theirBar mine theirs mine' theirs' : ℝ)
    (h : readTheRoom myBar theirBar mine theirs = .landedTogether)
    (hm : mine ≤ mine') (ht : theirs ≤ theirs') :
    readTheRoom myBar theirBar mine' theirs' = .landedTogether := by
  have hh := every_moment_has_a_square myBar theirBar mine theirs
  rw [h] at hh
  obtain ⟨h1, h2⟩ := hh
  symm
  apply squares_never_overlap
  exact ⟨by linarith, by linarith⟩

/-! ## 4. The party: callbacks, grounding and exclusion

So far the theorems are about one mind (sections 1 and 2) or a pair
(section 3). Here is a whole party: a finite set of `Guest`s, each with
their own prior about what comes next, and a callback, one word that points
back to a shared episode. `shares g` says whether guest `g` was there and
holds the key.

The grounding side: a callback only means something to the guests who hold
the key. The noncooperation side: with fun summed over the whole party, an
in-joke that lands for a few is capped by how few they are.
-/

/-- How much less surprised a guest is by what comes next after hearing the
callback, averaged over what really comes next. -/
noncomputable def callbackGain {Next : Type*} [Fintype Next]
    (truth withCallback withoutCallback : Next → ℝ) : ℝ :=
  ∑ y, truth y * (Real.log (withCallback y) - Real.log (withoutCallback y))

/-- An outsider gains nothing: without the key, the callback leaves their
prediction where it was, so it is noise to them. -/
theorem outsider_gains_nothing {Next : Type*} [Fintype Next]
    (truth prior : Next → ℝ) : callbackGain truth prior prior = 0 := by
  simp [callbackGain]

/-- An insider never loses: with the key, the callback unpacks the episode
and their prediction becomes calibrated, so the gain is never negative. -/
theorem insider_never_loses {Next : Type*} [Fintype Next]
    (truth prior : Next → ℝ) (hp : ∀ y, 0 < truth y) (hq : ∀ y, 0 < prior y)
    (hps : ∑ y, truth y = 1) (hqs : ∑ y, prior y ≤ 1) :
    0 ≤ callbackGain truth truth prior := by
  unfold callbackGain
  have e : ∀ y, truth y * (Real.log (truth y) - Real.log (prior y)) =
      truth y * Real.log (truth y / prior y) := by
    intro y
    rw [Real.log_div (hp y).ne' (hq y).ne']
  simp only [e]
  exact gibbs_inequality truth prior hp hq hps hqs

/-- What guest `g` predicts after hearing the callback: the truth if they
hold the key, their own prior if they don't. -/
noncomputable def afterCallback {Guest Next : Type*} (truth : Next → ℝ)
    (prior : Guest → Next → ℝ) (shares : Guest → Bool) (g : Guest) : Next → ℝ :=
  if shares g then truth else prior g

/-- The callback's value to the whole party: every guest's gain, summed. -/
noncomputable def partyCallbackValue {Guest Next : Type*} [Fintype Guest] [Fintype Next]
    (truth : Next → ℝ) (prior : Guest → Next → ℝ) (shares : Guest → Bool) : ℝ :=
  ∑ g, callbackGain truth (afterCallback truth prior shares g) (prior g)

/-- Grounding: only the guests who hold the key count. The party value of a
callback is the sum of its insiders' gains, and outsiders add exactly zero. -/
theorem only_insiders_count {Guest Next : Type*} [Fintype Guest] [Fintype Next]
    (truth : Next → ℝ) (prior : Guest → Next → ℝ) (shares : Guest → Bool) :
    partyCallbackValue truth prior shares =
      ∑ g ∈ univ.filter (fun g => shares g = true), callbackGain truth truth (prior g) := by
  unfold partyCallbackValue afterCallback
  rw [Finset.sum_filter]
  apply Finset.sum_congr rfl
  intro g _
  split_ifs with h
  · rfl
  · exact outsider_gains_nothing truth (prior g)

/-- Telling: handing the key to more guests never lowers the callback's
value to the party. This is the "tell" square at party scale, and the home
for the signaling game: setting up a callback for everyone before using it
can only add. -/
theorem sharing_the_key_never_hurts {Guest Next : Type*} [Fintype Guest] [Fintype Next]
    (truth : Next → ℝ) (prior : Guest → Next → ℝ) (shares shares' : Guest → Bool)
    (hp : ∀ y, 0 < truth y) (hq : ∀ g y, 0 < prior g y)
    (hps : ∑ y, truth y = 1) (hqs : ∀ g, ∑ y, prior g y ≤ 1)
    (more : ∀ g, shares g = true → shares' g = true) :
    partyCallbackValue truth prior shares ≤ partyCallbackValue truth prior shares' := by
  rw [only_insiders_count truth prior shares, only_insiders_count truth prior shares']
  apply Finset.sum_le_sum_of_subset_of_nonneg
  · intro g hg
    simp only [Finset.mem_filter] at hg ⊢
    exact ⟨hg.1, more g hg.2⟩
  · intro g _ _
    exact insider_never_loses truth (prior g) hp (hq g) hps (hqs g)

/-- Exclusion has a cap: if an in-joke gives each insider at most `v` fun
and each outsider at most none (confusion is never fun, and can cost), the
whole party's fun is at most `v` times the number of insiders. -/
theorem in_joke_capped_by_insiders {Guest : Type*} [Fintype Guest]
    (partyFun : Guest → ℝ) (shares : Guest → Bool) (v : ℝ)
    (insiders : ∀ g, shares g = true → partyFun g ≤ v)
    (outsiders : ∀ g, shares g = false → partyFun g ≤ 0) :
    ∑ g, partyFun g ≤ ((univ.filter (fun g => shares g = true)).card : ℝ) * v := by
  calc ∑ g, partyFun g ≤ ∑ g, (if shares g = true then v else 0) := by
        apply Finset.sum_le_sum
        intro g _
        split_ifs with h
        · exact insiders g h
        · exact outsiders g (by simpa using h)
    _ = ((univ.filter (fun g => shares g = true)).card : ℝ) * v := by
        rw [← Finset.sum_filter]
        simp

/-- So an inclusive joke can beat an in-joke: if a plainer joke gives every
guest at least `w`, and the insiders are too few for `v` each to match `w`
for everyone, the plainer joke earns the party strictly more fun. Five
guests, an in-joke worth 1 to two of them, a plain joke worth 0.6 to all:
2 < 3. -/
theorem inclusive_beats_in_joke {Guest : Type*} [Fintype Guest]
    (inJokeFun plainFun : Guest → ℝ) (shares : Guest → Bool) (v w : ℝ)
    (insiders : ∀ g, shares g = true → inJokeFun g ≤ v)
    (outsiders : ∀ g, shares g = false → inJokeFun g ≤ 0)
    (everyone : ∀ g, w ≤ plainFun g)
    (tooFew : ((univ.filter (fun g => shares g = true)).card : ℝ) * v <
      (Fintype.card Guest : ℝ) * w) :
    ∑ g, inJokeFun g < ∑ g, plainFun g := by
  have h1 := in_joke_capped_by_insiders inJokeFun shares v insiders outsiders
  have h2 : (Fintype.card Guest : ℝ) * w ≤ ∑ g, plainFun g := by
    calc (Fintype.card Guest : ℝ) * w = ∑ _g : Guest, w := by simp
      _ ≤ ∑ g, plainFun g := Finset.sum_le_sum (fun g _ => everyone g)
  linarith

/-- Laughter as shared release. `tension g n` is guest `g`'s surprise (the
held breath, the anxiety of not knowing where this is going) at moment `n`
of a bit, and `floor g` is the part they can never shed. The whole party's
release over the bit is at most the tension its guests carried in: release
is paid out of tension built, guest by guest. -/
theorem shared_release_bounded_by_shared_tension {Guest : Type*} [Fintype Guest]
    (tension : Guest → ℕ → ℝ) (floor : Guest → ℝ)
    (atFloor : ∀ g n, floor g ≤ tension g n) (N : ℕ) :
    ∑ g, ∑ n ∈ range N, (tension g n - tension g (n + 1)) ≤
      ∑ g, (tension g 0 - floor g) :=
  Finset.sum_le_sum (fun g _ =>
    fun_bounded_by_resolvable_surprise (tension g) (floor g) (atFloor g) N)

/-- So the release belongs to the in-group: a guest who never carried any
tension (they started at their floor, because they did not share the setup,
the stakes or the history) gets no release from the bit. -/
theorem no_tension_no_release (tension : ℕ → ℝ) (floor : ℝ)
    (atFloor : ∀ n, floor ≤ tension n) (neverTense : tension 0 = floor) (N : ℕ) :
    ∑ n ∈ range N, (tension n - tension (n + 1)) ≤ 0 :=
  noisy_tv_pays_no_fun tension floor atFloor neverTense N

/-- The four squares are the two-guest party (the robot is guest 0).
It landed together exactly when everyone at the party resolved... -/
theorem two_guest_landed_together (bar signal : Fin 2 → ℝ) :
    readTheRoom (bar 0) (bar 1) (signal 0) (signal 1) = .landedTogether ↔
      ∀ g, bar g ≤ signal g := by
  rw [Fin.forall_fin_two]
  constructor
  · intro h
    have hh := every_moment_has_a_square (bar 0) (bar 1) (signal 0) (signal 1)
    rw [h] at hh
    simpa [Square.means] using hh
  · intro h
    exact (squares_never_overlap (bar 0) (bar 1) (signal 0) (signal 1) .landedTogether
      (by simpa [Square.means] using h)).symm

/-- ...and it is still open exactly when nobody did. -/
theorem two_guest_still_open (bar signal : Fin 2 → ℝ) :
    readTheRoom (bar 0) (bar 1) (signal 0) (signal 1) = .stillOpen ↔
      ∀ g, signal g < bar g := by
  rw [Fin.forall_fin_two]
  constructor
  · intro h
    have hh := every_moment_has_a_square (bar 0) (bar 1) (signal 0) (signal 1)
    rw [h] at hh
    simpa [Square.means] using hh
  · intro h
    exact (squares_never_overlap (bar 0) (bar 1) (signal 0) (signal 1) .stillOpen
      (by simpa [Square.means] using h)).symm

/-! ## 5. Active inference: free energy is never below surprise

The core of active inference is a bound. The robot cannot compute its
surprise about an observation directly (that needs summing over every hidden
cause). Instead it keeps a belief `q` about the hidden causes and computes
free energy, which is always at least the surprise. Lowering free energy
therefore pushes surprise down. This is why the free energy principle is
"unfalsifiable": its core is a theorem, like this one, not a guess about the
world. What can be wrong, and tested, is the claim that a given brain or
robot works this way (Theory's hypotheses H1-H16).
-/

/-- Free energy is never below surprise.

`joint s` is how likely hidden cause `s` and the observation are together;
`∑ s, joint s` is how likely the observation is at all, so its negative log
is the surprise. `q` is the robot's belief about the cause. The right-hand
side is the free energy of that belief. -/
theorem free_energy_bounds_surprise {Cause : Type*} [Fintype Cause] [Nonempty Cause]
    (q joint : Cause → ℝ) (hq : ∀ s, 0 < q s) (hj : ∀ s, 0 < joint s)
    (hqs : ∑ s, q s = 1) :
    -Real.log (∑ s, joint s) ≤ ∑ s, q s * (Real.log (q s) - Real.log (joint s)) := by
  have hZ : 0 < ∑ s, joint s := Finset.sum_pos (fun s _ => hj s) Finset.univ_nonempty
  set Z := ∑ s, joint s with hZdef
  have hsum : ∑ s, joint s / Z ≤ 1 :=
    le_of_eq (by rw [← Finset.sum_div, div_self hZ.ne'])
  have key := gibbs_inequality q (fun s => joint s / Z) hq
    (fun s => div_pos (hj s) hZ) hqs hsum
  have e : ∀ s, q s * Real.log (q s / (joint s / Z)) =
      q s * (Real.log (q s) - Real.log (joint s)) + q s * Real.log Z := by
    intro s
    rw [Real.log_div (hq s).ne' (div_pos (hj s) hZ).ne', Real.log_div (hj s).ne' hZ.ne']
    ring
  simp only [e, Finset.sum_add_distrib, ← Finset.sum_mul, hqs, one_mul] at key
  linarith

/-! ## 6. Rhythm: when in-phase and anti-phase coupling hold

The Haken-Kelso-Bunz (HKB) model of two coupled rhythms, the one Theory uses
for surprise exchange. `φ` is the relative phase between the robot and a
guest: 0 is in-phase (moving together, joint discovery), π is anti-phase
(taking turns, setup and punchline). With no detuning, the relative phase
drifts at rate `hkb a b φ`. A rest point is stable when the slope there is
negative: a small slip is pulled back.
-/

/-- How fast the relative phase drifts, in the HKB model without detuning. -/
noncomputable def hkb (a b φ : ℝ) : ℝ := -a * Real.sin φ - 2 * b * Real.sin (2 * φ)

/-- Moving together is a rest point. -/
theorem in_phase_is_a_rest_point (a b : ℝ) : hkb a b 0 = 0 := by
  simp [hkb]

/-- Taking turns is a rest point too. -/
theorem anti_phase_is_a_rest_point (a b : ℝ) : hkb a b Real.pi = 0 := by
  simp [hkb, Real.sin_two_pi]

/-- The slope of the drift at any relative phase. -/
noncomputable def hkbSlope (a b φ : ℝ) : ℝ := -a * Real.cos φ - 4 * b * Real.cos (2 * φ)

/-- `hkbSlope` really is the derivative of the drift. -/
theorem hkb_has_slope (a b φ : ℝ) : HasDerivAt (hkb a b) (hkbSlope a b φ) φ := by
  have h1 : HasDerivAt (fun x => -a * Real.sin x) (-a * Real.cos φ) φ :=
    (Real.hasDerivAt_sin φ).const_mul (-a)
  have h2 : HasDerivAt (fun x => 2 * b * Real.sin (2 * x))
      (2 * b * (Real.cos (2 * φ) * (2 * 1))) φ :=
    (((hasDerivAt_id' φ).const_mul 2).sin).const_mul (2 * b)
  exact (h1.sub h2).congr_deriv (by unfold hkbSlope; ring)

/-- Moving together holds (slips are pulled back) exactly when a + 4b > 0. -/
theorem in_phase_holds_iff (a b : ℝ) : hkbSlope a b 0 < 0 ↔ 0 < a + 4 * b := by
  simp only [hkbSlope, mul_zero, Real.cos_zero, mul_one]
  constructor <;> intro h <;> linarith

/-- Taking turns holds exactly when 4b > a, that is, when b/a is above 1/4.
Below that ratio, anti-phase coupling falls apart and only in-phase is left:
the HKB phase transition. -/
theorem anti_phase_holds_iff (a b : ℝ) : hkbSlope a b Real.pi < 0 ↔ a < 4 * b := by
  simp only [hkbSlope, Real.cos_pi, Real.cos_two_pi, mul_neg, mul_one, neg_neg]
  constructor <;> intro h <;> linarith

/-! ## 7. Booking: sharing a scarce stage

Not about jokes: any party where signalers share a limited channel. The
stage (airtime) is rival: a minute one signaler gets is a minute another
doesn't. The party's resolution is not rival: one signaler landing does not
use up another's landing. A booking gives each signaler `airtime a`; they
resolve the room at `rate a` per unit of time. Booking a show, on paper or
in your head, is planning: choosing and ordering episodes before they happen.
-/

/-- The party's total resolution from a booking. -/
def bookingResolution {Signaler : Type*} [Fintype Signaler]
    (airtime rate : Signaler → ℝ) : ℝ :=
  ∑ a, airtime a * rate a

/-- Airtime is zero-sum: with the stage time fixed, every minute one
signaler gains, the others lose. -/
theorem airtime_is_zero_sum {Signaler : Type*} [Fintype Signaler]
    (airtime airtime' : Signaler → ℝ) (sameStage : ∑ a, airtime' a = ∑ a, airtime a) :
    ∑ a, (airtime' a - airtime a) = 0 := by
  rw [Finset.sum_sub_distrib, sameStage, sub_self]

/-- No gain from sabotage: for a host paid in the whole party's resolution,
making any signaler land less never raises its reward. -/
theorem no_gain_from_sabotage {Signaler : Type*} [Fintype Signaler]
    (airtime rate rate' : Signaler → ℝ) (hair : ∀ a, 0 ≤ airtime a)
    (worse : ∀ a, rate' a ≤ rate a) :
    bookingResolution airtime rate' ≤ bookingResolution airtime rate :=
  Finset.sum_le_sum (fun a _ => mul_le_mul_of_nonneg_left (worse a) (hair a))

/-- A booking can resolve the room no faster than its best signaler, over
the whole stage time. -/
theorem booking_capped_by_best {Signaler : Type*} [Fintype Signaler]
    (airtime rate : Signaler → ℝ) (hair : ∀ a, 0 ≤ airtime a)
    (best : Signaler) (isBest : ∀ a, rate a ≤ rate best) :
    bookingResolution airtime rate ≤ (∑ a, airtime a) * rate best := by
  unfold bookingResolution
  rw [Finset.sum_mul]
  exact Finset.sum_le_sum (fun a _ => mul_le_mul_of_nonneg_left (isBest a) (hair a))

/-- ...and giving the stage to the signaler who resolves the room fastest
reaches that cap, whoever they are, the host included. (With linear rates.
Real acts tire and rooms want variety, which is why lineups exist.) -/
theorem best_booking_reaches_cap {Signaler : Type*} [Fintype Signaler] [DecidableEq Signaler]
    (rate : Signaler → ℝ) (T : ℝ) (best : Signaler) :
    bookingResolution (fun a => if a = best then T else 0) rate = T * rate best := by
  simp [bookingResolution]

/-! ## 8. Fog: protecting a vulnerable part of the party

The party theorems reward clarity: shared resolution counts, and an in-joke
is capped by its insiders. But the same code that excludes can also
shelter. Polari and drag carried a layer that only the people who needed it
could read, inside a performance the whole room could enjoy. Fog of war is
the formal frame: a partially observable game where some things stay hidden
on purpose.

Here an outsider watches what the robot does (a message `m`) and updates
their belief about a protected guest's private state `x`. `likelihood x` is
how likely the robot's message is if the state is `x`. Fog is a cap on how
much any message can move the outsider's belief: a privacy budget `ε`, as in
differential privacy. Protection is a constraint on what the robot reveals,
not a change to what it is rewarded for.
-/

/-- The outsider's belief about the protected state after seeing the
robot's message (Bayes' rule). -/
noncomputable def outsiderBelief {State : Type*} [Fintype State]
    (likelihood prior : State → ℝ) (x : State) : ℝ :=
  likelihood x * prior x / ∑ y, likelihood y * prior y

/-- Fog bounds what an outsider can learn: if no private state makes the
robot's message more than `exp ε` times likelier than any other, then
seeing the message moves the outsider's odds between any two states by at
most a factor of `exp ε`. -/
theorem fog_bounds_what_outsiders_learn {State : Type*} [Fintype State]
    (likelihood prior : State → ℝ) (hL : ∀ x, 0 < likelihood x) (hp : ∀ x, 0 < prior x)
    (ε : ℝ) (budget : ∀ x x', likelihood x ≤ Real.exp ε * likelihood x')
    (x x' : State) :
    outsiderBelief likelihood prior x / outsiderBelief likelihood prior x' ≤
      Real.exp ε * (prior x / prior x') := by
  have hZ : 0 < ∑ y, likelihood y * prior y :=
    Finset.sum_pos (fun y _ => mul_pos (hL y) (hp y)) ⟨x, Finset.mem_univ _⟩
  have hLx' := (hL x').ne'
  have hpx' := (hp x').ne'
  have hZne := hZ.ne'
  have e : outsiderBelief likelihood prior x / outsiderBelief likelihood prior x' =
      (likelihood x * prior x) / (likelihood x' * prior x') := by
    unfold outsiderBelief
    field_simp
  rw [e, div_le_iff₀ (mul_pos (hL x') (hp x'))]
  calc likelihood x * prior x ≤ (Real.exp ε * likelihood x') * prior x :=
        mul_le_mul_of_nonneg_right (budget x x') (hp x).le
    _ = Real.exp ε * (prior x / prior x') * (likelihood x' * prior x') := by
        field_simp

/-- Full fog: if the robot's message is equally likely whatever the
protected state is, the outsider learns nothing at all. -/
theorem full_fog_reveals_nothing {State : Type*} [Fintype State]
    (likelihood prior : State → ℝ) (c : ℝ) (hc : 0 < c)
    (flat : ∀ y, likelihood y = c) (hsum : ∑ y, prior y = 1) (x : State) :
    outsiderBelief likelihood prior x = prior x := by
  unfold outsiderBelief
  simp only [flat]
  rw [← Finset.mul_sum, hsum, mul_one]
  field_simp

/-- Shelter is not exclusion. A double-coded bit (drag, Polari) gives every
guest a surface layer and gives the guests who hold the key a hidden layer
on top. Unlike an in-joke, it never scores below its surface layer for the
room: the shelter costs the outsiders nothing. -/
theorem shelter_never_costs_the_room {Guest : Type*} [Fintype Guest]
    (surface hidden : Guest → ℝ) (shares : Guest → Bool)
    (hiddenNeverHurts : ∀ g, 0 ≤ hidden g) :
    ∑ g, surface g ≤ ∑ g, (surface g + (if shares g = true then hidden g else 0)) := by
  apply Finset.sum_le_sum
  intro g _
  split_ifs
  · linarith [hiddenNeverHurts g]
  · linarith

/-! # 9. How information survives (after Nowak, Evolutionary Dynamics) -/

/-! ## 9a. Error threshold for memory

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

/-! ## 9b. Memories competing for context (replicator dynamics)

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

/-! ## 9c. A running bit spreading through the room (Moran fixation)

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

/-! ## 9d. Direct reciprocity (one of Nowak's five rules)

Each round a guest can pay `c` to give the other `b`; `w` is the chance of
another round. Tit-for-tat against itself earns `(b - c) / (1 - w)`; a
defector against tit-for-tat earns `b` once. Cooperation holds iff
`c ≤ w * b`, Nowak's `w > c / b`. -/

theorem reciprocity_holds_iff (b c w : ℝ) (hw : w < 1) :
    b ≤ (b - c) / (1 - w) ↔ c ≤ w * b := by
  rw [le_div_iff₀ (by linarith)]
  constructor <;> intro h <;> nlinarith

/-! ## 10. Nucleation: when a pattern becomes a rule

A pattern seen `n` times saves `saved` bits each time it is reused once it is
stored as a rule, and the rule costs `upkeep` bits to keep. Its gain in
description length (MDL) is `n * saved - upkeep`. It is stored when that
gain clears the noise floor `floor`. -/

def mdlGain (n saved upkeep : ℝ) : ℝ := n * saved - upkeep

/-- A pattern becomes a rule exactly above a critical frequency. -/
theorem pattern_nucleates_iff (n saved upkeep floor : ℝ) (hs : 0 < saved) :
    floor < mdlGain n saved upkeep ↔ (upkeep + floor) / saved < n := by
  unfold mdlGain
  rw [div_lt_iff₀ hs]
  constructor <;> intro h <;> linarith

/-- Noise saves nothing when reused, so it never becomes a rule. -/
theorem noise_never_nucleates (n saved upkeep floor : ℝ) (hn : 0 ≤ n)
    (hs : saved ≤ 0) (hu : 0 ≤ upkeep) (hf : 0 ≤ floor) :
    mdlGain n saved upkeep ≤ floor := by
  unfold mdlGain
  nlinarith [mul_nonpos_of_nonneg_of_nonpos hn hs]

/-- With no upkeep, any pattern that saves anything is worth keeping. -/
theorem free_memory_always_nucleates (n saved : ℝ) (hn : 0 < n) (hs : 0 < saved) :
    0 < mdlGain n saved 0 := by
  unfold mdlGain
  rw [sub_zero]
  exact mul_pos hn hs

/-! Landau picture: an order parameter `φ` (how strongly the rule is held)
with free energy `a * φ^2 + b * φ^4`. When `a ≥ 0` the only minimum is
`φ = 0` (no rule); when `a < 0` a held rule has lower energy. This is a
pitchfork bifurcation at `a = 0`. -/

theorem no_order_when_a_nonneg (a b φ : ℝ) (ha : 0 ≤ a) (hb : 0 ≤ b) :
    0 ≤ a * φ ^ 2 + b * φ ^ 4 := by
  positivity

theorem order_wins_when_a_neg (a b : ℝ) (ha : a < 0) (hb : 0 < b) :
    ∃ φ : ℝ, a * φ ^ 2 + b * φ ^ 4 < 0 := by
  set t := -a / (2 * b) with ht_def
  have ht : 0 < t := div_pos (by linarith) (by linarith)
  refine ⟨Real.sqrt t, ?_⟩
  have h2 : Real.sqrt t ^ 2 = t := Real.sq_sqrt ht.le
  have h4 : Real.sqrt t ^ 4 = t ^ 2 := by
    rw [show Real.sqrt t ^ 4 = (Real.sqrt t ^ 2) ^ 2 by ring, h2]
  rw [h2, h4]
  have hbt : b * t = -a / 2 := by
    rw [ht_def]
    field_simp
  have key : a * t + b * t ^ 2 = t * (a / 2) := by
    calc a * t + b * t ^ 2 = t * (a + b * t) := by ring
      _ = t * (a / 2) := by rw [hbt]; ring
  rw [key]
  exact mul_neg_of_pos_of_neg ht (by linarith)

/-- Tying them together: a pattern above its critical frequency is one whose
held state has lower Landau energy, with `a = upkeep + floor - n * saved`. -/
theorem pattern_crystallizes (n saved upkeep floor b : ℝ) (hb : 0 < b)
    (above : floor < mdlGain n saved upkeep) :
    ∃ φ : ℝ, (upkeep + floor - n * saved) * φ ^ 2 + b * φ ^ 4 < 0 := by
  unfold mdlGain at above
  exact order_wins_when_a_neg _ _ (by linarith) hb

theorem pattern_dissolves (n saved upkeep floor b φ : ℝ) (hb : 0 ≤ b)
    (below : mdlGain n saved upkeep ≤ floor) :
    0 ≤ (upkeep + floor - n * saved) * φ ^ 2 + b * φ ^ 4 := by
  unfold mdlGain at below
  exact no_order_when_a_nonneg _ _ _ (by linarith) hb

/-! ## 11. The party reward theorem (DRAFT: written 2026-12-10, not yet checked)

One statement for the reward, in one model. Each guest predicts what comes
next. `expSurprise truth pred` is how surprised a prediction is on average
over what really happens. Its floor is `expSurprise truth truth`, the surprise
of a perfectly calibrated guest: the entropy of what happens, the part no one
can remove (section 1's noise floor, now derived instead of assumed).

The reward of a moment (here, a callback) is the drop in expected surprise,
summed over everyone at the party. The theorem says, at once:
1. it is never negative (sections 2 and 4),
2. only the guests who hold the key count (section 4),
3. it is at most the resolvable surprise, prior surprise minus the floor,
   summed over the party (section 1),
4. handing the key to more guests never lowers it (section 4).
-/

/-- Expected surprise of a prediction, averaged over what really happens. -/
noncomputable def expSurprise {Next : Type*} [Fintype Next] (truth pred : Next → ℝ) : ℝ :=
  -∑ y, truth y * Real.log (pred y)

/-- A callback's gain (section 4) is exactly the drop in expected surprise. -/
theorem callbackGain_is_surprise_drop {Next : Type*} [Fintype Next]
    (truth withCallback withoutCallback : Next → ℝ) :
    callbackGain truth withCallback withoutCallback =
      expSurprise truth withoutCallback - expSurprise truth withCallback := by
  unfold callbackGain expSurprise
  simp only [mul_sub, Finset.sum_sub_distrib]
  ring

/-- The party's reward for a moment: every guest's drop in expected surprise. -/
noncomputable def partyReward {Guest Next : Type*} [Fintype Guest] [Fintype Next]
    (truth : Next → ℝ) (prior : Guest → Next → ℝ) (shares : Guest → Bool) : ℝ :=
  ∑ g, (expSurprise truth (prior g) - expSurprise truth (afterCallback truth prior shares g))

theorem partyReward_eq_callbackValue {Guest Next : Type*} [Fintype Guest] [Fintype Next]
    (truth : Next → ℝ) (prior : Guest → Next → ℝ) (shares : Guest → Bool) :
    partyReward truth prior shares = partyCallbackValue truth prior shares := by
  unfold partyReward partyCallbackValue
  exact Finset.sum_congr rfl (fun g _ => (callbackGain_is_surprise_drop _ _ _).symm)

/-- The party reward theorem. -/
theorem party_reward_theorem {Guest Next : Type*} [Fintype Guest] [Fintype Next]
    (truth : Next → ℝ) (prior : Guest → Next → ℝ) (shares shares' : Guest → Bool)
    (hp : ∀ y, 0 < truth y) (hq : ∀ g y, 0 < prior g y)
    (hps : ∑ y, truth y = 1) (hqs : ∀ g, ∑ y, prior g y ≤ 1)
    (more : ∀ g, shares g = true → shares' g = true) :
    0 ≤ partyReward truth prior shares ∧
    partyReward truth prior shares =
      ∑ g ∈ univ.filter (fun g => shares g = true),
        (expSurprise truth (prior g) - expSurprise truth truth) ∧
    partyReward truth prior shares ≤
      ∑ g, (expSurprise truth (prior g) - expSurprise truth truth) ∧
    partyReward truth prior shares ≤ partyReward truth prior shares' := by
  have resolvable : ∀ g, 0 ≤ expSurprise truth (prior g) - expSurprise truth truth := by
    intro g
    have h := insider_never_loses truth (prior g) hp (hq g) hps (hqs g)
    rw [callbackGain_is_surprise_drop] at h
    exact h
  have insiders : partyReward truth prior shares =
      ∑ g ∈ univ.filter (fun g => shares g = true),
        (expSurprise truth (prior g) - expSurprise truth truth) := by
    rw [partyReward_eq_callbackValue, only_insiders_count]
    exact Finset.sum_congr rfl (fun g _ => callbackGain_is_surprise_drop _ _ _)
  refine ⟨?_, insiders, ?_, ?_⟩
  · rw [insiders]
    exact Finset.sum_nonneg (fun g _ => resolvable g)
  · rw [insiders]
    exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.filter_subset _ _)
      (fun g _ _ => resolvable g)
  · rw [partyReward_eq_callbackValue, partyReward_eq_callbackValue]
    exact sharing_the_key_never_hurts truth prior shares shares' hp hq hps hqs more

/-- The noisy TV, at party scale: if every guest already predicts as well as
anyone can (pure noise, or nothing new), the moment pays nothing. -/
theorem nothing_to_resolve_pays_nothing {Guest Next : Type*} [Fintype Guest] [Fintype Next]
    (truth : Next → ℝ) (prior : Guest → Next → ℝ) (shares : Guest → Bool)
    (hp : ∀ y, 0 < truth y) (hq : ∀ g y, 0 < prior g y)
    (hps : ∑ y, truth y = 1) (hqs : ∀ g, ∑ y, prior g y ≤ 1)
    (alreadyCalibrated : ∀ g, prior g = truth) :
    partyReward truth prior shares = 0 := by
  have h := party_reward_theorem truth prior shares shares hp hq hps hqs (fun _ h => h)
  have lo := h.1
  have hi := h.2.2.1
  simp only [alreadyCalibrated, sub_self, Finset.sum_const_zero] at hi
  linarith

end Automat
