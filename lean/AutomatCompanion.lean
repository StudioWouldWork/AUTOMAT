/-
AUTOMAT, the companion: theorems behind the World Map design (formerly Play Hooky).

Sections 25 to 30 follow on from AutomatGeneral.lean (sections 11 to 24; section 24, three
bodies or any number, is in PR #10).
They cover one cry against many words, Vygotsky's zone of proximal
development, learning about someone without them learning back, and why
engagement feeds are noisy TVs or dark rooms while bridging feeds are not,
what a vocabulary spurt would tell us, and why a work released by
consensus is positive-sum.

Lean 4 + Mathlib. This file stands alone: paste it into
https://live.lean-lang.org (pick "Stable Release") to check it. The few
definitions it shares with the other files (`mdlGain`, the learning ledger)
are repeated here under their own namespace, so the files can be pasted
separately without a clash.

Plain-language guide: docs/world-map.md, Part III.
-/
import Mathlib

open Finset

namespace AutomatCompanion

/-! ## 25. One cry or many words

A creature that says its own name has a vocabulary of one: a single cry,
cast every time. A creature with words splits the same number of casts
across many symbols. Grounding is the fishing game of section 15: a symbol
is kept, grounded, when the bites it earns pay its upkeep. -/

/-- The keep-or-drop gain, repeated from the main file: `n` uses, each
saving `saved` bits, minus a one-off `upkeep`. -/
def mdlGain (n saved upkeep : ℝ) : ℝ := n * saved - upkeep

/-- Splitting the casts raises the bar. With `C` casts in total spread
evenly across `V` symbols, each symbol grounds exactly when its bite rate
clears `V * (upkeep + floor) / (C * saved)`: the bar grows in proportion to
the size of the vocabulary. -/
theorem split_casts_bar (C V b saved upkeep floor : ℝ)
    (hC : 0 < C) (hV : 0 < V) (hs : 0 < saved) :
    floor < mdlGain (C / V * b) saved upkeep ↔
      V * (upkeep + floor) / (C * saved) < b := by
  unfold mdlGain
  rw [div_lt_iff₀ (mul_pos hC hs)]
  have e : C / V * b * saved = (b * (C * saved)) / V := by
    field_simp
  rw [e, lt_sub_iff_add_lt, lt_div_iff₀ hV]
  constructor <;> intro h <;> linarith

/-- The cry grounds first. If a symbol grounds as one of `V ≥ 1` symbols
sharing the casts, the same symbol, cast every time with the same bite
rate, grounds too. A cry is never harder to ground than any one word. -/
theorem cry_grounds_first (C V b saved upkeep floor : ℝ)
    (hC : 0 ≤ C) (hV : 1 ≤ V) (hb : 0 ≤ b) (hs : 0 ≤ saved)
    (word : floor < mdlGain (C / V * b) saved upkeep) :
    floor < mdlGain (C * b) saved upkeep := by
  unfold mdlGain at *
  have h1 : C / V ≤ C := div_le_self hC hV
  have h2 : C / V * b ≤ C * b := mul_le_mul_of_nonneg_right h1 hb
  have h3 : C / V * b * saved ≤ C * b * saved := mul_le_mul_of_nonneg_right h2 hs
  linarith

/-- When words win. Compare a cry (one symbol, saving `s1` bits a bite) with
`V` words sharing the same `C` casts (each saving `sV` bits a bite, at the
same bite rate `b`). The words' total gain minus the cry's gain is exactly
`C * b * (sV - s1) - (V - 1) * upkeep`. Words pay off once there are enough
bitten casts to cover the extra upkeep of `V - 1` more symbols, and only if
a word says more than the cry. With little data, the cry wins. -/
theorem words_minus_cry (C V b s1 sV upkeep : ℝ) (hV : V ≠ 0) :
    V * mdlGain (C / V * b) sV upkeep - mdlGain (C * b) s1 upkeep
      = C * b * (sV - s1) - (V - 1) * upkeep := by
  unfold mdlGain
  field_simp
  ring

/-! ## 26. The zone of proximal development

Vygotsky: the zone of proximal development is the distance between what a
learner can do alone and what it can do with help. In the ledger's terms,
take a region whose surprise sits `gap` above its noise floor. Alone, the
learner keeps a fraction `cAlone` of the gap each step; with a partner's
help it keeps `cHelp ≤ cAlone`. -/

/-- Fun in a region with a geometric gap: over `K` steps the learner earns
`gap * (1 - c ^ K)`. -/
theorem geometric_fun (floor gap c : ℝ) (K : ℕ) :
    ∑ n ∈ range K, ((floor + c ^ n * gap) - (floor + c ^ (n + 1) * gap))
      = gap * (1 - c ^ K) := by
  rw [Finset.sum_range_sub']
  ring

/-- What help adds in a region over `K` steps. -/
def zpdValue (gap cAlone cHelp : ℝ) (K : ℕ) : ℝ := gap * (cAlone ^ K - cHelp ^ K)

/-- Help adds exactly `zpdValue`: fun with help minus fun alone. -/
theorem help_adds_zpdValue (floor gap cAlone cHelp : ℝ) (K : ℕ) :
    ∑ n ∈ range K, ((floor + cHelp ^ n * gap) - (floor + cHelp ^ (n + 1) * gap))
      - ∑ n ∈ range K, ((floor + cAlone ^ n * gap) - (floor + cAlone ^ (n + 1) * gap))
      = zpdValue gap cAlone cHelp K := by
  rw [geometric_fun, geometric_fun]
  unfold zpdValue
  ring

/-- Outside the zone, part one: no gap. A region already mastered, or one
whose surprise is all noise floor, leaves nothing for help to add. -/
theorem no_gap_no_zone (cAlone cHelp : ℝ) (K : ℕ) : zpdValue 0 cAlone cHelp K = 0 := by
  simp [zpdValue]

/-- Outside the zone, part two: help that doesn't speed learning adds
nothing. This covers a region that can't be learned with or without help
(`cAlone = cHelp = 1`: the noisy TV). -/
theorem no_speedup_no_zone (gap c : ℝ) (K : ℕ) : zpdValue gap c c K = 0 := by
  simp [zpdValue]

/-- Inside the zone: a real gap above the floor, and help that speeds
learning, give help a positive value over any `K > 0` steps. -/
theorem zone_is_gap_plus_speedup (gap cAlone cHelp : ℝ) (K : ℕ)
    (hg : 0 < gap) (h0 : 0 ≤ cHelp) (faster : cHelp < cAlone) (hK : K ≠ 0) :
    0 < zpdValue gap cAlone cHelp K := by
  unfold zpdValue
  have h := pow_lt_pow_left₀ faster h0 hK
  nlinarith

/-- A teacher can always pick: among any nonempty set of regions there is
one where help adds the most. That region is the centre of the zone. -/
theorem zone_has_a_centre {Region : Type*} (R : Finset Region) (hR : R.Nonempty)
    (gap cAlone cHelp : Region → ℝ) (K : ℕ) :
    ∃ r ∈ R, ∀ x ∈ R, zpdValue (gap x) (cAlone x) (cHelp x) K
      ≤ zpdValue (gap r) (cAlone r) (cHelp r) K :=
  Finset.exists_max_image R (fun x => zpdValue (gap x) (cAlone x) (cHelp x) K) hR

/-- The zone only stays open while the teacher learns. This is the infinite
teacher theorem of section 19, repeated so this file stands alone. A's
new gaps (`createdA`) come from B changing, and B changes only by learning,
so A's total learning is at most its starting uncertainty plus B's. -/
theorem learner_keeps_pace_with_teacher (uA learnedA learnedB createdA : ℕ → ℝ)
    (stepA : ∀ n, uA (n + 1) = uA n - learnedA n + createdA n)
    (taught : ∀ n, createdA n ≤ learnedB n)
    (nonneg : ∀ n, 0 ≤ uA n) (N : ℕ) :
    ∑ n ∈ range N, learnedA n ≤ uA 0 + ∑ n ∈ range N, learnedB n := by
  have hl : ∀ n, learnedA n = (uA n - uA (n + 1)) + createdA n := by
    intro n; rw [stepA n]; ring
  have e : ∑ n ∈ range N, learnedA n
      = ∑ n ∈ range N, (uA n - uA (n + 1)) + ∑ n ∈ range N, createdA n := by
    rw [← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl (fun n _ => hl n)
  rw [e, Finset.sum_range_sub']
  have h2 : ∑ n ∈ range N, createdA n ≤ ∑ n ∈ range N, learnedB n :=
    Finset.sum_le_sum (fun n _ => taught n)
  linarith [nonneg N]

/-- So a teacher who stops learning closes the zone: once B's total
learning is capped at `L`, so is A's, at `uA 0 + L`. -/
theorem still_teacher_closes_the_zone (uA learnedA learnedB createdA : ℕ → ℝ)
    (stepA : ∀ n, uA (n + 1) = uA n - learnedA n + createdA n)
    (taught : ∀ n, createdA n ≤ learnedB n)
    (nonneg : ∀ n, 0 ≤ uA n) (L : ℝ) (capped : ∀ N, ∑ n ∈ range N, learnedB n ≤ L)
    (N : ℕ) : ∑ n ∈ range N, learnedA n ≤ uA 0 + L := by
  have h := learner_keeps_pace_with_teacher uA learnedA learnedB createdA stepA taught nonneg N
  linarith [capped N]

/-! ## 27. Watching without being watched

Surveillance is one-way learning: a watcher learns about a person while the
person learns nothing back. Put in the terms of section 22, the person has
a fixed budget of attention (`capacity` slots). Slots the person spends on
their own play teach them `rP` each. Slots taken by the watcher teach the
watcher `rW` each and teach the person nothing. -/

/-- Attention taken is learning lost. Taking `δ` more slots costs the
person exactly `δ * rP` of their own learning. -/
theorem attention_taken_is_learning_lost (capacity taken δ rP : ℝ) :
    rP * (capacity - taken) - rP * (capacity - (taken + δ)) = δ * rP := by
  ring

/-- Under a reciprocal score, taking more blocks never pays once the person
is the one learning less. Score the pair by the slower learner,
`min (person's learning) (watcher's learning)`, as the partner law asks. If
at `taken` the person is already the slower one, taking any more (`taken'`
≥ `taken`) cannot raise the score. -/
theorem reciprocal_score_stops_extraction (capacity taken taken' rP rW : ℝ)
    (hrP : 0 ≤ rP) (more : taken ≤ taken')
    (personSlower : rP * (capacity - taken) ≤ rW * taken) :
    min (rP * (capacity - taken')) (rW * taken')
      ≤ min (rP * (capacity - taken)) (rW * taken) := by
  rw [min_eq_left personSlower]
  have h : rP * (capacity - taken') ≤ rP * (capacity - taken) :=
    mul_le_mul_of_nonneg_left (by linarith) hrP
  exact le_trans (min_le_left _ _) h

/-- A one-way pair scores zero. If the person learns nothing back, the
reciprocal score is at most zero, however much the watcher learns. -/
theorem one_way_scores_zero (watcher : ℝ) : min 0 watcher ≤ 0 :=
  min_le_left _ _

/-- Extraction runs out. Under the partner-law assumption (all the new
uncertainty about a person comes from the person learning and changing), a
watcher whose subject has stopped learning can learn at most its starting
uncertainty about them. Keeping someone still keeps them predictable, and
then there is nothing left to learn. -/
theorem watching_a_still_person_runs_out (uW learnedW learnedP createdW : ℕ → ℝ)
    (stepW : ∀ n, uW (n + 1) = uW n - learnedW n + createdW n)
    (taught : ∀ n, createdW n ≤ learnedP n)
    (still : ∀ n, learnedP n = 0)
    (nonneg : ∀ n, 0 ≤ uW n) (N : ℕ) :
    ∑ n ∈ range N, learnedW n ≤ uW 0 := by
  have h := learner_keeps_pace_with_teacher uW learnedW learnedP createdW stepW taught nonneg N
  simp only [still, Finset.sum_const_zero, add_zero] at h
  exact h

/-! ## 28. Feeds: noisy TVs, dark rooms and bridges

A feed shows a person a stream of items. What the person learns from it is
the drop in their surprise above the floor. -/

/-- A feed that holds the gap still teaches nothing. If the person's
surprise stays a fixed `gap` above the floor, the feed pays zero fun over
any number of items. `gap = 0` is the dark room: everything is predicted,
the comfort of the familiar. `gap > 0` with surprise that never comes down
is the noisy TV: endless novelty with nothing in it to learn. Either way,
nothing is learned, however long the person scrolls. -/
theorem flat_gap_feed_teaches_nothing (floor : ℕ → ℝ) (gap : ℝ) (N : ℕ) :
    ∑ n ∈ range N, ((floor n + gap - floor n) - (floor (n + 1) + gap - floor (n + 1))) = 0 := by
  apply Finset.sum_eq_zero
  intro n _
  ring

/-- Disjoint feeds share nothing. Shared learning progress is summed over
the items both people see. If two people's feeds have no item in common,
their shared progress is zero: the feed has divided them. -/
theorem disjoint_feeds_share_nothing {Item : Type*} [DecidableEq Item]
    (A B : Finset Item) (hAB : Disjoint A B) (shared : Item → ℝ) :
    ∑ i ∈ A ∩ B, shared i = 0 := by
  rw [Finset.disjoint_iff_inter_eq_empty.mp hAB, Finset.sum_empty]

/-- A bridging score is the least any group gains, as in Community Notes'
bridging rank. An item with bridging score `s` gives every group at least
`s`. -/
theorem bridging_item_teaches_both (gainA gainB s : ℝ) (h : s ≤ min gainA gainB) :
    s ≤ gainA ∧ s ≤ gainB :=
  ⟨le_trans h (min_le_left _ _), le_trans h (min_le_right _ _)⟩

/-- Ranking by total engagement can divide where ranking by the bridge
would not. An item worth 3 to one group and 0 to the other beats an item
worth 1 to each on the total, and loses to it on the bridge. -/
theorem total_and_bridge_disagree :
    ((1 : ℝ) + 1 < 3 + 0) ∧ (min (3 : ℝ) 0 < min 1 1) := by
  norm_num

/-! ## 29. The vocabulary spurt: a plateau, then a rush

Children learn their first words slowly and then, often around 50 words,
much faster. McMurray (2007) showed that a spurt follows from words being
learned in parallel with varied difficulty, with no new mechanism. The
ledger offers a second cause, which predicts something different: a shared
rule ("sounds name things") nucleates once enough words share it
(`meta_learning_pays_iff` in AutomatGeneral.lean) and then makes every later
word cheaper. Here each word costs `c` exposures to ground alone; a shared
rule costs `upkeep` once and saves `s` exposures on every word after. -/

/-- With a budget of `B` exposures, the shared rule grounds more words than
learning each word alone, `(B - upkeep) / (c - s)` against `B / c`, exactly
when `B * s > upkeep * c`. Below that budget, paying for the rule is a
plateau; above it, a rush. -/
theorem spurt_after_nucleation (B c s upkeep : ℝ) (hc : 0 < c) (hs : s < c) :
    B / c < (B - upkeep) / (c - s) ↔ upkeep * c < B * s := by
  rw [div_lt_div_iff₀ hc (by linarith)]
  constructor <;> intro h <;> nlinarith

/-- The two causes differ in what happens to each word's cost. In the
parallel model the exposures a word needs don't depend on how many words
came before. With a shared rule, every word after nucleation needs `s` fewer.
So the cost of the `n`-th word, plotted against `n`, is flat in one model
and steps down in the other. That is the measurement that tells them
apart; a spurt in the vocabulary count alone does not. -/
theorem shared_rule_steps_cost_down (c s : ℝ) (hs : 0 < s) : c - s < c := by
  linarith

/-! ## 30. Making something together: consensus release and shared reach

The party makes something: a clip, a beat, a jam at the open mic. The work
is made of parts (each person's take), and `g i j` is what part `i` does for
member `j` when the work is posted: reach, credit, a laugh landed. Members
can be hurt by a part, too, a take that shows them badly, so `g i j` can be
negative. Release needs everyone's consent, but each member may veto only
parts, so the release never stalls the way Speedy did in "Runaround"
(`weighted_laws_can_stall`).

What keeps the loop going is not here but in PR #10's section 24
(`endless_group_needs_gain_one`): a group keeps learning forever only if each
bit learned creates at least as much new surprise for the others, a loop
gain of at least one, or if surprise comes from outside. For the open mic,
each thing made has to leave the others something to answer. -/

/-- Unanimous consent makes a release positive-sum for everyone. If every
member consents only to a release that doesn't hurt them, then every member
gains at least zero, and so does the party. -/
theorem consensus_release_hurts_no_one {Member : Type*} (M : Finset Member)
    (gain : Member → ℝ) (consents : ∀ j ∈ M, 0 ≤ gain j) :
    0 ≤ ∑ j ∈ M, gain j :=
  Finset.sum_nonneg consents

/-- Majority release can hurt someone. Three members, gains 2, 2 and -1:
two of three approve and the total is positive, yet one member loses. -/
theorem majority_release_can_hurt :
    (0 : ℝ) < 2 + 2 + (-1) ∧ (-1 : ℝ) < 0 := by
  norm_num

/-- Veto by part never stalls. Keep exactly the parts that nobody is hurt
by. Every member then gains at least zero from what is released. -/
theorem part_veto_release_hurts_no_one {Part Member : Type*}
    (P : Finset Part) (M : Finset Member) (g : Part → Member → ℝ)
    [DecidablePred (fun i => ∀ j ∈ M, 0 ≤ g i j)] (j : Member) (hj : j ∈ M) :
    0 ≤ ∑ i ∈ P.filter (fun i => ∀ j ∈ M, 0 ≤ g i j), g i j := by
  apply Finset.sum_nonneg
  intro i hi
  exact (Finset.mem_filter.mp hi).2 j hj

/-- ...and it keeps every part that everyone accepts: no part that hurts
nobody is ever lost to someone else's veto. -/
theorem part_veto_keeps_what_all_accept {Part Member : Type*}
    (P : Finset Part) (M : Finset Member) (g : Part → Member → ℝ)
    [DecidablePred (fun i => ∀ j ∈ M, 0 ≤ g i j)] (i : Part) (hi : i ∈ P)
    (accepted : ∀ j ∈ M, 0 ≤ g i j) :
    i ∈ P.filter (fun i => ∀ j ∈ M, 0 ≤ g i j) :=
  Finset.mem_filter.mpr ⟨hi, accepted⟩

/-- Shared reach is positive-sum where airtime is zero-sum. Stage time is
fixed, so one act's minute is another's loss (`airtime_is_zero_sum`). A
work posted by all its makers reaches the union of their audiences, which
is at least each maker's own audience. -/
theorem shared_post_reaches_each_audience {Member Person : Type*} [DecidableEq Person]
    (M : Finset Member) (audience : Member → Finset Person) (j : Member) (hj : j ∈ M) :
    (audience j).card ≤ (M.biUnion audience).card :=
  Finset.card_le_card (Finset.subset_biUnion_of_mem audience hj)

end AutomatCompanion
