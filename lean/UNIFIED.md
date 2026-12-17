# AUTOMAT, unified: how the theorems fit together

This is the map for `AutomatUnified.lean` (sections 36 to 46). It reads all the Lean so far:

- the original sections 1 to 10 (`AutomatTheorems.lean`, in the project files),
- sections 11 to 24 and 31 to 35 (`AutomatGeneral.lean`, PRs 8, 10, 17 and 21),
- sections 25 to 30 (`AutomatCompanion.lean`, PR 11).

It asks one question: how many ideas are really underneath? The first answer was three master theorems and one currency. Section 42 then grows them into one tree with a single root, keep what pays, planted in a single law about the world: an account that can't be overdrawn. Lean shows where that law is needed and that keep-what-pays can't stand in for it. Most of the earlier results are special cases of them, and the new file proves that in Lean. Wherever it says an old theorem "follows", the old statement is copied word for word into the new file and proved there from the master, so Lean checks the claim. It has no `sorry`.

Every connection below carries one of three labels:

- **Proved.** Lean checks it in `AutomatUnified.lean`.
- **Assumed.** It enters as a named hypothesis on a theorem, never as an `axiom`. Whatever follows from it is proved.
- **Metaphor.** It's a picture that helps, and no theorem stands behind it.

## The picture

```
            ROOT: keep what pays (the gate, 38)
                         │
           ┌─────────────┴──────────────┐
           ▼                            ▼
   its switch point:              what it keeps is paid into
   THE THRESHOLD (37)             THE LEDGER (36)
   break_even is proved           keep_what_pays_into_the_ledger (42)
   from the gate                         │
           │                             │  needs ONE LAW about the world:
   nucleation, grounding,                │  the account is drawn down only by
   meta-learning, spot checks,           │  learning, and never goes below zero
   reciprocity                           │  (ledger_needs_a_world_law shows
                                         │   keep-what-pays can't supply it)
                                         ▼
                         fun bound, uncertainty ledger, teacher
                         and learner, gain one, the endless game
                                         │
              currency: grounded bits per check (39)
                                         │
              LANDAUER (40, assumed): energy ≥ checks × bits erased × k_B T ln 2
```

## 36. One ledger (proved)

There's a potential `Φ` that is never negative: surprise above the floor, uncertainty, or a group's total gap. Each step, learning `L` takes from it and an inflow `C` adds to it. Learning feeds part of the inflow back, at most `k` per bit learned. That `k` is section 24's loop gain. The rest, `E`, comes from outside the loop.

**Master theorem** (`master_ledger_bound`): `(1 − k) · Σ L ≤ Φ₀ + Σ E`.

From it comes **the endless-game theorem** (`endless_needs_gain_or_ground`). Learning that grows without bound needs either a gain of at least one, or outside input that itself grows without bound. There is no third way. More bodies don't help, a cleverer network doesn't help, and neither does chaos.

These earlier theorems are re-derived from the master, word for word:

| Earlier theorem | Section | What plays `Φ`, `L`, `E`, `k` |
|---|---|---|
| `fun_bounded_by_resolvable_surprise` | 1 | surprise above the floor, fun, none, 0 |
| `fun_bounded_by_regions` | 11 | the same, region by region |
| `uncertainty_ledger`, `learning_is_fed_by_the_world` | 14 | uncertainty, learning, created + forgotten, 0 |
| `equilibrium_learning_runs_out` | 15 | uncertainty from time `T`, learning, none, 0 |
| `forgetting_is_fake_fun` | 21 | the identity behind the master |
| `learner_keeps_pace_with_teacher`, `finite_teacher_finite_learner` | 19, 26 | the learner's uncertainty, its learning, **the teacher's learning**, 0 |
| `watching_a_still_person_runs_out` | 27 | the watcher, with a teacher who never learns |
| `group_learning_is_finite`, `endless_group_needs_gain_one` | 24 | the group's total gap, its learning, none, `k` |

Read this way, a teacher is just outside input, and so is the flip's new game. Section 24's "gain one" result and section 19's "infinite teacher" result are the two halves of one theorem.

Not re-derived, though they fit the same pattern: `flip_to_a_gap_pays` (21), `geometric_fun` and the zone of proximal development (26), `flat_gap_feed_teaches_nothing` (28), `dark_room_pays` (11) and `bounded_group_fun_averages_out` (24). Each of them is the ledger identity with a particular `Φ`. They're short already, so restating them would add little.

## 37. One threshold (proved)

**Master theorem** (`break_even`): with `a > 0`, `floor < n·a − u` holds exactly when `(u + floor)/a < n`. Picture `n` uses, each worth `a`, against a one-off cost `u`.

| Earlier theorem | Section | `n` | `a` | `u` |
|---|---|---|---|---|
| `pattern_nucleates_iff` | 10 | uses | bits saved per use | upkeep |
| `shared_rule_nucleates_iff` | 13 | uses summed over tasks | bits saved | upkeep, paid once |
| `meta_learning_pays_iff` | 13 | tasks past the first | shared structure | upkeep |
| `symbol_grounds_iff` | 15 | bite rate | casts × bits per bite | upkeep |
| `rule_beats_context_iff` | 15 | reuses | context cost − rule cost per use | upkeep |
| `split_casts_bar` | 25 | bite rate | casts × bits ÷ vocabulary | upkeep |
| `spot_checks_deter_lies` | 32 | check rate | value of being trusted | gain from a lie |
| `reciprocity_threshold` (Nowak's `w ≥ c/b`) | 9d | chance of another round | benefit | cost |

The spot-check row is the surprise in the table. Deterring a liar is nucleation with the roles renamed. The listener keeps a check habit exactly when enough checks pay for what a lie would gain.

Same shape, but not derived here: the memory error threshold (9a, `L·u < log A`), which is break-even in log space and would need `exp`, and the vocabulary spurt (29).

## 38. One gate (proved)

**Master theorem** (`keep_what_pays_is_best`). Take items with net values `v`. Keeping exactly the ones with `v > 0`, which is the gate, earns at least as much as any weighting between 0 and 1. What the gate keeps of `v` is `max 0 v` (`gate_mul_self`).

Re-derived from it: `gate_never_hurts` and `gate_is_best_trust` (31), `discovered_beats_handpicked` (13), `keep_or_drop_minimizes_code_length` (18) and `gated_broadcast_never_hurts` (31).

**The bridge between 37 and 38** (`nucleation_is_the_gate`): a pattern becomes a rule exactly when the gate is open on its gain above the floor. **The trust gate and keep-or-drop are the same switch.** One is applied to a partner's messages and the other to the learner's own patterns.

**Gate and ledger** (`gated_judge_keeps_gain`, 24 + 31): a gated partner adds something non-negative to the gain. So it can never push a listener from the endless side of the endless-game theorem to the freezing side.

## 39. Grounded bits per check (proved, with one honest limit)

This is the quantity the question was pointing at. A check is a yes/no question put to the world, so the rate that matters is grounded bits per check.

- **A yes/no check carries at most one bit** (`yes_no_checks_carry_at_most_one_bit`). Any strategy that tells `N` things apart in `k` checks, however adaptive, has `N ≤ 2^k`. This is new.
- **A blind check carries far less** (`blind_checks_carry_little`). With checks of the form "is it this one?", telling `N` things apart needs `N ≤ k + 1`. This is section 33's bound, now stated as identification.
- **Checks needed** (`checks_needed`): at `ρ` grounded bits per check, `H` bits take at least `H/ρ` checks. Section 31's `channel_caps_teaching` is the same bound read the other way. It's restated and proved next to it, not derived from it.
- **The ledger in bits per check** (`grounded_ledger`): if the only outside input is checks worth `ρ` each, then after `T` checks a learner with gain `k < 1` has learned at most `(Φ₀ + Tρ)/(1 − k)`.

The gap between `log₂ N` and `N − 1` is what structure buys, and so is a partner's true hint (section 33's `true_hint_bounds_search`).

**The honest limit.** Grounded bits per check ties together search (33), the channel cap (31), the ledger (36) and energy (40). It is not behind gain-one freezing, though. The gain is a ratio of surprise created to surprise learned, and nothing about it depends on how bits arrive. So "one quantity behind everything" overstates it. The truer picture has three master theorems, with grounded bits per check as the currency that the ledger's outside input is paid in.

## 40. Landauer: the linear floor (assumed)

Landauer's principle (1961) says erasing one bit at temperature `T` dissipates at least `k_B T ln 2`. It enters as a hypothesis, `landauer`, and is not proved. A second hypothesis, `erases`, says each check ends by erasing at least `b` bits. That second one is about the hardware: a reversible computer can in principle check without erasing, so `b` may be zero. The constants `k_B` and `ln 2` are parameters.

What follows, proved under those assumptions:

- **Energy is at least linear in the number of checks** (`energy_linear_in_checks`): `K · b · k_B T ln 2`.
- **Blind search** (`blind_search_energy`): telling `N` apart costs at least `(N − 1) · b · k_B T ln 2`. That's linear in `N`.
- **Structured search** (`structured_search_energy`): with yes/no checks only `k ≥ log₂ N` checks are forced, so the floor is **logarithmic in `N`**. The linear floor is a floor on checks. It's linear in `N` only when the checks are blind.
- **Colder is cheaper** (`colder_is_cheaper`): the floor per bit rises with temperature.
- **Dropping costs energy** (`dropping_costs_energy`): dropping `m` bits erases them. Keeping them, or moving them to an SSD, erases nothing now. That postpones the cost without cancelling it, and keeping pays upkeep instead.

**Is the linear floor noise?** In part, but this is a **metaphor plus a physics fact**, not a theorem here. `k_B T` is the energy of thermal noise. A bit has to be held more firmly than the jiggling around it, and erasing it dumps it into the surroundings as heat. So the floor per bit is the price of keeping signal apart from noise. The *linear* part has a different source. It comes from the number of checks, which is linear in `N` only for blind search. Nothing in the Lean links `k_B T` to the noise floor of sections 1 and 18. Those are floors in bits of surprise, and this one is in joules per bit erased. They rhyme, but no theorem connects them.

## 41. A divergence of a thing from itself is zero (proved)

`passing_teaches_the_judge_nothing` (19) and `independent_talk_carries_no_ground` (31) were proved separately. Both are one lemma, `divergence_from_self`: any f-divergence with `f(1) = 0` of a distribution from itself is zero. The KL divergence is the case `f = log`. Both old statements are re-derived from it.

## 42. One tree (proved, with the split located exactly)

The author's point was that the theory should be one tree, because enforcing a division keeps it from converging. Here is how far that goes in Lean.

**The threshold folds into the gate completely (proved).** `break_even` is now proved from the gate (`gate_open_iff`). The threshold is where the gate flips when value is linear in uses. So nucleation, grounding, meta-learning, spot checks and reciprocity all hang from the gate.

**The gate and the ledger share one trunk (proved).** `keep_what_pays_into_the_ledger` is about one agent doing one thing. Each step an offer arrives, the gate keeps it or drops it, and what it keeps is learned and drawn from the account `Φ`. The theorem is one chain: any other policy learns no more than the gate, and the gate learns no more than the ledger allows, `(1 − k)·Σ kept ≤ Φ₀ + Σ outside input`. Both earlier masters come back out of it: `gate_from_the_trunk` and `ledger_from_the_trunk`.

**Where the split is forced (proved).** The two links of the chain don't have the same standing.

1. **The gate holds in every world.** It's arithmetic, with no hypotheses.
2. **The ledger needs a law about the world.** The account is drawn down only by learning and never goes below zero. `ledger_needs_a_world_law` shows that keep-what-pays can't supply that law. A learner that keeps exactly what pays, with an account that stays non-negative, still learns without bound when nothing ties the account to the learning.

So the tree has **one root, keep what pays, planted in one law: an account that can't be overdrawn.** The law isn't a second rule the agent follows. It's the ground the rule grows in, meaning the noise floor, the fact that uncertainty can't go below zero, and conservation of what can be learned. Calling the world "the gate one level down" would be a **metaphor**, and nothing proves it.

**A second, smaller split (proved).** The trunk never unlearns (`trunk_never_unlearns`), because what the gate keeps is never negative. So the ledger comes back out of the trunk only for non-negative learning. The general ledger of section 36 also allows negative steps, which a gated learner never takes. That doesn't cut the tree: the gated learner just lives on the non-negative branch of the ledger.

**Still outside the tree.** The list under "What stays separate" below still stands. Most of it is dynamics (rhythm, the dance, replicators, the flip counter) rather than keeping or accounting.

## 43. Separate senses freeze where a shared ledger keeps learning (proved, with the condition)

Give each sense (or encoder) its own ledger and its own prediction space, and each one can learn only its own statistics, down to its own floor. A shared ledger predicts the senses together, and its floor sits lower by the cross-sense **mutual information** `I`, which is what one sense tells you about the other.

- **Separate ledgers sit in a dark room** (`separate_ledgers_freeze`). Once each sense is at its floor, neither earns more fun.
- **A shared ledger at the same moment keeps learning** (`shared_ledger_keeps_learning`, `shared_ledger_gains_at_most`). It starts where the separate ones stopped and has exactly `I` left to learn, never more.
- **`I` is the floor gap, and it's never negative** (`floor_gap_is_mutual_information`, `separate_models_pay_extra`). Both are proved: the chain rule `I = H(A) + H(B) − H(A,B)`, and Gibbs' inequality.
- **The condition is `I > 0`.** With independent senses, `I = 0` (`independent_senses_share_nothing`, which is section 41's lemma again), and the shared ledger sits in the same dark room. So the claim doesn't hold in general. It holds exactly when the senses share structure.
- **Binding is nucleation** (`shared_space_nucleates_iff`). A shared space costs upkeep and saves `I` bits per use, so it's worth building past section 37's threshold. The gate decides it too, so this result sits inside the one tree.

**The Turing test, sense by sense** (`senses_match_one_at_a_time`, `bound_judge_still_learns`). Take a person whose two senses always agree (lips and voice), and a machine that gets each sense right on its own but lets them drift independently. Every single-sense judge learns nothing, which is section 19. A judge who binds the two still gains `log 2` per sample. So passing is relative to the judge's ledger, and a judge who keeps binding more senses keeps the game open. That's one concrete way the Turing test becomes infinite.

**What is not claimed.** That real encoders reach these floors. Also, the freezing is about separate **prediction spaces (decoders)**, not separate **encoders**. Slepian–Wolf (1973), which is not proved here, says separately encoded senses can still be compressed down to the joint rate `H(A,B)`, as long as one decoder sees them together. So the thing that must be shared is the place where prediction happens.

## 44. The Turing test is a game (proved, and it's known math)

**Nash equilibria already in the Lean, before this section.** None were general. There were three particular ones: babbling (section 32, `babbling_is_an_equilibrium`), the tit-for-tat condition (9d, `reciprocity_holds_iff`) and truth as a best reply for an aligned partner (32). Nash's existence theorem is not formalised.

**The imitation game.** The person sends messages with distribution `p`, and the machine picks `q`. The judge picks a test `D`, the chance of saying "person" on each message, and scores its advantage, `Σ p·D − Σ q·D`. The machine scores the negative. This is the zero-sum game a GAN plays (Goodfellow et al., 2014), in its total-variation form. These results are standard for that game. The new part is reading them through the ledger.

- **Perfect imitation is a Nash equilibrium** (`imitation_is_a_nash_equilibrium`). The machine copies the person and the judge flips a coin, and neither gains by moving alone.
- **It's the only resting point for the machine** (`any_flaw_can_be_caught`). Against any other `q`, the test "say person where the person is more likely" earns a positive advantage.
- **The judge learns nothing there** (`judge_belief_never_moves`). Bayes leaves its belief exactly where it was, so its uncertainty about "person or machine?" never falls. That makes it section 19's **stuck** equilibrium, not a grounded one, and a stuck equilibrium costs words forever (`stuck_equilibrium_costs_words_forever`, restated).
- **Binding a new sense breaks it** (`binding_breaks_the_equilibrium`). The machine of section 43 sits at this equilibrium on each sense alone. On the pair, the test "say person when the senses agree" earns the judge an advantage of 1/2.

So **the infinite Turing test is a sequence of these games.** Each time the machine reaches the equilibrium on what the judge binds, the judge's ledger is stuck. The game goes on only if the judge binds something new, which is section 43, or the flip finds a new game, which is section 16. That's section 42's endless-game theorem from the judge's side: the outside input has to keep coming. This last step is an interpretation that strings the proved pieces together. No single theorem covers it.

## 45. Replicator dynamics under the gate (proved, with conditions)

Section 9b's replicator: strategies hold shares, and each step a share grows with its fitness over the average. With a gated listener, fitness is a baseline `b > 0` plus what passes the gate. So an ungrounded strategy (a mimic, a babbler, a confabulator) earns only the baseline.

- **Shares stay shares** (`repRun_isDist`), and **ratios follow fitness** (`replicator_ratio`).
- **What isn't grounded dies out** (`gated_replicator_drops_the_ungrounded`). If any grounded strategy (value `g > 0`) has a positive share, every ungrounded strategy's share falls below any `ε` and stays there, geometrically, at rate `b/(b + g)`.
- **Without the gate, the mimic is fed** (`ungated_replicator_feeds_the_mimic`). Fitness becomes what a strategy claims, so a mimic that claims more than an honest strategy grows against it.

**Conditions, stated honestly.** Fitness is fixed (it doesn't depend on the shares), time is discrete, and a grounded strategy has to be present at the start. The theorem says the population converges toward grounded strategies. It doesn't say the *imitation game* converges to a grounded equilibrium, and it can't. Section 44 shows the imitation equilibrium is stuck by construction, because the judge's evidence there is zero. What lifts it is new grounding, not more selection.

## 46. Checks with any number of answers, and changing base (proved)

Section 39 counts yes/no checks. A check can have more answers than two: a decimal digit has ten. Three kinds of statement sit side by side here, and the difference between them is the point.

| Theorem | Kind | What it says |
|---|---|---|
| `b_way_checks_carry_at_most_log_b_bits` | A ceiling | `k` checks with `b` answers each tell at most `b ^ k` things apart, however adaptive. One such check carries at most log₂ b bits. Section 39's `yes_no_checks_carry_at_most_one_bit` is the case `b = 2`, proved the same way. |
| `base_change_is_lossless` | Conservation | Writing a number in base `b` and reading it back gives the same number, for every base. An exact change of base loses nothing. (This is Mathlib's `Nat.ofDigits_digits`, restated.) |
| `fixed_digits_lose_information` | Loss | With `k` digits in base `b`, more than `b ^ k` numbers can't all get different codes: two must share one. |
| `ten_needs_four_bits` | Loss, an example | Ten values don't fit in three bits. One decimal digit is about 3.32 bits, so digits and bits never line up exactly. |

**What it is not.** None of these is the ledger's conservation law (section 36). The ledger is a balance assumed about the world. These are facts about counting. The ceiling says how much a check *can* carry; conservation holds only for an exact, reversible change of code; loss comes from forcing many things into too few codes.

## Duplicates found

| Duplicate | Where | Now |
|---|---|---|
| `mdlGain` defined three times | sections 10, 13, 25 | one definition in 37 (the files still repeat it so each can be pasted alone) |
| `learner_keeps_pace_with_teacher`, same statement, two proofs | 19 and 26 | one corollary of the master ledger |
| `still_teacher_closes_the_zone` = `finite_teacher_finite_learner` | 26 and 19 | one corollary |
| Sections 9a to 9d repeated in `NowakDrafts.lean` | project files | not touched; `NowakDrafts.lean` can go |
| Telescoping sums of drops, redone in each file | 1, 11, 14, 17, 18, 21, 24, 28 | `ledger_identity` |
| KL of identical distributions is zero, proved twice | 19, 31 | `divergence_from_self` |

## What stays separate

These don't reduce to the three masters, and forcing them would be dishonest. HKB rhythm (6), the four squares (3), booking (7), fog (8), the Landau picture (10), replicator and Moran dynamics (9b, 9c), the Pareto front (12), the flip's pressure counter (16), epiplexity as weighted fun (17), the workspace (22), the two-partner dance (23), cheap-talk equilibria and the selective liar (32), the quantum lower bound and the diagonal (35), and consensus release (30). The dance does use the ledger inside its proof. Its main result, that the dance never freezes, is about the flip, though, and the flip is a different mechanism.

## What is not claimed

- That the robot's real signals obey these idealised ledgers. That gets measured, not proved.
- Anything about P vs NP. Section 34's check-versus-find gap stays a parameter.
- Landauer's principle itself, and that real checks erase bits.
- That superposition, Grover or AIXI connect to the masters beyond what sections 33 to 35 already state. Superposition stays a metaphor.

## Checks

`AutomatUnified.lean` has 81 theorems, and 27 of them are earlier theorems re-derived. It compiles with Lean 4.36.0 and Mathlib v4.36.0, built from source with targeted imports in place of `import Mathlib`. There are no errors and no `sorry`. `#print axioms` on all 76 shows only `propext`, `Classical.choice` and `Quot.sound`. A script compared each re-derived statement, whitespace aside, with its original in `AutomatTheorems.lean`, `AutomatGeneral.lean` (PR 21) and `AutomatCompanion.lean` (PR 11), and all 27 match.

Section 46 (5 theorems, 2026-12-14) was checked on its own with Lean 4.36.0 and Mathlib v4.36.0 built from source, importing `Mathlib.Data.Fintype.BigOperators` and `Mathlib.Data.Nat.Digits.Defs`, with `open Finset` as in this file. No errors, no warnings, no `sorry`. `#print axioms` on its four main theorems shows only `propext`, `Classical.choice` and `Quot.sound`. It uses no definition from earlier sections, and its names are new to this file. The whole file was not recompiled for this change.
