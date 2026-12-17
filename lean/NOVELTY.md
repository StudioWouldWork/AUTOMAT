# What is novel in the AUTOMAT Lean files: an honest audit

Covers `AutomatTheorems.lean` (47 theorems), the party-reward draft, `NowakDrafts.lean`, and `AutomatGeneral.lean` (44 theorems). Written 2026-12-10.

## The short version

**No theorem here is new mathematics.** Every proof is a telescoping sum, Gibbs' inequality, a case split, a linear inequality, or an induction. A mathematician would call all of them easy. That is fine: their job is to check the logic of a reward design, not to advance mathematics.

What is new sits in two places. The first is **two findings about learning-progress rewards** that are, as far as I could find, not stated anywhere in this form. The second is **the framing that ties memory, context, grounding and meta-learning to one keep-or-drop rule**. The Lean is supporting evidence for both, not the contribution itself.

**Correction to README.md.** A Lean 4 formalization of the free energy principle already exists (the Active Inference Institute's `fep_lean`, and Friedman, 2026, "Towards Lean 4 Formalization of the Free Energy Principle"). So `free_energy_bounds_surprise` and `free_energy_is_surprise_plus_error` are not the first in Lean. The README's claim of "no Lean formalization of curiosity or intrinsic-motivation rewards" is about curiosity rewards specifically, and still stands as far as I found, but it should cite that work as the nearest neighbour.

## The closest prior work: epiplexity

Finzi et al. (2026), "From Entropy to Epiplexity" (arXiv:2601.03220), is the closest work to this whole bundle and should be cited first. They split data into structure a compute-bounded learner can extract (epiplexity) and what stays random to it (time-bounded entropy), define both by two-part MDL under a time bound, and estimate epiplexity as the area under the loss curve above its final level. Our noise floor is their time-bounded entropy, our real learning is their epiplexity, and our nucleation is the same two-part MDL choice. Their work is the general information theory, with real theorems (pseudorandom generators, factorization order) that are well beyond ours.

**What is ours, given theirs:**

- **The keep-or-drop rule as an online, per-rule decision inside an agent**, including across tasks (`category_invisible_in_any_one_task`, `meta_learning_pays_iff`) and against context (`rule_beats_context_iff`). They define the optimal program; we give the incremental rule an agent can run, and its threshold.
- **The split used inside an agent's reward.** They measure data; an agent chooses its data. The dark-room split (`trajectory_fun_splits`) and floor-before-rectify (`jitter_earns_resolution_strokes`) are what goes wrong when the split is turned into a curiosity reward along a self-chosen trajectory.
- **The flip** (`stale_basin_triggers_flip`, `learning_holds_off_flip`): what to do when epiplexity nearby has run out.
- **The bridge** (`code_length_splits`, `area_above_final_is_weighted_fun`): total surprise = floor + area, and area = time-weighted fun, which connects their estimator to our first law. These are easy identities, but they make the mapping exact.

## Group A: findings that look new (small, but real)

| Result | Why it might be new | Closest prior work |
| --- | --- | --- |
| **Floor before the positive part** (`jitter_earns_resolution_strokes`, `resolution_strokes_need_the_floor_first`) | Rectified learning progress, counting only the drops, can be farmed forever by a signal that just jitters above its floor. The noise floor or precision weighting must be applied *before* rectifying, not after. I found the noisy-TV problem and its LP fix stated many times, but not this ordering constraint. | Schmidhuber (1991, 2010), compression progress; Oudeyer, Kaplan and Hafner (2007); Elmoznino et al. (2026) on surprisal being farmable; Finzi et al. (2026), whose epiplexity estimator subtracts the final loss first (the same order) but does not discuss rectification or jitter. |
| **Trajectory LP pays for the dark room** (`trajectory_fun_splits`, `dark_room_pays`) | An exact split: learning progress measured along one running surprise signal = real learning + change in noise floor. So it pays for walking to quiet places and charges for exploring. Oudeyer's per-region LP avoids this in practice, but I found no exact decomposition that says why. | Oudeyer et al. (2007), regions in IAC; Friston, Thornton and Clark (2012), the dark-room problem. |
| **Categories invisible to any one task** (`category_invisible_in_any_one_task`, `shared_rule_nucleates_iff`) | A concrete, machine-checked case where a rule pays across a task stream and in no single task. The idea is in Baxter, but this minimal witness, tied to "don't hand the agent its categories", is a clean statement. | Baxter (2000); Grünwald (2007) on MDL; Lake et al. (2017) on learning to learn. |

These are small. Each is a few lines once you see it. Their value is that they are design rules with a test attached.

## Group B: known results, restated and machine-checked

The first-in-Lean column means I found no earlier Lean version in a quick search. It is not a literature review.

| Theorem(s) | Known as | First in Lean? |
| --- | --- | --- |
| `fun_bounded_by_resolvable_surprise`, `noisy_tv_pays_no_fun`, `info_gain_bounded_by_prior_uncertainty` | Total learning progress is bounded by initial reducible error; total information gain is at most prior entropy | Probably, for curiosity rewards |
| `gibbs_inequality`, `keeping_a_memory_never_hurts_on_average` | Gibbs' inequality; mutual information ≥ 0 | No: Mathlib has KL nonnegativity |
| `free_energy_bounds_surprise`, `free_energy_is_surprise_plus_error` | The ELBO bound and decomposition; Friston's free energy | No: `fep_lean` (Active Inference Institute) |
| `uncertainty_ledger`, `learning_is_fed_by_the_world` | Entropy balance; information storage and transfer | The identity is trivial. The content is the naming, which is close to Lizier et al. (2008) and Still et al. (2012) |
| `price_picks_pareto_point`, `some_pareto_points_have_no_price` | Weighted-sum scalarization gives Pareto points and misses non-convex ones | Textbook (Das and Dennis, 1997; Miettinen, 1999) |
| `rule_beats_context_iff` | The rent-or-buy break-even (ski rental), and caching | Textbook; the framing as context vs memory is the new part |
| `pattern_nucleates_iff`, `noise_never_nucleates` | The MDL two-part code trade-off | Textbook MDL (Rissanen; Grünwald) |
| `keep_or_drop_minimizes_code_length`, `hutter_score_splits`, `no_compressor_beats_the_floor` | Two-part MDL; prequential code = summed log loss; the Hutter Prize's score | Textbook (Rissanen, 1978; Dawid, 1984; Grünwald, 2007; Hutter, 2005). New only as a bridge: the passive compressor vs an agent that picks its data |
| Landau theorems | Landau theory, pitchfork bifurcation | Textbook |
| HKB theorems | Haken, Kelso and Bunz (1985) | Probably first in Lean; known math |
| Fog theorems | Differential privacy (Dwork et al., 2006) | Mathlib-adjacent work exists on DP |
| Nowak theorems | Eigen's error threshold, replicator dynamics, Moran fixation, direct reciprocity (Nowak, 2006) | Probably first in Lean for some; known math |
| Booking theorems | Fixed-budget allocation; a linear program | Textbook |
| `library_never_slower`, `library_lowers_total_surprise` | Comparison principle for monotone maps | Textbook |
| `equilibrium_learning_runs_out` | Learning stops at a stationary point | Folklore |

## Group C: framings and combinations that are new

| Framing | What it adds | Closest prior work |
| --- | --- | --- |
| **One keep-or-drop rule for memory, skills, categories, symbols and context** | Nucleation covers keeping a memory, forming a category across tasks, grounding a symbol (fishing: bites in place of frequency), and replacing context with a rule (rent vs buy). It is one inequality read five ways, and it yields one measurable Pareto front. | MDL (Grünwald); Steels' naming games for grounding; Schmidhuber's compression progress. |
| **Grounding is fishing** | Grounding as a bite rate clearing an MDL threshold, and zero for outsiders. | Steels (2003, 2015), language games, where success rate drives convergence. Very close in spirit; the MDL threshold is the addition. |
| **Context is a crutch** | Long context as memory that hasn't nucleated; break-even reuse count. | Arora et al. (2024), recall-throughput frontier; memory-augmented LLM work (MemGPT, EM-LLM). |
| **The party reward** (in-jokes capped by insiders, sharing the key never hurts, no gain from sabotage, shelter vs exclusion) | Social reward design as information theory over a set of minds. | Flamson and Barrett (2008), the encryption theory of humour; Lewis signaling games. |
| **Laws of learning as a ledger** | First-law/second-law/free-energy reading for one learner and for a game. | Still et al. (2012), thermodynamics of prediction (closest, and more general physically); Lizier et al. (2008). |
| **The flip** (`stale_basin_triggers_flip`, `learning_holds_off_flip`) | A boredom integral with anti-windup reset that provably leaves any stale basin and never fires during real learning. The parts are known; the guarantee pair, stated for a curiosity reward, I didn't find. | Schmidhuber's boredom; restart heuristics in optimisation; hybrid systems with resets; PID anti-windup. |
| **The infinite game** (`passing_teaches_the_judge_nothing`, `learner_keeps_pace_with_teacher`, `stuck_equilibrium_costs_words_forever`, `grounded_equilibrium_needs_no_words`) | The Turing test read through Carse: passing ends the judge's learning; a learner is capped by its teacher; stuck vs grounded equilibria, with the flip keeping play going. The math is trivial; the framing is the contribution. | Carse (1986); Goodfellow et al. (2014), GAN equilibrium; self-play and POET; Clark and Wilkes-Gibbs (1986). |
| **Asimov next to the laws of learning** (`weighted_laws_can_stall`, `to_teach_forever_learn_forever`) | Runaround as a stuck equilibrium (the intermediate value theorem) and the partner law as a consequence of the ledger. Known math; a teaching framing. | Asimov (1942, 1985); the large literature on Asimov's laws as an AI-safety case study. |
| **A shared global workspace** (`broadcasting_never_hurts`, `taking_the_blocks`) | A workspace shared by two partners, with the ledger saying when taking its contents helps the pair. Trivial math. | Baars (1988); Dehaene and Changeux (2011); Goyal et al. (2022), shared global workspace between neural modules (closest); Pezzulo et al. (2013), sensorimotor communication. |
| **Equilibria are boring / zero-sum opponents are noisy TVs** | Curiosity's view of game theory. | Multi-agent intrinsic motivation work (for example social influence rewards, Jaques et al., 2019). |

## The strongest one or two for a paper

1. **"Two ways learning-progress rewards fail, and the order that fixes them"**, framed as turning epiplexity into an agent's reward. This combines the floor-before-rectification finding and the trajectory/dark-room split. It is a short, crisp, checkable result for any curiosity-driven RL agent, with an obvious experiment: show both failure modes in a small gridworld, then on Pokémon Red, with and without the fixes. A workshop paper on intrinsic motivation, or a short paper with the Lean as an appendix.
2. **"Remember or reread: one threshold for memory, context and categories in long-context agents."** This combines nucleation across tasks, rule vs context, and the measured Pareto front. The math is easy; the contribution is the unifying rule plus the experiment (the hand-picked vs discovered and kept vs reset comparisons in GENERALISED.md). It is stronger as an empirical paper than a theory paper, and it carries the author's "don't hand the agent its categories" point.

The Lean bundle as a whole is best pitched as a formal appendix that makes the reward's safety properties checkable, not as the result.

## References

- Finzi, Qiu, Jiang, Izmailov, Kolter and Wilson (2026), "From Entropy to Epiplexity", arXiv:2601.03220.
- Active Inference Institute, `fep_lean` (GitHub); Friedman (2026), "Towards Lean 4 Formalization of the Free Energy Principle" (Zenodo).
- Still, Sivak, Bell and Crooks (2012), "Thermodynamics of prediction", Physical Review Letters.
- Steels (2003), "Evolving grounded communication for robots", Trends in Cognitive Sciences.
- Das and Dennis (1997), "A closer look at drawbacks of minimizing weighted sums of objectives for Pareto set generation".
- Others as in README.md and GENERALISED.md.
