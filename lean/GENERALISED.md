# AUTOMAT, generalised: any MDP or POMDP, the Pareto front, and meta-learning

This answers three questions about the theorems in `AutomatTheorems.lean`:

1. Do they hold for an arbitrary Markov decision process, observable or not?
2. Is the work tracing a Pareto front for long-context online learning, and how would we measure it?
3. Can we prove something about meta-learning?

The new theorems are in `AutomatGeneral.lean` (sections 11 to 24 and 31 to 35: 74 theorems in sections 11 to 32 and 13 more in sections 33 to 35; sections 25 to 30 are in `AutomatCompanion.lean`). The file stands alone and repeats the one definition it shares with the main file, so each file can be pasted into the online editor separately. See "How these were checked" at the end.

## Short answers

1. **Most of the theorems already hold in any POMDP, because none of them mention states.** They are about sequences of surprise, probability distributions and costs, and those exist in any environment. Three things change. Surprise has to be the surprise of the robot's *belief*, not of a true state it can't see. Fun has to be measured *region by region* (or as information gain), not as the drop in one running signal, or the robot gets paid for walking into quiet places (proved below). And the noise floor stops being a constant: it depends on where the robot is and on how much it remembers.
2. **Yes, and the theory already picks points on the front.** Nucleation's rule (keep a pattern if `n × saved > upkeep + floor`) and free energy's split (complexity minus accuracy) both minimize "surprise + price × cost" for one price. Every such choice is on the Pareto front (proved), so sweeping the upkeep price traces it. The catch: one price only finds the convex part of the front (also proved, with a three-point example), so we should measure the front directly too.
3. **Yes. The cleanest meta-learning theorem is nucleation counted across tasks.** A rule's upkeep is paid once and its savings add up over every task where it recurs, so there are categories that no single task can justify and the task stream can. Learning once beats learning per task exactly when `K > 1 + upkeep / shared`, the nucleation threshold counted in tasks. And a library learned this way is never slower on a new task, under a mild monotonicity assumption. All of this is in Lean.

## The laws of learning (information dynamics), in one page

These laws are about any learner, not only AUTOMAT, so they are named for what they describe. "Information dynamics" is already a term in complex-systems research (Lizier, Prokopenko and Zomaya's framework of information storage, transfer and modification), and these laws sit close to it: the ledger's "learned", "created" and "forgotten" are storage and transfer seen from one learner. Calling them "the laws of learning", with information dynamics as the field, avoids claiming the term while placing the work next to it.

The theorems from both files fit into a few laws that work like thermodynamics. Information is not conserved the way energy is: the world keeps creating new uncertainty, and forgetting destroys some. So the first law is a ledger for an open system, not a conservation law.

| Law | In plain words | Proved by |
| --- | --- | --- |
| **First law: the ledger** | Uncertainty next = uncertainty now − what was learned + what the world created + what was forgotten. Summed over a run, everything learned is accounted for. | `uncertainty_ledger` |
| **Learning is fed by the world** | Total learning is at most the starting uncertainty + what the world created + what was forgotten. In a closed world with perfect memory this is the fun bound. | `learning_is_fed_by_the_world`, `fun_bounded_by_resolvable_surprise` |
| **Second law: knowing more never hurts, on average** | A calibrated memory never raises surprise on average, and learning never raises uncertainty about the fixed rules of the world. | `keeping_a_memory_never_hurts_on_average`, `info_gain_bounded_by_prior_uncertainty` |
| **Free energy** | Free energy = surprise + how wrong the belief is. Lowering it either makes the world less surprising or the belief more right. | `free_energy_is_surprise_plus_error`, `free_energy_bounds_surprise` |
| **The keep-or-drop rule is a free-energy rule** | Keep whatever minimizes surprise + price × upkeep. The upkeep price plays the part of temperature, and lowering it makes patterns freeze into rules: a phase transition. | `pattern_nucleates_iff`, `pattern_crystallizes`, `price_picks_pareto_point` |
| **A floor you can't beat** | Real randomness sets a minimum surprise, and pure noise pays no fun. | `noisy_tv_pays_no_fun`, `dark_room_pays` (the floor must be held fixed) |

**Not yet a law.** Forgetting has a cost in the ledger, but its price (upkeep) is assumed, not derived; physics derives it (Landauer's principle). And there is no law for how surprise flows over time (from where it is high to where it is low), which needs a model of the dynamics first.

## 1. Arbitrary MDPs and POMDPs

### What carries over unchanged

| Section | Holds in any POMDP? | What has to be true |
| --- | --- | --- |
| 1. Noise has a floor | Yes, per region | Surprise is the belief's surprise; the floor is per region (see below). |
| 2. Memory never hurts on average | Yes | Condition on the current context too: the value of a memory is `I(memory; next ∣ context) ≥ 0`. The calibration assumption is the weak point (see stationarity). |
| 3. Four squares | Yes | Not about the environment at all. |
| 4. Party, 7. Booking, 8. Fog | Yes | Static models of one moment; the environment doesn't enter. |
| 5. Free energy ≥ surprise | Yes | True for any generative model with hidden causes, which is exactly a POMDP. It covers perception only; *expected* free energy for planning is not proved. |
| 6. HKB rhythm | Yes | A separate dynamical model. |
| 9. Nowak | Yes, as models | Their assumptions (fixed fitness, Moran process) are about the memory population, not the world. |
| 10. Nucleation | Yes, with one change | `n` becomes the expected number of future uses under the robot's own policy, discounted if the future matters less. The robot controls `n`, so it could farm it by revisiting a pattern on purpose. Count uses on held-out probes, or charge for the visits. |

### The three assumptions that change

**Belief states, not states.** In a POMDP the robot never sees the state, so "surprise about a slot" must mean `−log p(observation ∣ belief, action)`. A belief is a sufficient statistic for the history, so a POMDP is an MDP over beliefs, and every theorem stated over "the robot's prediction" carries over. A "region" in section 11 is a context the robot can tell apart, not a true location.

**The floor moves, and part of it is memory's job.** In a POMDP the irreducible surprise has two parts. One is real randomness (the noisy TV, a random encounter). The other is *aliasing*: two situations that look the same now but differ in their history (two identical corridors in Rock Tunnel, a guest's mood you can't see). Aliasing is reducible with memory. So the floor is a function of memory: `floor(m) = H(next ∣ what memory m keeps, action)`, which falls as memory grows. This is where question 2 comes from: the floor as a function of memory budget *is* a Pareto curve.

**Stationarity.** The robot's policy changes the data it sees, so its predictor can be calibrated for last week's behaviour and miscalibrated for this week's. Section 2's guarantee needs calibration under the *current* visiting distribution. Memories recorded under an old policy can score negative on average for this reason alone, which is a useful diagnostic rather than a failure of the theorem.

### What is new in section 11

| Theorem | In plain words |
| --- | --- |
| `fun_bounded_by_regions` | For any policy and any order of visits, fun measured region by region is at most the summed resolvable surprise of the regions visited. More fun therefore requires finding new learnable regions: curiosity falls out of the bound. |
| `trajectory_fun_splits` | Measured as the drop in one running surprise signal, fun = real resolution + (starting floor − current floor). |
| `dark_room_pays` | So a robot that learns nothing but walks from a noisy place to a quiet one is paid, and walking into the unknown is charged. This is Friston's dark-room problem appearing inside a learning-progress reward. |
| `info_gain_bounded_by_prior_uncertainty` | The Bayesian version: if fun is information gain about the fixed unknowns of the world (map, rules, a person's habits), the total is at most the starting uncertainty, for any POMDP and any policy. Noise is independent of those unknowns, so it pays nothing by construction, and there's no floor to estimate. |

**What this means for the Pokémon run.** If the reward is computed as the step-to-step drop of one surprise number, entering a new route (surprise rises) costs fun and the robot is pushed to stay where things are already known. Compute learning progress per region (Oudeyer, Kaplan and Hafner's IAC did exactly this), or as the drop in prediction error on a fixed probe set before and after each update, or as information gain over model parameters. That is worth a unit test alongside the jitter test.

## 2. The Pareto front

### What the theory already does

There are three axes in long-context online learning:

- **Cost**: bits or tokens held in memory, rules kept, compute per step.
- **Surprise**: cumulative log loss over the stream, the online-learning regret.
- **Progress**: task milestones (badges, map coverage, steps to a goal).

Nucleation keeps a pattern when `n × saved − upkeep > floor`. Summed over patterns, that is minimizing `surprise + upkeep × rules kept`. Free energy is `complexity − accuracy`, the same form with a price of 1. In each, the price is a slope on the cost/surprise plane.

| Theorem | In plain words |
| --- | --- |
| `price_picks_pareto_point` | For any positive price, the design that minimizes `surprise + price × cost` is not dominated: nothing is cheaper and no more surprised, or less surprised and no more costly. Sweeping the upkeep price traces the front. |
| `some_pareto_points_have_no_price` | Not every front point has a price. Designs (0, 2), (1, 1.5) and (2, 0): the middle one is on the front, but no price selects it, because it sits above the line between the other two. One-price rules only find the convex hull of the front. |

So, yes: the work is implicitly probing a Pareto front, one point per upkeep price. The second theorem says the probing has blind spots, and those are likely where memory has threshold effects (a memory that is useless until it holds a whole episode, then very useful). Episodic memory is full of those.

### How to measure it

1. **Pick the knobs.** Upkeep price (the nucleation threshold), episodic memory size, context length, retrieval top-k. Sweep each over a log grid.
2. **Fix the stream.** The same Pokémon save states and seeds (and the same story corpora for the recall bench), so runs are comparable.
3. **Log three numbers per run.** Cost: average and peak bits held, plus compute per step. Surprise: cumulative log loss, and the area under the surprise curve on a held-out probe set (the same probe for every run, which also avoids the dark-room bias above). Progress: steps to each milestone.
4. **Plot and take the hull.** Plot surprise against cost, and progress against cost. The non-dominated points are the empirical front. Report the **hypervolume** (the area the front dominates, relative to a fixed worst point) as one number for comparing versions of the agent. A change that grows the hypervolume is an improvement at some budget, even if it loses at another.
5. **Look for gaps between the price sweep and the direct sweep.** Points the direct sweep finds that the price sweep never reaches are the non-convex part of the front, and a sign that a single upkeep price is the wrong rule there.

The closest published analogue is the recall-versus-memory frontier for efficient language models (Arora et al., 2024, "Simple linear attention language models balance the recall-throughput tradeoff"). The theoretical floor of the surprise-versus-memory curve is Bialek, Nemenman and Tishby's predictive information (2001): how many bits of the past are worth keeping to predict the future.

## 3. Meta-learning

### The framing

The author's point: hand-picked categories rob the agent of meta-learning. The theorems make that precise. A category is a nucleated rule. Whether a rule pays depends on how often it is used, and a category's uses are spread across tasks. A learner that resets between tasks, or is handed its categories, never gets to count those uses.

| Theorem | In plain words |
| --- | --- |
| `shared_rule_nucleates_iff` | Across tasks the uses add up and the upkeep is paid once. A shared rule nucleates exactly when its uses summed over all tasks pass the critical frequency. |
| `category_invisible_in_any_one_task` | Three tasks each use a pattern once; it saves 1 bit per use and costs 2 to keep. It never pays inside any one task, and pays across the three. Some categories exist only at the level of the task stream. |
| `meta_learning_pays_iff` | `K` tasks share `shared` bits and each has `own` bits of its own. Learning once (paying the shared part once, plus upkeep) beats learning per task exactly when `K > 1 + upkeep / shared`. This is the nucleation threshold counted in tasks. |
| `meta_learning_gain` | The information version. If tasks share hidden structure with `Hphi` bits of uncertainty, and the total surprise over `K` tasks is at most `Hphi + K × Hcond` (the chain rule, assumed here), then meta-learning saves at least `K × info − Hphi`, where `info` is what one task reveals about the shared structure. It pays once the tasks together have revealed more than the structure held. This is Baxter's (2000) bound in AUTOMAT's terms. |
| `library_never_slower` | On a new task: if learning is monotone (less surprised now means no more surprised next), the library learns at least as fast and starts no more surprised, then the robot with the library is no more surprised at every step. |
| `library_lowers_total_surprise` | So its total surprise over the new task, the online-learning cost, is no larger, and it reaches any surprise level no later. |
| `discovered_beats_handpicked` | From the same candidate categories, the nucleated library (keep exactly those that pay over the task stream) is worth at least as much as any hand-picked subset. A hand-picked category pays its upkeep whether or not the stream supports it. |

### What these don't say

- **`library_never_slower` assumes the library helps.** It takes `stepLib ≤ step` as a hypothesis. A library learned on unrelated tasks can hurt (negative transfer). The theorem says *if* the rules transfer, the gain compounds; whether they transfer is the experiment. The direct test: score each kept rule on the new task with section 2's with-versus-without value, and drop rules that score negative.
- **"Strictly faster" needs a learning model.** With geometric learning (surprise above the floor shrinks by a fixed fraction each step), a head start of `h` bits saves about `log(1 + h / gap) / rate` steps. That is easy to add, but it is a modeling choice.
- **`discovered_beats_handpicked` is about value, not search.** It compares against the best possible discovered library. Finding it online, from a stream, is the hard part, and is what AUTOMAT's memory consolidation is trying to do.
- **The chain rule is assumed, not derived.** Deriving it needs Mathlib's measure-theoretic entropy, which is a bigger project.

### An experiment that tests it

Run AUTOMAT through a sequence of related tasks (Pokémon Red's gyms, or different routes) in two conditions: memory kept across tasks, and memory reset at each task. Plot surprise against steps on each new task. The theorems predict: (a) the curve with kept memory starts lower and stays at or below the reset curve; (b) the gap grows with the number of earlier tasks, roughly like `K × info − Hphi`; (c) rules that nucleate only in the kept condition are the cross-task categories, and you can list them and see what the agent discovered without being told.

## 4. Grounding is a fishing game, context is a crutch, and games

| Theorem | In plain words |
| --- | --- |
| `symbol_grounds_iff` | **Grounding is fishing.** The robot casts a symbol (a word, a gesture, a callback) and checks what bites (a laugh, the right reply, the right move). A symbol is grounded, kept as a rule, exactly when its bite rate clears `(upkeep + floor) / (casts × saved)`. This is the keep-or-drop rule with bites in place of frequency. |
| `unbitten_symbol_never_grounds` | A symbol nobody bites on never grounds, however often it is cast. With a partner who wasn't there for the shared episode, the bite rate is zero (`outsider_gains_nothing`), so grounding is always grounding *with someone*. |
| `rule_beats_context_iff` | **Context is a crutch.** Holding an episode in the context window costs something every time it is read. A rule costs upkeep once and a little per use. The rule is cheaper exactly when the episode is reused more than `upkeep / (context cost per use − rule cost per use)` times. A long context window stands in for memory that hasn't nucleated yet: fine for one-off details, wasteful for anything used often. |
| `party_ledger` | **Games.** Every player keeps its own ledger, and the party's total learning is their sum. The other players' changing strategies are part of what "the world creates" in each ledger. |
| `equilibrium_learning_runs_out` | **Equilibria are boring.** Once everyone's strategy has settled and nothing is forgotten, the learning left is at most the uncertainty that remained. A curious robot finds a settled game boring, so fun has to come from new players, new games or someone changing strategy. |

**How the laws read in game theory.** The ledger's "created" term is where game types differ. In a **common-interest** game (the party, where everyone is paid the whole room's resolution), players lower the uncertainty they create for each other: conventions, predictable timing, the "tell" square. `no_gain_from_sabotage` in the main file proves a host on the party reward never gains by making someone else land less. In a **zero-sum** game, players raise it: bluffing and mixed strategies exist to keep the other side's learning fed with noise. A robot rewarded on resolution will find an opponent who randomizes well to be a noisy TV, which section 1 says pays nothing. **Repeated games** connect to Nowak: `reciprocity_holds_iff` needs the chance of meeting again, and meeting again only matters if the robot remembers who it met, so forgetting in the ledger is also forgetting who cooperated.

**Not proved here.** That learners following these rules converge to an equilibrium at all, and to which one. That needs a dynamics model of the game (replicator dynamics from the Nowak section is the natural start).

## 5. The flip, Lyapunov stability, PID control and message passing

**Lyapunov.** A Lyapunov function is a quantity that never goes up along a system's path, which proves the system settles. Remaining uncertainty, or free energy, is one for learning: the second law says it never goes up on average. That guarantees settling, not settling somewhere good. The dark room is a stable fixed point with nothing left to learn nearby.

**The flip** is the way out. Pressure counts consecutive moments of near-zero fun and resets at any moment of real learning. When it reaches a threshold, the robot flips: it moves on, resets, or drops part of its structure. In ledger terms, a flip deliberately injects uncertainty (the "created" term), so the Lyapunov function jumps up once and learning can start again. Control theory calls this a hybrid system with resets. In optimisation it is a restart.

| Theorem | In plain words |
| --- | --- |
| `stale_basin_triggers_flip` | Guaranteed exit: if fun stays at most `ε` for `K ≥ θ` moments in a row, the flip fires, whatever the basin is. |
| `learning_holds_off_flip` | No false alarms: if real learning happens at least once in every window of `θ` moments, the flip never fires. |
| `pressure_after_learning`, `pressure_step_le`, `pressure_le_self` | The bookkeeping: learning resets pressure, and pressure rises by at most one per moment. |

**PID.** The three terms of a PID controller map onto three signals the robot already has:

- **P (proportional) is surprise now.** Rewarding it alone pays the noisy TV (`raw_surprise_pays_the_noisy_tv`).
- **D (derivative) is fun, the drop in surprise.** That is learning progress, and the rest of the theory is built on it.
- **I (integral) is pressure, accumulated boredom.** It drives the flip.

Resetting pressure on real learning is exactly a PID controller's *anti-windup*. Without it, an integral term keeps building through periods when the error is being handled and then overshoots.

**Message passing.** Predictive coding is message passing on a graph: predictions flow down, prediction errors (surprise) flow up, and each node lowers its own share of free energy. Free energy is a sum of those local shares, so local updates lower the global Lyapunov function. That is why the second law holds without a central controller. Two more links:

- **The party is message passing between minds.** A callback is a message that decodes only for those holding the key (section 4 of the main file).
- **Dropping structure has a message-passing name.** Friston's *Bayesian model reduction* prunes connections when pruning lowers free energy. That is nucleation in reverse, and it is the natural mechanism for the flip's "drop part of the structure".

**Not proved here.** That flipping leads somewhere better. The theorems guarantee leaving and no false alarms. Where the robot lands is the experiment the Pokémon thread is running. Also not proved: a choice of `θ` and `ε`. Too small and noise trips the flip; too large and the robot sits in the dark room too long. That trade-off is another point on a Pareto front.

### What the flip should be (section 21)

The Pokémon runs found that a flip that pruned 30% of the map's walls hurt badly, and that boredom-driven retargeting did better. The theorems say why, and what the flip should be instead.

| Theorem | What it says about the flip |
| --- | --- |
| `forgetting_is_fake_fun` | Real new structure = drop in uncertainty + what the world created. Forgetting doesn't appear. Deleting structure on a flip only pays the robot again for relearning what it knew: a farm, like jitter. |
| `keeping_a_memory_never_hurts_on_average` | A calibrated memory never raises surprise on average, so dropping it can only raise it. |
| `fun_bounded_by_regions` | More fun needs new regions with resolvable surprise left. So the flip's job is to change where data comes from, not what is known. |
| `flip_to_a_gap_pays` | Moving to a region whose surprise sits `gap > 0` above its floor earns `gap × (1 − c^K)` over the next `K` steps (with learning that shrinks the gap by a fixed fraction). The flip beats staying exactly when that is more than `K × ε`. A region with no gap pays nothing. |
| `stale_basin_triggers_flip`, `learning_holds_off_flip` | When it fires, and that it never fires while real learning is happening, given a clean fun signal. |

**The spec:**

1. **Never delete structure on a flip.** Map, walls and learned rules stay. Pruning is the keep-or-drop rule's job, run on its own schedule by each item's with-versus-without value against its upkeep, never triggered by boredom and never by a fixed percentage.
2. **A flip changes where data comes from:** the goal region, attention, or exploration temperature. Pick the target with the largest estimated gap (current surprise minus that region's floor). Unvisited regions count as having their prior uncertainty as their gap. Skip regions with no gap.
3. **Feed pressure a clean signal:** per-region fun, floor subtracted, smoothed over a window, *before* comparing with `ε`. Raw step-to-step drops let noise both build pressure and reset it.
4. **Set `ε` and `θ` from data.** `ε` is above the noise of smoothed fun in a region known to have nothing left to learn. `θ` is longer than the usual gap between learning events in a productive region, so `learning_holds_off_flip`'s condition holds there.
5. **Only flip if it pays:** fire only when some target's gap satisfies `gap × (1 − c^K) > K × ε` for the planning horizon `K`.

**Not proved:** the geometric learning model in `flip_to_a_gap_pays` is an assumption, and gap estimates can be wrong. The guarantee is about the target's gap, not about the robot reaching it.

## 6. Epiplexity: the same split, from the other side

Finzi, Qiu, Jiang, Izmailov, Kolter and Wilson (2026), "From Entropy to Epiplexity", split what a compute-bounded learner sees into **epiplexity**, the structure it can learn, and **time-bounded entropy**, what stays random to it however long it looks. They define both from the program that minimizes description length plus code length within a time budget (two-part MDL), and estimate epiplexity as the area under the loss curve above its final level.

| Their term | Ours | Link |
| --- | --- | --- |
| Time-bounded entropy | The noise floor | Both are what a bounded learner cannot remove. Their key point, that pseudorandom data is random *to a bounded learner*, is the floor depending on memory and compute (section 1 of this guide). |
| Epiplexity | Real learning, the structure a kept rule captures | Their optimal program minimizes `|P| + code length`. Nucleation keeps a rule when its savings beat its upkeep: the online, one-rule-at-a-time version of the same choice. |
| Area under the loss curve above the final loss | The area above the floor | `code_length_splits`: total surprise = final level × samples + area above it. `area_above_final_is_weighted_fun`: the area is fun weighted by when it happened. A drop at step `j` counts `j + 1` times, so structure learned late costs more to carry. The first law's total fun is the *height* of the curve; epiplexity is its *area*. |
| Subtract the final loss first | Floor before rectifying | Their estimator subtracts the floor before summing. That is the same ordering our jitter theorem demands. The jitter result adds a caution: estimate the area from a smoothed or expected loss curve, not from one noisy run, or jitter above the final level is counted as structure. |
| Data order matters | Trajectory and curriculum | For a bounded learner, information depends on the order data arrives in. An agent chooses its own order, which is where the dark-room bias in trajectory learning progress comes from (section 1). Their adaptive data selection prefers data whose loss is falling fastest, which is learning-progress curiosity used as a curriculum. |
| Deterministic computation can create information | Sleep and replay | Replaying stored episodes offline adds no Shannon information, but can add epiplexity for a bounded learner. This is a principled reason consolidation is not wasted time. |

**One more thing to measure in the runs.** For each region (or task), log the surprise curve and report three numbers: the **floor** (final level), the **epiplexity estimate** (area above the floor, from a smoothed curve), and the **height** (first minus final). Epiplexity per bit of memory kept is a natural cost axis for the Pareto front in section 2, and the gap between kept-memory and reset runs on a new task is meta-learning measured in their units.

## 7. Compression is intelligence: the Hutter Prize

The Hutter Prize pays for compressing `enwik9`, 1 GB of Wikipedia. The score is the size of the decompressor plus the compressed file, under fixed limits: no GPU, at most 10 GB of RAM, and a time budget set by the test machine's speed. The idea, from Hutter's universal AI, is that predicting text well and compressing it well are the same thing, so a better compressor is evidence of more understanding.

The laws connect to it directly:

| Theorem | In plain words |
| --- | --- |
| `keep_or_drop_minimizes_code_length` | The keep-or-drop rule is the Hutter score's own trade-off. A rule costs bits in the decompressor (its upkeep) and saves bits on the data. Keeping exactly the rules that pay gives the shortest total of any choice. This assumes rules' savings don't interact, which real compressors violate; it's the one-rule-at-a-time version of two-part MDL. |
| `hutter_score_splits` | An online compressor's code length is its summed surprise. So the score = program size + noise floor × symbols + structure learned (the epiplexity estimate from section 6). Winning the prize means learning more structure per bit of program. |
| `no_compressor_beats_the_floor` | If surprise never drops below a floor, the compressed size is at least floor × symbols, whatever is learned. The prize's time and memory limits are exactly what make the learner bounded and set that floor. A bigger budget is the only way to lower it (section 6). |

**The big difference: Hutter's data is passive, AUTOMAT's is not.** The prize hands every compressor the same file in the same order. AUTOMAT chooses what to look at next. That is where the parts of this guide with no compression analogue come from:
- the dark-room bias (`trajectory_fun_splits`): a compressor can't walk to a quieter part of Wikipedia, but an agent can, and gets paid for it;
- learning progress measured per region;
- the flip, for leaving a part of the world with nothing left to compress.

So AUTOMAT is a Hutter-style compressor that also picks its own corpus. Compression measures how well it learns. Curiosity decides what it is given to learn from.

**Prior work, honestly.** None of this section's math is new. The two-part code is Rissanen's MDL (1978), set out in full by Grünwald (2007). That compression measures intelligence is Hutter's thesis (2005) and the reason for the prize (2006). Mahoney's Large Text Compression Benchmark runs the same test without the size limit. Our addition is the bridge to the agent's reward, and the list of what changes when the learner picks its own data.

## 8. The infinite game: the Turing test, teachers and silence

Carse (1986) splits games in two. A **finite game** is played to win, and winning ends it. An **infinite game** is played to keep playing. Turing's imitation game (1950) is a finite game: the machine wins by becoming indistinguishable from a person. Read through the ledger, winning it ends the play.

| Theorem | In plain words |
| --- | --- |
| `passing_teaches_the_judge_nothing` | **Passing is failing.** The evidence a judge gets per message is the gap (KL divergence) between the machine's and a person's messages. A machine that passes perfectly makes the gap zero, so the judge learns nothing and `equilibrium_learning_runs_out` takes over. Winning the finite game ends the infinite one. |
| `learner_keeps_pace_with_teacher` | **An infinite learner is an infinite teacher.** If A's new uncertainty comes only from B changing, and B changes only by learning, then A's total learning is at most A's starting uncertainty plus B's total learning. It holds both ways round, so each is the other's teacher. |
| `finite_teacher_finite_learner` | So a partner who stops learning caps you. To keep learning forever you need a partner who keeps learning too. |
| `stuck_equilibrium_costs_words_forever` | **Two equilibria.** A message costs the listener's surprise in bits. In a stuck equilibrium, surprise stays above zero and nobody learns it away, so the words needed grow without bound. |
| `grounded_equilibrium_needs_no_words` | In a grounded equilibrium every message is already predicted, so no words are needed at all. |

**The flip makes the game infinite.** Both equilibria have zero fun, so the flip fires in both (`stale_basin_triggers_flip`). From the stuck one it is an escape. From the grounded one it is the move to a new game: once two partners understand each other completely, the only way to keep playing is to play something new. "Ends at equilibrium until no words are necessary" is the grounded equilibrium. The flip is what stops it being the end.

**What is assumed.** That the judge's only evidence is message statistics. That B surprises A only by learning (the `taught` hypothesis; real partners also add noise, which would be a separate "world" term). That a message costs exactly the listener's surprise, which is the ideal code length.

**Prior work.** That a perfect imitator gives the judge no signal is the same fact as a GAN's discriminator getting no gradient at equilibrium (Goodfellow et al., 2014). Learners driving each other's learning is self-play and open-endedness (Wang et al., 2019, POET; the Red Queen effect). That partners need fewer and fewer words as they ground a reference is an old experimental finding (Clark and Wilkes-Gibbs, 1986: descriptions of the same tangram figure shrink with each round). What is ours is the framing through the ledger and the flip.

## 9. Asimov's laws next to the laws of learning

Asimov's Three Laws of Robotics (first stated in "Runaround", 1942) **prescribe**: they tell a robot what it must do. The laws of learning **describe**: they say what happens to any learner, robot or not. The two sets meet in three places.

- **"Runaround" is a stuck equilibrium.** Speedy is ordered to fetch selenium (Second Law, given casually) from a spot that endangers him (Third Law, strengthened because he is expensive). The pulls balance and he circles the pool. `weighted_laws_can_stall` proves this is unavoidable: if laws are traded off by weights, and the net pull points toward the goal far away and away from it up close, there is a radius where the pulls cancel. Powell breaks it by putting himself in danger, invoking the First Law. That is a flip from outside. Our flip does the same from inside: no fun at the circle, so pressure builds until the robot does something else.
- **The Zeroth Law is a nucleated rule.** Asimov's later robots derive a Zeroth Law ("protect humanity") from many cases of the First. That is a slow rule that nucleates across many episodes (`shared_rule_nucleates_iff`), not one written in.
- **A partner law, as a consequence rather than a command.** `to_teach_forever_learn_forever`: if your partner learns only from you changing, and they keep learning without bound, you must too. A robot that stops learning becomes a dark room for its partner, and a robot that only randomizes is a noisy TV (section 1). So "keep your partner's game infinite" doesn't need to be a rule. It follows from a reward paid in the partner's learning (the party reward), plus the robot's own curiosity.

**The design difference.** Asimov's laws fail in his stories because they are fixed rules, weighted against each other, applied to situations their authors didn't foresee. The laws of learning don't stop a robot doing harm; nothing here proves good behaviour. What they do is make harm a cost in the reward (`no_gain_from_sabotage`, `in_joke_capped_by_insiders`) instead of a rule to obey, and give the robot a way out of a stuck balance (the flip) that doesn't depend on a human stepping into danger.

## 10. A shared global workspace: context as blocks, not a crutch

**Context as a crutch, revisited.** `rule_beats_context_iff` says rereading raw context costs more than a learned rule once something is used often. That makes context the *material* a rule is built from, not a substitute for one. "I can't learn if you take my legos": a learner needs the blocks in front of it to build rules out of.

**The global workspace.** Baars's global workspace theory: many specialists compete for a small workspace, and whatever wins is broadcast back to all of them. In AUTOMAT the specialists are the JEPA levels, the speech-and-vision model and the slow consult model. They bid with precision-weighted surprise. Dehaene's *ignition* is the threshold at which one content wins and is broadcast, the same kind of threshold as nucleation and the fishing game. The author's version is a workspace that two partners **share**: the blocks on the table between them.

| Theorem | In plain words |
| --- | --- |
| `workspace_has_a_winner` | Among any set of bidders, one bids highest, so something is always in the workspace. |
| `broadcasting_never_hurts` | If no listener loses from the winning content on average, sending it to more listeners never lowers the total. This is the "tell" square and `sharing_the_key_never_hurts`, at the scale of one mind's specialists or two partners' shared table. |
| `taking_the_blocks` | The workspace has fixed size. Moving `δ` slots from a partner to me changes what the pair learns by `δ × (my rate − their rate)`. |
| `taking_from_a_faster_learner_never_pays` | So on a reward paid in the pair's learning, taking blocks pays only if I learn more from them than my partner would. "Are you taking my legos because you want to play?" has an answer: only if your play teaches more than mine. Otherwise it ends their game for nothing (`finite_teacher_finite_learner`). |

**The soul of the robotics: moving is talking.** Learning to move in the real world means predicting your own body and other bodies. Once two bodies predict each other, movement itself carries the message: a reach that slows says "take it", a lean says "your turn". This is sensorimotor communication (Pezzulo and colleagues). The laws already have the end point. In a grounded equilibrium no words are needed (`grounded_equilibrium_needs_no_words`), but the partners don't stop. They keep moving together in a stable coupled rhythm (the in-phase state of the HKB model, `in_phase_holds_iff`), and the flip moves them on to a new game whenever the current one is fully learned. Words fall away; the dance goes on.

**Prior work.** Baars (1988), the global workspace; Dehaene, Kerszberg and Changeux (1998) and Dehaene and Changeux (2011), ignition. Goyal et al. (2022) built a shared global workspace between neural modules in deep learning, with competition for a small workspace and broadcast, which is the closest engineering precedent. Pezzulo et al. (2013), sensorimotor communication; Kelso (1995), coordination dynamics. What is ours: a workspace shared between two *partners*, and the ledger's account of when taking its contents helps or hurts. The theorems are easy; the framing is the contribution.

## 11. Two partners dance: neither freezing nor drifting apart

The claim is "every robot is a thermostat whose set point is its own surprise." Section 23 of the Lean file joins two of those thermostats. The missing step was this: if each partner's learning feeds the other's surprise, does the pair keep going? Or does it freeze, or drift apart?

**Why not Poincaré–Bendixson.** In continuous time and two dimensions, Poincaré–Bendixson says a bounded orbit with no rest point in its limit set winds onto a cycle. It is fully proven mathematics (Poincaré 1880s, Bendixson 1901), and Isabelle/HOL has a formal proof (Immler and Tan, CPP 2020). It is not in Mathlib yet, because it rests on the Jordan curve theorem, which is still being formalised in Lean. So section 23 does not use it. The model is in discrete time, which is how learners update anyway, and everything is proved directly.

**The model.** Each partner has a *gap*: its surprise above its own noise floor, the part it can still learn. Each step, partner A learns a fraction `1 − c` of its gap. A fraction `k` of what B learned arrives as new surprise for A, because B has changed (and the same the other way). That is the partner law (`createdA ≤ learnedB`) made concrete. *Joint fun* is the drop in the pair's total gap, `(1 − k)(1 − c)(x + y)`.

What is proved:

| Result | In plain words | Theorem |
| --- | --- | --- |
| The step is the ledger | A's new gap = old gap − what A learned + `k` × what B learned. | `pair_step_is_the_ledger` |
| Never drifting off | Gaps that start in `[0, G]` stay there. | `pair_stays_in_box` |
| Falling into step | The difference between the partners' gaps shrinks by a factor whose size is below 1, so they come to stand at the same distance from their floors. | `partners_fall_into_step` |
| Coupling alone freezes | With `k < 1` the only rest point is both gaps at zero (the dark room for two), and the total gap shrinks by `r = c + k(1 − c) < 1` each step. Strong coupling slows the freeze but never stops it. | `only_rest_point_is_frozen`, `coupling_alone_runs_down` |
| Pure exchange has no fun | With `k = 1` the total gap is conserved: each partner keeps learning, but every bit comes straight back to the other, so joint fun is zero. | `pure_exchange_has_no_fun` |
| With the flip, never drifting off | Add section 16's pressure counter. When joint fun stays at most `ε` for `θ` steps, the pair flips into a new shared game whose gaps the world picks anywhere in `[g, G]`. The pair still stays in the box. | `dance_stays_in_box` |
| Never freezing | From any moment, the pair flips again within a fixed number of steps. | `dance_never_freezes`, `dance_flips_forever` |
| Every flip pays | If a fresh game is worth more than boredom (`(1 − k)(1 − c) · 2g > ε`), joint fun is above `ε` right after every flip. | `fresh_game_pays` |
| Never settling | Joint fun has no limit of any kind. It is at most `ε` at every flip and high just after, so the pair neither freezes nor locks into a steady rate. | `dance_never_settles` |
| The infinite game for two | Total joint fun grows past any bound. | `dance_fun_unbounded` |
| The dance is a cycle | If every flip lands in the same kind of game, the motion repeats exactly from the first flip on: a periodic orbit, the discrete version of a limit cycle. | `dance_is_a_cycle` |

**What this does and does not show.** The honest reading is that coupling alone does not make a dance. Two partners teaching each other freeze, just more slowly: `only_rest_point_is_frozen` and `coupling_alone_runs_down` are the "flip theorem" in this model. Any rest point has zero learning, and the flip is what makes it unstable. What keeps the dance going is new surprise from outside the pair: a new game, which the world must supply (the `[g, G]` assumption). That matches `learning_is_fed_by_the_world`. The model is linear between flips, both partners use the same `c` and `k`, the flip is a fixed rule (section 16's counter), and time is discrete. Not proved: a version for general nonlinear learners, continuous time, noise, or a flip that is itself learned. Also not proved: that the cycle is stable when the new games vary. With varying games the orbit is bounded and never settles, but it need not be periodic.

**Numerical check.** `partners_dance_check.py` (next to the Lean file) runs the same model. With `c = 0.9`, `k = 0.6`, `ε = 0.01`, `θ = 20` and `g = 0.5`, the pair stays in the box, flips every 54 steps exactly when every new game is the same (one period: a cycle), and flips every 55 to 71 steps when the new games vary. Without the flip the total gap falls from 1.6 to about 10⁻¹⁸ by step 1,000 at `k = 0.6`. At `k = 0.99` it falls only to 0.59 by then: slower, but still freezing. At `k = 1` the total stays at exactly 1.0 with zero joint fun. Partners that start 0.8 apart are within 10⁻⁴ of each other after 50 steps. When the fresh-game assumption fails (`k = 0.95`, where a new game is worth less than `ε`), the flip fires every `θ` steps and joint fun stays low, which is why the theorem needs that assumption.

**Prior work.** Kuramoto (1975) and Strogatz (2000), coupled oscillators falling into step; Kelso (1995), coordination dynamics; Friston and Frith (2015), "A duet for one", two active-inference agents that come to share a generative model. That duet converges to synchrony, a fixed point of shared prediction; the result here is that, without new surprise from outside, such synchrony is also a freeze. Schmidhuber's "PowerPlay" (2013) and POET (Wang et al., 2019), open-endedness through self-invented tasks. What is ours: the ledger reading, and the proof that a boredom flip turns a freezing coupled pair into a bounded, never-settling dance, a cycle when the games repeat.

## 12. Three bodies, or any number: the count does not matter, the gain does

Poincaré–Bendixson stops at two dimensions. With three or more bodies, continuous dynamics can be chaotic, which is the lesson of the three-body problem. So the conjecture was this: two partners need the flip to keep going, but three or more might keep each other surprised forever without one, as long as their coupling sits in a band. Too weak and they freeze; too strong and they become a noisy TV.

**What is proved (section 24): learning alone does not get there, whatever the number of partners.** The ledger is a Lyapunov function in every dimension, so chaos never gets started. The quantity that matters is the *gain* `k`: how much new surprise, summed over the whole group, each bit of learning creates somewhere else in it.

| Result | In plain words | Theorem |
| --- | --- | --- |
| Gain below one freezes, for any group | If, across the group, learning creates at most `k < 1` times as much surprise as it removes, then `(1 − k)` × everything the group ever learns is at most its starting total gap. Group size and the network between partners do not appear. | `group_learning_is_finite` |
| Lively moments are few | For any `ε`, the number of steps where the group learns at least `ε` is at most `gap₀ / ((1 − k) ε)`, however long it runs. | `group_lively_steps_are_few` |
| An endless game needs gain at least one | If the group's learning grows past every bound, the gain is at least one. More bodies do not help. Only gain or surprise from outside the group does. | `endless_group_needs_gain_one` |
| Bounded chaos is learning without fun | Whatever the dynamics, chaotic or not, if the group's total gap stays between `lo` and `hi`, its net fun over any stretch is between `−(hi − lo)` and `hi − lo`, so its time average goes to zero. | `bounded_group_fun_averages_out` |

**So the band is real, but it's a band in gain, not in numbers.** Below one, any group freezes. At exactly one, surprise is passed around with nothing lost, and nothing gained (`pure_exchange_has_no_fun`). Above one, the group must be capped (a noise floor at the top as well as the bottom), and then it can stay surprised forever. Even then, `bounded_group_fun_averages_out` says its net fun averages to zero. What keeps going is *learning* balanced by *creation*, which the ledger calls learning without fun. That is the noisy TV the conjecture worried about, at any gain above one, chaotic or not.

**Numerical check.** `three_bodies_check.py` runs groups of 2, 3 and 5 unequal learners on 20 random coupling networks each, with gaps capped at one and no flip. At gains 0.5 and 0.9, every group froze, at every size. At gains 1.5 to 20, none froze: each settled into a steady hum (a fixed point or a short cycle) with learning of about 0.2 to 1.4 bits a step and net fun of zero. None was chaotic. This saturating model, like the linear one in section 23, had no chaos in any run, so the model never reached the "too strong" side of the band. A model with delays, or one where partners predict each other's predictions, might.

**What is not proved.** That a group with gain above one is ever chaotic (the numerical check found none). That bounded chaos would make the group useful to an outside observer; Section 23's flip is still the only source of *new* fun here. Anything about continuous time, where the three-body problem actually lives. The connection to the three-body problem is about dimension (in 3+ dimensions, bounded need not mean periodic or settled), not gravity. Its special stable orbits (Lagrange's triangle, the figure-eight of Chenciner and Montgomery) have no counterpart proved here.

**Prior work.** Poincaré (1890) on the three-body problem and the birth of chaos; Lorenz (1963); Langton (1990) and Kauffman (1993) on the edge of chaos; Packard (1988), adaptation toward the edge of chaos; Chenciner and Montgomery (2000), the figure-eight orbit. What is ours: a gain, defined by the learning ledger, that decides freezing for any group size, and the observation that any bounded group, chaotic or not, has zero net fun on average.

## 13. A noisy channel: the trust gate

Sections 19, 23 and 24 count everything a partner's learning creates as surprise worth learning. A partner that confabulates also creates surprise, so on paper its gain looks fine while the listener is learning noise. That is what the Pokémon runs showed: MiniCPM spoke about 900 times a run, some of it hallucinated symbols, AUTOMAT grounded none of it, and its surprise dropped. Without a split between signal and noise, the ledger cannot tell that kind of drop from learning. The fix is what a grounded model does to a fuzzy one: it tells it to be quiet until it checks out.

**The model (section 31).** Each message's surprise splits into a grounded part `s` (it checks out against the world) and noise `n` (it does not). Believing a bit of noise costs `h` in grounded surprise, a wrong symbol that has to be unlearned. So the net value of believing one message is `v = s − h·n`. The *trust gate* is precision weighting earned against the ground: listen (`w = 1`) only when the estimated `v` is positive, otherwise `w = 0`.

**Shannon is not needed.** Shannon's noisy-channel theorem is not in Mathlib, and formalising it would be a project of its own. The proofs need only two of its consequences. A channel's capacity enters as a stated cap on the grounded bits per exchange. And talk that is independent of the ground carries none of it, which follows directly from the KL form already used in section 19.

| Result | In plain words | Theorem |
| --- | --- | --- |
| Believing a confabulator hurts | If noise outweighs signal, any positive trust lowers what the listener knows about the ground. | `believing_noise_hurts` |
| The gate never hurts | What gated listening adds is never negative. | `gate_never_hurts` |
| The gate is the best trust | No fixed trust between 0 and 1 earns more from a partner than the gate. | `gate_is_best_trust` |
| A gate from imperfect checks | If the listener's estimate of a partner's value is off by at most `δ`, the gate loses at most `δ` against perfect trust. | `gate_with_error` |
| The gated judge keeps its gain | If the ground alone (the world, the flip's new games) gives gain at least one, no partner, however unreliable, pulls a gated listener below one. | `gated_judge_keeps_gain` |
| Without the gate it fails | A listener that believes everything has gain below one with a partner whose net value is low enough: the freezing side of section 24. | `ungated_listener_can_freeze` |
| The cap on bits per exchange | Over `T` exchanges a partner can teach at most `T × cap` grounded bits, however much it says. | `channel_caps_teaching` |
| Independent talk carries no ground | If messages don't depend on the world, their mutual information with it (a KL divergence) is zero. | `independent_talk_carries_no_ground` |
| Gated broadcast never hurts | Section 22's broadcast theorem assumed every listener gains. With a confabulator that fails; with gated listeners it holds again. The agent holding the ground (the world-map agent) holds the gate. | `gated_broadcast_never_hurts` |

**For the infinite Turing test.** Section 19 showed that winning the finite game, passing as a person, ends the infinite one, because a perfect imitation teaches the judge nothing. The gate is the judge's side of the infinite game. A judge that believes everything can be pulled to the freezing side by a fluent confabulator. A gated judge keeps whatever gain the ground gives it and takes from a partner only what checks out. The same applies to two partners: each must gate the other for the dance of section 23 to stay grounded.

**Numerical check.** `trust_gate_check.py` gives a learner 200 binary facts. It sees a slow, slightly noisy ground stream and a fast partner stream that is right with probability ρ and otherwise confabulates. Over 5 seeds, its grounded surprise (bits per fact) at 1,000 and 20,000 steps:

| Partner right | Ignore partner | Believe everything | Gate |
| --- | --- | --- | --- |
| 95% | 0.578 → 0.000 | 0.026 → 0.000 | 0.142 → 0.000 |
| 70% | 0.578 → 0.000 | 0.598 → 0.000 | 0.482 → 0.000 |
| 50% | 0.578 → 0.000 | 2.203 → 1.214 | 0.677 → 0.000 |
| 30% | 0.578 → 0.000 | 5.626 → 37.6 | 0.608 → 0.000 |
| 5% | 0.578 → 0.000 | 11.81 → 39.9 | 0.578 → 0.000 |

The gate keeps most of a reliable partner's speed-up. Against a confabulator it never does worse than ignoring the partner, apart from a small early cost while its estimate of the partner settles, which is `gate_with_error`'s `δ`. Believing everything is catastrophic against a confabulator. A first version of this check weighted every believed claim like a look at the ground. In it, even a 70%-right partner hurt in the long run. The gate's weights have to follow the evidence a claim is worth, `log(a / (1 − a))` for accuracy `a`, not just "listen or not".

**What is not proved.** That the gate's estimate converges: a concentration bound such as Hoeffding's would give `δ` from the number of checks, but here `δ` is assumed. Shannon's theorem itself. The model of harm is linear (`h` per bit of noise believed). A partner that is right only where it cannot be checked defeats any gate built from checks, and nothing here prevents that.

**Prior work.** Shannon (1948), the noisy-channel coding theorem; Cover and Thomas (2006), data processing; Feldman and Friston (2010), attention as precision weighting; Sperber et al. (2010), "Epistemic vigilance"; Ji et al. (2023), a survey of hallucination in language models. What is ours: the gate stated on the learning ledger, and the proof that it keeps a judge (or a partner in the dance) at the gain the ground gives it, while a listener without the gate can be driven to freeze.

## 14. Cheap talk: a partner that chooses what to say

Section 31's partner is *noisy*: its reliability is fixed. In game theory's cheap talk (Crawford and Sobel, 1982), the sender is *strategic*. Messages cost nothing, can't be checked directly, and say whatever serves the sender. Section 32 connects the gate to that setting.

| Result | In plain words | Theorem |
| --- | --- | --- |
| Babbling is always an equilibrium | If the listener ignores the partner, nothing the partner says matters to it. If the talk carries no grounded value, ignoring is a best reply. A confabulating language model and a gated robot that ignores it sit here. | `babbling_is_an_equilibrium` |
| No check-based gate catches a selective liar | If trust depends only on what can be checked, a partner that is truthful there and lies everywhere else gets the same trust as an honest one. | `selective_liar_gets_same_trust` |
| An aligned partner tells the truth | If the partner is paid in the listener's grounded learning (the partner law), sending noise never pays better than sending none. Where interests line up, talk stops being cheap. | `aligned_partner_tells_the_truth` |
| Random spot checks deter a misaligned liar | If a lie gains the partner `b`, each message is checked with a probability `q` it can't predict, and a caught lie closes the gate (costing the partner `F`, the value of being listened to), then lying doesn't pay exactly when `q ≥ b / F`. | `spot_checks_deter_lies` |

The first two are close to definitions, and their value is the framing. The second is the hole flagged in section 31, now stated as a theorem. The last two are the way out: make the partner's reward the listener's grounded learning, or check at random.

**Numerical check.** `cheap_talk_check.py` uses section 31's world. The partner now lies on every fact the listener can't yet check and tells the truth on the rest. Grounded surprise (bits per fact), mean of 5 seeds, at steps 1,000, 5,000, 10,000 and 20,000:

| Listener | 1k | 5k | 10k | 20k | Liar caught |
| --- | --- | --- | --- | --- | --- |
| Gate, honest partner | 0.163 | 0.000 | 0.000 | 0.000 | |
| Gate alone, selective liar | 3.154 | 23.05 | 21.29 | 28.42 | |
| Gate + spot checks, q = 0.001 | 4.285 | 15.67 | 13.61 | 8.973 | 5/5 |
| Gate + spot checks, q = 0.01 | 0.553 | 0.111 | 0.009 | 0.000 | 5/5 |
| Gate + spot checks, q = 0.05 | 0.555 | 0.103 | 0.008 | 0.000 | 5/5 |

Section 31's gate alone is fooled completely, as `selective_liar_gets_same_trust` says it must be. Checking 1 claim in 100 at random catches the liar early, and the listener ends where it would have with an honest partner. The simulated liar never adapts: it doesn't stop lying once checks start. The deterrence half, where a rational liar stops at `q ≥ b / F`, is the theorem, not the simulation.

**What this means for AUTOMAT.** MiniCPM is not strategic, so section 31 covers it. But any partner trained to be listened to, a person or a model rewarded for engagement, can learn to be right where it gets checked. The fixes are the two above. Spot-check at random, which costs a ground look per check. Or pay the partner in the listener's grounded learning, which is the partner law again: a partner that only gains when you learn has no reason to lie to you.

**Not proved.** The full Crawford–Sobel result, where with bias only coarse, partitioned messages are credible, and how many partitions survive. Repeated-game reputation beyond a single "gate closes for good". Any learning dynamics for the partner's strategy.

**Prior work.** Crawford and Sobel (1982), "Strategic information transmission"; Farrell and Rabin (1996), "Cheap talk"; Milgrom (1981), verifiable disclosure; Kamenica and Gentzkow (2011), "Bayesian persuasion"; Becker (1968), the economics of deterrence, where the expected penalty `q × F` must exceed the gain. What is ours: these results on the learning ledger, and the partner law as the alignment that makes a partner's talk worth hearing.

## 15. The cost of looking: blind search, checking against finding, and optimal learners

This section asks whether superposition, Grover's algorithm, optimal learning and P versus NP add anything to the theory. They add one hard fact and one honest assumption. Every claim below is labelled **proved** (in Lean, sections 33 to 35), **assumed** (stated as a hypothesis or parameter and not proved) or **metaphor** (a structural rhyme with no theorem behind it).

**The hard fact: blind search costs about `N` checks, for anyone (section 33).** A learner looking for one thing among `N`, with no structure to exploit and no partner, can only check candidates against the world one at a time.

| Result | In plain words | Label | Theorem |
| --- | --- | --- | --- |
| Adaptivity buys nothing | Until it succeeds, every answer a searcher gets is "no", so a clever adaptive strategy is a fixed list in disguise. | proved | `blind_search_is_a_fixed_list` |
| At most `k` items in `k` checks | Any strategy finds at most `k` of the `N` possible marks within `k` checks. | proved | `blind_search_finds_at_most` |
| Worst case: `N` checks | With fewer than `N` checks, every strategy misses some mark entirely. | proved | `blind_search_misses` |
| On average, random strategies too | With the mark placed at random, any mixture of strategies succeeds within `k` checks with chance at most `k / N` (Yao's principle). | proved | `random_search_succeeds_at_most` |
| Half the time needs half the checks | Succeeding at least half the time takes at least `N / 2` checks. | proved | `half_the_time_needs_half` |
| A true hint is what pays | If a partner says the mark is in `S` and is right, checking `S` finds it within `|S|` checks, whatever `N` is. Each true bit a partner sends can halve `S`. | proved | `true_hint_bounds_search` |

So a mind can't escape search cost by thinking harder. What makes learning affordable is structure (a world where nearby things are alike, so checking one tells you about others) and partners whose hints check out. That's the grounding and partner story of sections 15, 19 and 31, now with a number on what goes without them.

**The honest assumption: checking is cheaper than finding (section 34).** The trust gate and spot checks of sections 31 and 32 make a partner worth having by checking it. That only pays if checking a claim (cost `c`) is cheaper than finding the answer yourself (cost `g`).

| Result | In plain words | Label | Theorem |
| --- | --- | --- | --- |
| When a checked partner pays | With the deterring check rate `q = b / F` from section 32, a partner pays exactly when `b · c < g · F`. | proved | `checked_partner_pays_iff` |
| No gap, no partner | If checking costs as much as finding and a lie is worth as much as being trusted, a checked partner never pays. | proved | `no_gap_no_partner` |
| An aligned partner always pays | A partner paid in the listener's learning needs no checks, so it pays whenever finding costs anything. | proved | `aligned_partner_always_pays` |
| `c < g` in general | That checking is cheaper than finding, for the problems a robot actually meets. | **assumed** | a parameter, not a theorem |

In blind search the gap is proved: checking a claimed answer is one query, finding it is `N / 2` or more. In general it's the question behind **P versus NP**, which asks whether every problem whose answers are easy to check also has answers that are easy to find. Nothing here proves or disproves that. The blind-search gap doesn't settle it either, because the query model hides the problem's structure, and P versus NP is about whether structure can always be exploited. (Oracle results of this kind are known not to settle it: Baker, Gill and Solovay, 1975.) So the theory takes `c < g` as a parameter and says what follows when it fails: partnership with a possible liar stops paying, and only aligned partners are still worth hearing.

**Optimal learners: two limits nobody gets past (section 35).**

| Result | In plain words | Label | Theorem |
| --- | --- | --- | --- |
| Grover's `√N` lower bound | No quantum algorithm finds an arbitrary mark in fewer than about `√N` queries (Bennett, Bernstein, Brassard and Vazirani, 1997; Zalka, 1999). | **assumed** (a hypothesis `c² · N ≤ Q(N)²`; quantum mechanics is not in Mathlib) | — |
| Quantum search is still unbounded | Given that bound, any fixed budget is exceeded once `N > B² / c²`. | proved from the hypothesis | `quantum_search_still_unbounded` |
| The speedup is at most quadratic | Classical cost is at most `√N / c` times the quantum cost. Quantum helps, but blind search stays expensive. | proved from the hypothesis | `quantum_speedup_at_most_quadratic` |
| Every predictor can be fooled | For any predictor, the sequence that always does the opposite of its prediction makes it wrong at every step (Legg, 2006). | proved | `every_predictor_can_be_fooled` |
| No computable learner is optimal on everything | That sequence is computable whenever the predictor is, so no computable predictor learns every computable sequence. Hutter's AIXI, the optimal learner, is therefore uncomputable. | the diagonal is proved; the computability reading is by inspection, not formalised | — |

**Do we have an optimal Q learner?** No, in either sense. *Q-learning:* tabular Q-learning provably converges to the optimal action values in a finite MDP if every state and action is tried infinitely often (Watkins and Dayan, 1992), but that's a limit, not an efficient learner, and nothing in this repo implements or proves it. *A quantum learner:* the best a quantum computer can do on blind search is Grover's `√N`, which is the limit above. And the optimal learner in general, AIXI, is uncomputable. Every real learner, AUTOMAT included, is a bounded approximation, which is why the theorems are about bounded learners and when they freeze.

**Superposition and the wave function: metaphor only.** Before it checks, a learner holds many hypotheses at once, each with a weight, and a check against the world "collapses" the weights toward what survived. The trust gate's ledger works like that, and so does any Bayesian belief. That's a real structural rhyme. But classical weights are probabilities that only add, while quantum amplitudes can cancel. Cancellation is where Grover's speedup comes from, and nothing in these proofs has it. No theorem here is about quantum states.

**Numerical check.** `blind_search_check.py` has three parts. Random-order classical search takes `(N + 1) / 2` checks on average and finds the mark within `N / 2` checks about half the time, for `N` from 16 to 4,096. With `N = 1,024`, a true hint of `b` bits cuts the average from 506 checks to 128 (2 bits), 8.3 (6 bits) and 1.0 (10 bits). A false hint costs more than no hint (513 to 631 checks), because the named set has to be checked and ruled out first. A classical simulation of Grover's state vector peaks at 3, 6, 12, 25, 50 and 100 iterations for `N` = 16 to 16,384, matching `π/4 · √N`, against `N / 2` classically. That's a simulation of the textbook algorithm, not a proof of its lower bound.

**What is not proved.** The quantum lower bound itself. Anything about P versus NP. That AIXI is uncomputable, beyond the diagonal argument. Lower bounds for *structured* search, which is where real learning lives: these results say what goes without structure, not how much a given structure saves. And the step from "each true bit halves the set" to a bound in bits, `log₂ N` for a perfect partner, which is stated in words, not in Lean.

**Prior work.** Grover (1996), "A fast quantum mechanical algorithm for database search"; Bennett, Bernstein, Brassard and Vazirani (1997), "Strengths and weaknesses of quantum computing"; Zalka (1999), "Grover's quantum searching algorithm is optimal"; Yao (1977), the minimax principle for randomized algorithms; Baker, Gill and Solovay (1975), "Relativizations of the P =? NP question"; Cook (1971); Hutter (2005); Legg (2006), "Is there an elegant universal theory of prediction?"; Leike and Hutter (2015), "Bad universal priors and notions of optimality"; Watkins and Dayan (1992), "Q-learning". What is ours: the query bound tied to the partner's hint and to the trust gate's check-versus-find gap, and the labelling of which parts are proved, assumed and metaphor.

## How these were checked

The first 44 theorems in `AutomatGeneral.lean` were compiled with Lean 4.37.0-rc2 and Mathlib (master, 2026-12-10) on 2026-12-10, with no errors and no `sorry`. `#print axioms` shows only Lean's three standard axioms (propext, Classical.choice, Quot.sound) for every theorem. The check used targeted Mathlib imports rather than `import Mathlib`; the file as shipped says `import Mathlib`, which is a superset, so it should check the same way in the online editor.

The 13 theorems of section 23, the 4 of section 24, the 9 of section 31 and the 4 of section 32 were compiled on 2026-12-11 with Lean 4.36.0 and Mathlib v4.36.0, built from source with targeted imports (Mathlib's download cache was not reachable from the build machine). There were no errors and no `sorry`, and `#print axioms` shows only the same three standard axioms for each theorem. Sections 23, 24, 31 and 32 use only their own definitions, so they don't depend on the earlier sections.

The 13 theorems of sections 33 to 35 were compiled on 2026-12-12 with Lean 4.36.0 and Mathlib v4.36.0, built from source with targeted imports, in the same way. There were no errors and no `sorry`. `#print axioms` shows at most the three standard axioms for each (`every_predictor_can_be_fooled` uses none). No new `axiom` is declared: the Grover lower bound is a hypothesis of the two theorems that use it, so it can't leak into anything else. Sections 33 to 35 use only their own definitions, apart from the prose links to sections 31 and 32.

To check it yourself: open https://live.lean-lang.org, pick "Stable Release", paste `AutomatGeneral.lean`, and wait for Mathlib to load.

## References

- Oudeyer, Kaplan and Hafner (2007), "Intrinsic motivation systems for autonomous mental development" (learning progress per region).
- Friston, Thornton and Clark (2012), "Free-energy minimization and the dark-room problem".
- Sun, Gomez and Schmidhuber (2011), "Planning to be surprised" (information gain in Bayesian RL).
- Bialek, Nemenman and Tishby (2001), "Predictability, complexity, and learning".
- Arora et al. (2024), "Simple linear attention language models balance the recall-throughput tradeoff".
- Baxter (2000), "A model of inductive bias learning".
- Finzi, Qiu, Jiang, Izmailov, Kolter and Wilson (2026), "From Entropy to Epiplexity: Rethinking Information for Computationally Bounded Intelligence", arXiv:2601.03220.
- Hutter (2005), "Universal Artificial Intelligence"; the Hutter Prize rules, hutter1.net/prize/hrules.htm.
- Rissanen (1978), "Modeling by shortest data description"; Grünwald (2007), "The Minimum Description Length Principle".
- Mahoney, "Large Text Compression Benchmark", mattmahoney.net/dc/text.html.
- Carse (1986), "Finite and Infinite Games"; Turing (1950), "Computing Machinery and Intelligence".
- Goodfellow et al. (2014), "Generative Adversarial Nets"; Wang et al. (2019), "Paired Open-Ended Trailblazer (POET)"; Clark and Wilkes-Gibbs (1986), "Referring as a collaborative process".
- Asimov (1942), "Runaround"; Asimov (1985), "Robots and Empire" (the Zeroth Law).
- Baars (1988), "A Cognitive Theory of Consciousness"; Dehaene, Kerszberg and Changeux (1998); Dehaene and Changeux (2011), "Experimental and theoretical approaches to conscious processing".
- Goyal et al. (2022), "Coordination Among Neural Modules Through a Shared Global Workspace", ICLR.
- Pezzulo, Donnarumma and Dindo (2013), "Human sensorimotor communication: a theory of signaling in online social interactions"; Kelso (1995), "Dynamic Patterns".
- Rao and Ballard (1999), predictive coding; Friston and Penny (2011), Bayesian model reduction.
- Lizier, Prokopenko and Zomaya (2008), "A framework for the local information dynamics of distributed computation in complex systems".
- Immler and Tan (2020), "The Poincaré–Bendixson Theorem in Isabelle/HOL", CPP 2020.
- Kuramoto (1975), "Self-entrainment of a population of coupled non-linear oscillators"; Strogatz (2000), "From Kuramoto to Crawford".
- Friston and Frith (2015), "A Duet for one", Consciousness and Cognition.
- Schmidhuber (2013), "PowerPlay: training an increasingly general problem solver by continually searching for the simplest still unsolvable problem".
- Poincaré (1890), "Sur le problème des trois corps et les équations de la dynamique"; Lorenz (1963), "Deterministic nonperiodic flow".
- Langton (1990), "Computation at the edge of chaos"; Kauffman (1993), "The Origins of Order"; Packard (1988), "Adaptation toward the edge of chaos".
- Chenciner and Montgomery (2000), "A remarkable periodic solution of the three-body problem in the case of equal masses", Annals of Mathematics.
- Shannon (1948), "A Mathematical Theory of Communication"; Cover and Thomas (2006), "Elements of Information Theory".
- Feldman and Friston (2010), "Attention, uncertainty, and free-energy", Frontiers in Human Neuroscience.
- Sperber, Clément, Heintz, Mascaro, Mercier, Origgi and Wilson (2010), "Epistemic vigilance", Mind & Language.
- Ji et al. (2023), "Survey of hallucination in natural language generation", ACM Computing Surveys.
- Crawford and Sobel (1982), "Strategic information transmission", Econometrica; Farrell and Rabin (1996), "Cheap talk", Journal of Economic Perspectives.
- Milgrom (1981), "Good news and bad news: representation theorems and applications"; Kamenica and Gentzkow (2011), "Bayesian persuasion", American Economic Review.
- Becker (1968), "Crime and punishment: an economic approach", Journal of Political Economy.
- Grover (1996), "A fast quantum mechanical algorithm for database search", STOC; Bennett, Bernstein, Brassard and Vazirani (1997), "Strengths and weaknesses of quantum computing", SIAM Journal on Computing; Zalka (1999), "Grover's quantum searching algorithm is optimal", Physical Review A.
- Yao (1977), "Probabilistic computations: toward a unified measure of complexity"; Baker, Gill and Solovay (1975), "Relativizations of the P =? NP question"; Cook (1971), "The complexity of theorem-proving procedures".
- Legg (2006), "Is there an elegant universal theory of prediction?"; Leike and Hutter (2015), "Bad universal priors and notions of optimality", COLT.
- Watkins and Dayan (1992), "Q-learning", Machine Learning.
