# How to stay at the party: storyboard for the explainer animations

Twelve short scenes (about 17 to 35 seconds each, about 5 minutes in all) for the simple explainer
version of the theory (draft 3, `docs/theory.md`, PR 18). They tell the theory as a pool party, with
the Turing test at the centre. Code: `explainer.py`. Render and stitch: `./render_explainer.sh -qh`,
which writes `how_to_stay_at_the_party.mp4`.

The scenes reuse the palette, text helpers and sound vocabulary of the first film (`laws.py`,
`sonify.py`): orange is surprise, teal is learning, gold is what the world creates and boredom, a
pluck is learning, a swell is the flip, a blip is a word.

## One rule: every claim wears a badge

The bottom of every frame is an evidence strip. Each claim on screen carries one of the explainer's
labels, and the theorem names are printed in mono so they can be looked up:

| Badge | Meaning |
|---|---|
| PROVED | checked by Lean: true about the model |
| MEASURED | seen in a real experiment, usually small |
| SIMULATED | the model run as a program, with the parameters on screen |
| INTERPRETED | proved pieces strung together; no single theorem says it |
| METAPHOR | a picture that helps, never evidence |

The party itself is always tagged METAPHOR when it first appears in a scene.

## Scenes, in the explainer's slot order

The slots follow the theory-draft thread's `theory/explainer-storyboards.md` (ten slots). Two
scenes from the first cut stay in as extras because the brief asked for them: the flip (4b) and old
friends (9b). The colours are the first film's palette, not the slot file's, so all the films match.

| Slot | Scene | What you see | Badges |
|---|---|---|---|
| 1 | `PoolParty` | Title, a pool of guests. New guests (gold) arrive through the gate; cannonballs are orange rings and the learner's surprise jumps; a teal flash and a "fun" counter tick when it makes sense. One guest walks into the quiet bedroom and the door shuts. | METAPHOR |
| 2 | `SurpriseParty` | Lights snap on; surprise spikes, then falls to a floor and the area above the floor fills teal: fun. Then a static TV: counting only its drops keeps paying; subtract the floor first and the counter stops. | PROVED `fun_bounded_by_resolvable_surprise`, `raw_surprise_pays_the_noisy_tv`, `jitter_earns_resolution_strokes`, `noisy_tv_pays_no_fun` |
| 3 | `GuestList` | Six name tags with a growing "uses × saving" bar against a fixed upkeep line. Those past it turn teal and crystallise; the rest fade. "Mia's phone number" is relabelled "a friend's stories": same switch. | METAPHOR; PROVED `keep_what_pays_is_best`, `pattern_nucleates_iff`, `gate_from_the_trunk`, `gate_is_best_trust` |
| 4 | `ShutTheDoor` | The learner walks upstairs: surprise falls, "fun as the drop in one signal" climbs, learned stays at zero; counted place by place, the fun goes back to zero. A "left to learn" bar in the bedroom gets deposits from the party while the door is open; the door shuts, the bar drains, the learner greys out. | PROVED `dark_room_pays`, `trajectory_fun_splits`, `fun_bounded_by_regions`, `learning_is_fed_by_the_world`, `uncertainty_ledger`; MEASURED early Pokémon learners in the player's bedroom |
| 4b | `BackToThePool` | The flip: boredom climbs, resets on real learning, reaches the line; the door opens and the learner goes to the spot with most left to learn. Then the bad flip: wipe 15 of 50 map cells and relearn them; "fun as counted" fills, "really new" stays empty. | PROVED `stale_basin_triggers_flip`, `learning_holds_off_flip`, `flip_to_a_gap_pays`, `forgetting_is_fake_fun`; MEASURED 5 of 6 runs before a forgetting flip, 0 of 17 after |
| 5 | `AliveOrDead` | A ring of eight guests passes an orange ball of surprise. Each pass learns 20% of it and stirs up gain × that much again. At gain 0.6 the ball shrinks and the room dims; the learning stops near 25 bits. The ring grows to 14: still shrinks. Then two rings: gain 1.0 holds its ball; gain 0.6 with new guests arriving keeps it alive. | METAPHOR; SIMULATED (gain 0.6 and 1.0, 20% per pass); PROVED `group_learning_is_finite`, `endless_group_needs_gain_one`, `endless_needs_gain_or_ground` |
| 6 | `DeepEnd` | Floaties (a map, a planner, button macros, a story-text reader): 0 to 2 of 3 runs reached Route 1. Floaties off, into the deep end with a plain grid of pixels and four buttons; it names itself AAAAAAI; 9 of 9 runs. Then steps to Route 1 (fewer is faster): alone about 66,000, random partner about 44,000, English-speaking partner about 61,000. | MEASURED throughout, with "3 runs per arm" on screen |
| 7 | `ImitationGame` | A judge between a person and a machine; eight messages each, a lips shape and a voice. Checked one sense at a time the judge's meter stays at 0.00: passing teaches the judge nothing. Two chatbots: "You're absolutely right!" / "I completely agree!", fading. Then the judge binds lips to voice; the machine's pairs disagree half the time and the meter rises to 0.50. | PROVED `imitation_is_a_nash_equilibrium`, `judge_belief_never_moves`, `senses_match_one_at_a_time`, `binding_breaks_the_equilibrium`, `bound_judge_still_learns`; MEASURED chatbots froze, fitted gain 0.64 to 0.91; INTERPRETED the infinite Turing test |
| 8 | `DemonAtTheDoor` | A doorman at the gate. A friend's and a fluent talker's claims ("I know the host", "SQUIRREL", "ASH") are checked against the world, some at random (a die); trust bars rise and fall and the gate closes on the talker. Then shares of grounded, mimic and made-up talkers over generations: with a doorman the ungrounded shrink; without one the mimic grows. "Reality is what survives checks." | PROVED `independent_talk_carries_no_ground`, `gate_is_best_trust`, `gate_never_hurts`, `gated_judge_keeps_gain`, `spot_checks_deter_lies`, `gated_replicator_drops_the_ungrounded`, `ungated_replicator_feeds_the_mimic`; MEASURED the AI partner's ~900 messages and no grounded words; SIMULATED the bar heights |
| 9 | `Vibes` | An audience of dots; a laugh spreads to neighbours. Then two rhythms: drifting, then locked in turns, then speeded up until turn-taking snaps to together (HKB). Words drop away from a speech bubble. | MEASURED recent laughter as the best laugh cue; SIMULATED the spreading dots; PROVED `in_phase_holds_iff` (outside the tree); METAPHOR |
| 9b | `OldFriends` | Just met: the same eight words of agreement every turn. Old friends: 8, 5, 3, 1, then a look and a laugh. Both flip to a new game. | PROVED `stuck_equilibrium_costs_words_forever`, `grounded_equilibrium_needs_no_words`, `stale_basin_triggers_flip`; METAPHOR |
| 10 | `OneTree` | The ground ("you can't learn more than the world gives"), a planted root ("keep what pays"), two branches, coins falling ("checks are the currency"), the test, the flip as a sapling beside it. Final card: "Can partners keep each other learning forever?" | PROVED as above, plus `ledger_needs_a_world_law`, `yes_no_checks_carry_at_most_one_bit`; INTERPRETED the infinite Turing test |

## Notes

- The Pokémon screen is an abstract grid of green pixels, not game art.
- No surprise curve is drawn for the deep-end runs, because the data is not in the repo; only the
  numbers the draft reports are shown. When the run logs land, a measured curve can be added as its
  own beat.
- When the explainer marks its own animation spots, scenes can be reordered or split to match.
