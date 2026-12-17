# The laws of learning, animated: storyboard

A short film that explains AUTOMAT through its Lean theorems. Every scene animates one or two
theorems and names them on screen, with an honesty tag: **known** (a textbook result, restated
and machine-checked), **framing** (known parts, our combination) or **looks new** (as far as
NOVELTY.md could find). The film ends without words.

## Premise: how you learn the funk is how you learn anything

The third cut, `how_you_learn_the_funk.mp4` (`pocket_film.py`, `render_pocket.sh`), is the film
built around that sentence. One learner listens to a funk band, bar by bar, and learns to play in
the pocket. Nothing is drawn by hand: `automat.pocket.simulate` computes the learner's beliefs,
surprise, ledger, kept parts, timing and boredom, and both the picture and the music are made from
those numbers. It layers up the way you would learn the music: the one first, then the backbeat and
the hats, then the bass, the clav hook, the chords, the bridge, and back.

It uses words now, a few at a time. Each element of the picture has its moment: it comes in when a
caption explains it, stays while it matters, and then recedes so the groove carries the screen.
Rows appear only when their player enters. The tank shows for the first groove and the bridge, the
chord strip for the hook and the bridge, the pocket clock for the groove and the outro, boredom only
while it builds, and the whole song's surprise once, near the end. Each caption names the theorem
behind it in small type underneath. The timing lives in `SHOW` and `CAPTIONS` in `pocket_film.py`.

The infinite Turing test is not in this film. "Every learner is a teacher" fits the funk, since what
you keep you play back into the room, so it gets one line in the bridge. "Passing the Turing test is
failing it" is about imitation, not learning a groove, and it stays its own story in the main film
(`Imitation`, `Teacher`, `TwoEquilibria`).

| You hear / see | What it is | Law |
|---|---|---|
| The one is learned first | Hits on strong beats teach more (the metric hierarchy). The first section is just the kick on the one and the hats on the beat. | A modelling choice (the `METRIC` weights), not a theorem |
| Red rings on the grid | Surprise: a hit the learner didn't expect, or an expected one that didn't come | surprise, the quantity everything is built on |
| Gold drops into the tank when a section starts | The band changes: new uncertainty from the world | `uncertainty_ledger` (the `created` term), checked bar by bar in `tests/test_pocket.py` |
| Teal drops from the tank to the row lights | What was learned this bar | `uncertainty_ledger` (the `learned` term) |
| The dashed line in the tank; the shaker row never lights up | The shaker hits at random. That part of the surprise never goes away, and it is never worth keeping | `noisy_tv_pays_no_fun`, `noise_never_nucleates` |
| A row light turns on and the learner starts playing that part | The part has been heard often enough to pay for itself | `pattern_nucleates_iff` |
| The chord strip, and the learner's guess above it | The progression is the slow timescale. Once the learner predicts it, its notes follow the chord: the fast notes are slaved to the slow harmony | Haken's slaving; learned as second-order transitions |
| White dots slide to the middle of their cells; two beads on the clock come together | The pocket: the learner's timing pulled into phase with the band, more strongly the more it can predict | `in_phase_holds_iff` (HKB) |
| The gold pressure bar fills, a fill, and the band moves on | Nothing new to learn here: the learner calls the change ("take it to the bridge") | `stale_basin_triggers_flip`, `learning_holds_off_flip` |
| The chorus comes back and settles in a few bars | Most of what it learned the first time is still there (the bridge only overwrote some rows) | in the spirit of `library_never_slower`; the learner here has one shared model, not a library |
| The end: nothing surprises it, everybody on the one | The grounded equilibrium | `grounded_equilibrium_needs_no_words` |

**Music theory, side by side with the laws.**

- *Tension and release is surprise and its resolution.* Huron's expectation theory (Sweet
  Anticipation, 2006) treats musical pleasure as prediction: a cadence pays because it was expected
  and confirmed. That is fun as the drop in surprise.
- *Groove sits between boring and noise.* Witek et al. (2014) found that people want to move most at
  medium syncopation: too predictable is dull, too complex is noise. That is the same inverted U as
  curiosity: no resolvable surprise in a dark room, none in a noisy TV.
- *The pocket is entrainment.* Large and Jones (1999) model the listener's attention as an oscillator
  that locks to the beat; HKB is the two-person version. Being in the pocket is a stable phase.
- *The one is the slow variable.* The bar is the slowest beat, and everything faster is heard
  against it. That is the slaving hierarchy, and why funk players lean on the one (Danielsen, 2006,
  on the grooves of James Brown and Parliament).
- *A hook is a nucleated rule.* A figure repeated enough becomes something you expect, then
  something you play: keep or drop.
- *The bridge is the flip.* When the groove has nothing left to teach, the band goes somewhere new
  and comes back. The return is learned fast because it was kept.
- *Call and response is the party reward.* Each player's line is the other's world (the teacher
  theorems in the main film).

Modelling choices, not theorems: how much each step and each instrument teaches (`METRIC`,
`SALIENCE`), the forgetting rate, the upkeep that sets when a part is kept, and the coupling that
sets how fast the pocket closes. The learner hears its own section changes as given; it does not
segment the song itself.

The arc follows three lines from the author:

- *Infinite learner is infinite teacher.* A learner's fun is fed by what the world creates
  (first law). A partner is part of that world, so a learner that never runs out of learning
  needs, and becomes, a source of learnable novelty for others.
- *By passing the Turing test you have failed the Turing test.* Imitation makes the machine
  perfectly predictable to its judge. The judge then learns nothing: an equilibrium with no
  fun left in it.
- *Ends at equilibrium, until no words are necessary.* The last scene is two rhythms locking
  in phase, surprise settling to its floor, and no text at all.

The film runs in three acts: the laws (one learner), the keep-or-drop rule and the flip (what to
keep, when to leave), and the infinite game (two learners).

| # | Scene (class) | What you see | Theorem(s) | Tag | Status |
|---|---|---|---|---|---|
| 0 | `laws.Title` | "Fun is the drop in surprise." A surprise curve falls to its floor; the area it clears lights up. | `fun_bounded_by_resolvable_surprise` | known | rendered |
| 1 | `laws.Ledger` | A tank of uncertainty. Gold drops fall in (created by the world), red drops come back (forgotten), teal drops drain into a pile (learned). Close the world and the tank runs dry. | `uncertainty_ledger`, `learning_is_fed_by_the_world` | framing | rendered |
| 2 | `NoisyTV` | A static screen. Raw surprise pays forever; learning progress pays nothing. Then the jitter signal: counting only drops pays one stroke per two moments, unless the floor comes off first. | `noisy_tv_pays_no_fun`, `raw_surprise_pays_the_noisy_tv`, `jitter_earns_resolution_strokes` | known / looks new | planned |
| 3 | `laws.DarkRoom` | A robot walks from a noisy place to a quiet one and learns nothing, yet the fun meter climbs, all of it floor drop. Walking back into the unknown costs the same. Measured per region, both pay zero. | `trajectory_fun_splits`, `dark_room_pays`, `fun_bounded_by_regions` | looks new | rendered |
| 4 | `laws.KeepOrDrop` | A pattern recurs, n climbs. A Landau curve a·φ² + b·φ⁴ with a = upkeep + floor − n·saved splits into two wells and the ball falls in: rule kept. Raise the upkeep price (the temperature) and it melts. | `pattern_nucleates_iff`, `pattern_crystallizes`, `pattern_dissolves` | known (MDL, Landau); framing | rendered |
| 5 | `Categories` | Three tasks each use a pattern once: in no single task does it pay. Stack the tasks and it nucleates. | `category_invisible_in_any_one_task`, `meta_learning_pays_iff` | looks new (minimal witness) | planned |
| 6 | `laws.Flip` | Fun bars against ε, and a pressure column against θ. Real learning resets pressure, so it never fires. In a stale basin pressure climbs to θ, the flip fires, and learning resumes. | `learning_holds_off_flip`, `stale_basin_triggers_flip` | looks new (the guarantee pair) | rendered |
| 6b | `laws.Runaround` | Asimov's Speedy circles the selenium pool at the radius where the order's pull and the danger's push cancel; a looping four-note figure with no home note. Powell steps into danger, a swell, and Speedy leaves. | `weighted_laws_can_stall`, `stale_basin_triggers_flip` | known (intermediate value theorem); the Asimov reading is ours | rendered |
| 7 | `laws.Imitation` | A machine's message distribution morphs into a person's. The judge's evidence per message (the KL gap) falls to 0 bits. *Passing the Turing test is failing it.* | `passing_teaches_the_judge_nothing` | framing (a GAN at equilibrium) | rendered |
| 8 | `laws.Teacher` | B's total learning, A's ceiling (A's start + all B learned), and A under it. B stops learning and A's ceiling goes flat. *Infinite learner, infinite teacher.* | `learner_keeps_pace_with_teacher`, `finite_teacher_finite_learner` | framing (self-play, POET) | rendered |
| 8b | `laws.Workspace` | Specialists bid for a small workspace; the highest wins and is broadcast to all of them (a chord in both ears). Then a table two partners share: taking blocks from a partner who learns faster lowers what the pair learns. | `workspace_has_a_winner`, `broadcasting_never_hurts`, `taking_the_blocks`, `taking_from_a_faster_learner_never_pays` | known (Baars, Goyal et al.); the shared table is ours | rendered |
| 9 | `laws.TwoEquilibria` | Two conversations. Stuck: the same eight words every turn, a word count with no end. Grounded: the description shrinks each round to nothing. Neither pays fun, so the flip fires in both: an escape, and a new game. | `stuck_equilibrium_costs_words_forever`, `grounded_equilibrium_needs_no_words`, `stale_basin_triggers_flip` | framing (Clark and Wilkes-Gibbs 1986) | rendered |
| 10 | `duplex.Duplex` | Two parties who may only speak in lawlang terms. Teal and orange drawings of the same four terms start apart; each turn says only what is still surprising; the drawings merge, the messages shrink to nothing, the words fade, and the picture stops changing. | `grounded_equilibrium_needs_no_words` | the loop is real code, tested | rendered |
| 11 | `laws.Equilibrium` | Wordless. Two rhythms drift into phase under HKB coupling; surprise settles on its floor; the light dims. Then one small new orbit begins: the flip, from the grounded equilibrium, into a new game. | `in_phase_holds_iff`, `equilibrium_learning_runs_out`, `stale_basin_triggers_flip` (named here, never on screen) | known | rendered |

Also rendered: `duplex.DuplexStuck`, the same loop with two parties who never learn. The same
words come back each turn and nothing settles (`stuck_equilibrium_costs_words_forever`).

## The song cut: no words, one groove

`render_song.sh` renders the film as one original funk song, `laws_of_learning_song.mp4`, with every
word on screen turned invisible. It is the same scenes, re-scored by `funk.py`. Each scene is a verse,
the chorus carries the hook, and the scene's own numbers decide who plays, which notes and how tight.
Every instrument is played as a drum (short, percussive, on a 16th-note grid at 100 BPM), and the
groove leans on the one. The theorem names live in a subtitle track that is off by default.

| Part | Scene | What the band does |
|---|---|---|
| Intro | `song.TheOne` | A clock of 16 steps. Five players (kick, horns, bass, clav, open hat) each hit once a bar at their own step, and drift onto the one until they all land on it together. |
| Verse | `Ledger` | What is learned writes the bassline note by note; uncertainty is a rough clav that thins as the tank drains; open hats are what the world creates, ghost snares are what is forgotten. |
| Chorus | `song.Chorus` | The surprise curve falls to its floor while the full band plays the hook. The hook is the rule the song keeps. |
| Verse | `DarkRoom` | The noise floor is a shaker; the clav riff falls with the floor but stays detuned, because nothing is learned; a bell pays the unearned fun. |
| Verse | `KeepOrDrop` | The hook comes round every bar. Loose and alone below the critical count; once it nucleates, the horns and bass lock onto it. Heat melts it. |
| Chorus | | |
| Verse | `Flip` | Learning is a clav chop, no learning is a hole; pressure is a riser and the hats thin; the flip is a snare fill and everyone on the one, a fourth higher. |
| Verse | `Runaround` | One diminished bar, exactly the same every time, no home note. Powell's flip is a fill and the one. |
| Bridge | `Imitation` | Call and response: the person's horns call, the machine's clav answers, off by the KL gap, until it is an exact copy and the exchange goes nowhere. |
| Bridge | `Teacher` | The teacher climbs the scale while it learns; the learner follows and can only go as far; both freeze when the teacher stops. |
| Verse | `Workspace` | Each specialist bids on its own instrument; the winner is broadcast, the whole band in unison for a bar; then my clav and my partner's horns split the slots. |
| Chorus | | |
| Verse | `TwoEquilibria` | Every word is a chop: the stuck side never lets up, the grounded side thins to nothing; a flip on each side. |
| Verse | `Duplex` | Each term is one riff note played by both parties, as far apart in pitch as their views; every word is a hat; they slide into unison and the hats stop. |
| Outro | `Equilibrium` | The robot's clav and the partner's bass play from their own phases, off the grid, and fall into one beat; the drums drop away; the new game lands on the one. |

On "every instrument is a drum" and the one: this is an original homage to that idea from funk. No
recordings, samples or clips are used; every sound is synthesised in `funk.py`.

## The soundtrack is the maths

Every scene samples the same state that draws its picture (its trackers, or the lawlang views in
`Duplex`) once per frame, and `sonify.py` turns that state into sound with one fixed vocabulary,
so a sound means the same thing in every scene:

| State | Sound |
|---|---|
| surprise | pitch above its chord tone, with a detuned twin that beats: high surprise is high and rough, the floor is consonant |
| noise floor | hiss (the noisy place in the dark room is loud static) |
| learning (a drop in surprise) | a pluck, louder for a bigger drop, climbing the chord |
| kept structure | the bass: a kept rule is a bass note that locks in, and melts with the rule |
| pressure | a tension tone that climbs and trembles as boredom adds up |
| the flip | a swell, then the key moves up a fourth: a new game |
| words | a blip per word; the grounded equilibrium is silent |
| two parties | left and right ears; disagreement is an interval, agreement is unison |

Timescales are frequency bands, after Haken's slaving hierarchy: slow structure in the bass, learning
in the middle, moments and words on top. The bass sets the key, and the middle voice is pulled onto
the key's chord tones as its surprise settles, so you hear fast variables being enslaved to the slow
one. Some scene-specific readings: in the dark room the pitch falls with the floor but never stops
beating (nothing is learned); in the Turing scene the machine's tone is detuned from the person's
by the KL gap, so the beating slows to nothing as the judge loses the evidence; in the ending the two
rhythms fall into one beat and the tritone between the voices closes to unison.

The sound was checked by its waveforms and spectrograms, not by ear. Levels and timbres will want a
listening pass.

## lawlang: talking only in theorems

`src/automat/lawlang` is a small language whose words are the theorems' subjects: `surprise`,
`ledger`, `keep`, `flip`, `phase`, and from PR 8's newer sections `target` (where a flip should go,
`flip_to_a_gap_pays`), `stall` (`weighted_laws_can_stall`) and `workspace` (`taking_the_blocks`). Each term lists the theorems it stands for, its arguments,
and a check that the theorem's hypotheses hold, so `surprise(start=0.5, floor=1)` is not a
sentence of the language (the bound assumes surprise never starts below its floor), and neither
is `hello()`. That is the crutch: two parties can only say what the laws can say.

The duplex loop (`duplex()`) is the conversation. Each party has its own view of every term. On
its turn it says only the arguments it still finds surprising (its view against what it last
heard); the listener moves its own view toward what it hears, at its learning rate; silence about
something you were just told counts as assent. When two turns in a row are empty the loop stops:
the grounded equilibrium. With learning rate 0 on both sides it never stops (the stuck
equilibrium), and with a teacher who never moves the learner converges to the teacher. All three
are tests in `tests/test_lawlang.py`.

Manim is one renderer of the language (`duplex.py` draws each term as a small glyph per party).
The language itself is plain data with no Manim dependency.

**How far this can go.** Feasible now: any model (an LLM, MiniCPM-o) can be prompted to answer
only in lawlang terms, validated by `parse`, and its messages fed to the loop; the transcript is
then a film. Not feasible with Manim as it is: true live streaming. Manim renders offline, at
seconds per scene. A live duplex view needs a renderer that draws the same terms in a browser or
canvas each frame (the terms are small enough that this is easy); Manim stays the renderer for
the finished film. The open design question is what the parties' views *are*. Here they are
hand-set numbers. In AUTOMAT they would be the robot's own surprise, ledger and pressure
signals, so that the robot describes itself in the laws, and a partner answers in kind.

## Notes on honesty

- No theorem in the Lean files is new mathematics (NOVELTY.md). The film says "machine-checked",
  never "discovered".
- Act III's Turing test and teacher theorems are real Lean theorems (PR 8, section 19), but the
  math in them is trivial; the reading is the contribution, and the tags say "framing".
- The storyboard is a choice of what to show, so it is not exhaustive: 91 theorems, 14 scenes.
- "Every robot is a thermostat whose set point is its own surprise" is a framing with no theorem of
  its own yet, so no scene claims it.
- `AutomatGeneral.lean` (44 theorems) is in PR 8; `AutomatTheorems.lean` (47) is in the project files.

## Rendering

```bash
pip install manim            # needs cairo and pango dev headers; no LaTeX needed
cd animations
PYTHONPATH=../src:. manim -qh laws.py Ledger   # one scene, 1080p
./render_all.sh -qh          # every scene, stitched into laws_of_learning.mp4
./render_song.sh -qh         # the wordless song cut, laws_of_learning_song.mp4
```
