# Keep policy: what to keep from a film, per episode and per sense

Step 2 (memory) starts with a keep policy. Each film is cut into 10-minute sessions and, inside
them, into episodes at MiniCPM-o's omni (frame plus sound) surprise cuts. Before each session, a
policy picks episodes from the previous two sessions to keep under a fixed token budget, each as
**words** (the subtitles), **audio** (the clip), a **frame** (the middle frame, 64 tokens) or
**state** (the model's own cached keys and values for those words, kept at their positions). The
memory is read before the session by MiniCPM-o's language model, and the score is bits saved per
carried word (words of the session already heard earlier), as in `docs/carryover.md`.

Films: His Girl Friday (1940, all 92 min), and the first hour of My Man Godfrey (1936), D.O.A.
(1950) and Charade (1963). 24 sessions with a memory, 5,962 measured items plus noise-floor items.

Code: `automat.bench.keep` (`Film`, features, `affect`, `states`), `scripts/keep_values.py` (what
each item saves on its own), `scripts/keep_state.py` (the same for kept state),
`scripts/keep_policy.py` (floor, rule, calibration, the comparison, the chosen items). Results per
film in `~/automat_research/data/films/curves/<film>/keep_policy.json`.

## How it ties to the Lean results

- **Noise floor** (`noisy_tv_pays_no_fun`): per sense, the mean plus one sd of what items from
  *another film* save. Only gain above that counts as worth.
- **Calibration first** (`keeping_a_memory_never_hurts_on_average` holds for calibrated
  predictions): a ridge rule per sense, trained leave-one-film-out on features known when the
  item is stored (age, length, words, speech share, names, recurring words, text surprise, omni
  speak, picture change, loudness, tokens, arousal, valence). Kept items' measured gain must
  average positive, or it is an alarm.
- **Recall gauge** (Duet for One's past-self slot): the running mean of surprise with the kept
  memory minus without, over the whole session. When it is not positive, recall nothing.

## Results

Calibration of the rule, held-out predicted against measured bits saved per item (quintiles):

| Sense | slope | r | lowest quintile | highest quintile |
| --- | --- | --- | --- | --- |
| words | 0.74 | 0.41 | +3.8 -> +8.8 | +33.9 -> +32.0 |
| audio | 0.52 | 0.26 | +10.9 -> +18.9 | +33.9 -> +32.4 |
| frame | 0.21 | 0.08 | +10.8 -> +16.6 | +21.5 -> +18.7 |
| state | 0.57 | 0.22 | -21.0 -> -14.7 | +16.9 -> +9.2 |

Words are calibrated enough to use; frames are not (the rule cannot tell a useful frame from
another). Noise floors per item: words 11 to 15 bits, audio 24 to 27, frames 23 to 26.
Kept items' measured gain averages +21 to +30 bits per film, above every floor: **no alarm**.

At equal token cost (bits saved per carried word, 95% CI over 24 film x session pairs):

| Policy | 300 tokens | 800 tokens |
| --- | --- | --- |
| Latest lines | 0.43 [0.36, 0.51] | 0.70 [0.58, 0.81] |
| Random episodes (words) | 0.41 [0.33, 0.50] | 0.69 [0.57, 0.82] |
| Rule, words only | 0.45 [0.37, 0.54] | 0.62 [0.53, 0.71] |
| Keep (rule, all senses) | 0.47 [0.38, 0.55] | 0.62 [0.53, 0.71] |
| Keep + recall gauge | 0.47 [0.38, 0.55] | 0.62 [0.52, 0.71] |
| Oracle (measured worth) | 0.74 [0.64, 0.86] | 1.12 [0.95, 1.31] |

- **The keep rule is not better than the latest lines.** It edges them at 300 tokens (+0.04, inside
  the noise) and loses at 800 (-0.08). Adding audio, frames and state to the menu changes nothing
  over the words-only rule, because the rule almost never picks them.
- **There is a lot to gain.** The oracle, which knows each item's measured worth, saves 1.7x the
  latest lines at 300 tokens and 1.6x at 800. Choosing well pays; predicting what will pay from
  what is known at storage time is the bottleneck (words r = 0.41).
- **Per-item worth does not add up.** At 800 tokens the rule's picks are worse than random
  episodes, though each pick was worth more alone: the picks overlap (same characters, same
  topic), which a per-item rule cannot see. This is what regrouping/dreaming should fix.
- **The gauge never switched recall off**: the kept memory helped the whole session in every one
  of the 24 sessions, so recall always paid here.
- **The per-sense choices** (`chosen` in each `keep_policy.json`, with time, tokens, gain, worth,
  speech share, arousal, valence and the words): 304 of 310 kept items were words. Audio was kept
  twice (His Girl Friday, 800 tokens, both speech-heavy) and state four times (Charade, the
  same two low-speech episodes at both budgets, speech share 0.41). Low-speech episodes were not kept as frames: frame worth sits below its floor, and the
  rule cannot find the frames that pay.
- **Kept state needs an attention sink.** A slice of cache taken from mid-session cost ~460 bits
  per session; reading a short header first, at position 0, and putting it in front of every kept
  slice turns that into a gain (D.O.A., 6 episodes: +3 to +27 bits, against +8 to +35 for the
  same words re-read as text). Even so, state from *another* film saves more than this film's own
  (floors 36 to 96 bits against a mean near zero): most of what a kept state does is set the model
  up for continuing text, and slices far back in position interfere less. State is not worth
  keeping as content yet.

## Arousal and valence

The author asked whether we look at valence and arousal. Read from surprise alone (Joffily &
Coricelli 2013): **arousal** is the size of an episode's surprise (mean z of omni speak, picture
change and loudness); **valence** is its direction, falling surprise positive, measured inside the
episode (minus its slope) and from the episode before (minus the change, `valence_prev`).

Correlation with floor-subtracted bits saved per token:

| Sense | arousal | valence (inside) | valence (from the episode before) |
| --- | --- | --- | --- |
| words | -0.04 | -0.04 | +0.14 |
| audio | -0.09 | -0.01 | +0.15 |
| frame | -0.02 | -0.02 | +0.04 |
| state | -0.26 | -0.04 | +0.27 |

- **Valence from the episode before predicts worth in every sense**: an episode that is calmer
  than the one before it (surprise has come down) is worth more per token as memory. In the
  free-energy reading, these are the episodes where things have just started making sense again.
- **Arousal does not help, and hurts state**: high-surprise episodes are worth less per token.
- **Valence inside an episode is uninformative**, and is biased: episodes start at surprise peaks,
  so surprise nearly always falls inside one.
- In median splits, low arousal with falling surprise relative to the episode before is the best
  quadrant for words and audio; the high-arousal quadrants are the worst for every sense.
