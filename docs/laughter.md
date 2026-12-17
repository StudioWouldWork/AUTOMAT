# Does surprise predict where the audience laughs?

A joke is a surprise that pays off: the setup builds a prediction, the punchline breaks it in a way
that suddenly makes sense, and the room laughs. If that is right, crowd laughter is a free,
timestamped label for "surprise worth keeping", the same thing the keep policy and the event
boundary work are after. Two questions:

1. Does a language model's surprise mark the sentences that get a laugh, beyond cheap cues?
2. Does *resolved* surprise (a spike the setup explains, or a spike followed by a quick drop) beat
   plain surprise?

Code: `automat.bench.laughter`, `scripts/laugh_surprise.py`, `tests/test_laughter.py`.

## Answer

1. **Yes, a little for stand-up and clearly for TED.** Adding three plain surprise numbers per
   sentence to the baselines lifts cross-validated AUC by +0.012 [+0.007, +0.018] on stand-up and
   +0.063 [+0.040, +0.094] on TED. In TED the word right before "(Laughter)" is about three times
   as surprising (in z units within the talk) as an ordinary sentence end.
2. **No.** None of the three "resolved" measures adds anything once plain surprise is in
   (+0.001, -0.000 and -0.001 AUC, all inside or at zero). The setup-explains-it measure even points
   the wrong way: laugh lines are explained *less* by their setup than other lines. What the model
   picks up is incongruity, not resolution.

Recent laughter (the share of the last 10 lines that got a laugh) is the strongest single cue in
both corpora, as TIC-TALK found. Surprise is the second.

## Data

Nothing here goes in git.

| What | Source | License | Used |
| --- | --- | --- | --- |
| Stand-up sets with word times and laughter per word | StandUp4AI (Barriere et al., Findings of EMNLP 2025), `github.com/sofia-callejas/seq-Standup4AI`, `dataset/en_us/emnlp+jahak/all` | CC BY-NC 4.0 | 120 of 319 English (US) sets, drawn with seed 0: 17,469 sentences, 34% laughed |
| TED transcripts with "(Laughter)" marks | the Kaggle TED dump, copy in `github.com/owentemple/TED-talks`, `data/transcripts.csv` (Mac Roman encoded) | TED: CC BY-NC-ND | 80 of 2,467 talks, drawn with seed 0: 10,197 sentences, 3.4% laughed |

StandUp4AI's laughter is detected in the audio by a model, not marked by people, and its words come
from Whisper. A word tagged B or U is the last word before a laugh starts. TED's marks are human
but have no times, and a mark sits after a whole sentence.

UR-FUNNY was the first choice, but it is on Dropbox (not reachable from here) and is cut into
setup/punchline pairs, so it cannot test where in a stream laughs land.

## Method

Model: Qwen3-0.6B (Docker Hub `ai/qwen3:0.6b-safetensors`, fetched through `mirror.gcr.io`; the
weight file's sha256 matches the manifest), float32 on 4 CPU cores, 1024-token windows with a
768-token stride, using the existing `automat.surprise.text_lm` layout, windowing and alignment.
Scoring took 69 minutes.

Sentences: stand-up words are grouped at Whisper's sentence punctuation (runs without it are cut at
60 words); a sentence laughs if any word in it is followed by a laugh. TED is split at . ? ! and at
the parenthetical marks; a sentence laughs if "(Laughter)" follows it.

Per sentence, in bits per word:

| Feature | What | Group |
| --- | --- | --- |
| `s_mean`, `s_max`, `s_last` | in-context surprise: mean, peak, last word (the punch word) | surprise |
| `a_mean` | the sentence scored alone, no setup | resolved |
| `gain` | `a_mean - s_mean`: bits per word the setup explains | resolved |
| `fun_in` | `automat.reward.fun` (smoothed, noise-gated drops in surprise) summed over the sentence | resolved |
| `drop_after` | `s_max` minus mean surprise of the next 10 words: spike, then quick drop | leaky |
| `pos`, `n_words`, `q`, `ex`, `hist` | place in the set, length, ends in ? or !, share of the last 10 lines laughed at | baselines |

`drop_after` reads words spoken after the laugh began (comics say "yeah", "thank you" into a
laugh), so it can learn the laugh's own aftermath. It is reported but flagged.

Scoring: AUC of each feature alone; AUC after regressing out length and position; and
logistic regressions with 5-fold cross-validation that hold whole sets or talks out together.
Differences between nested models get a 95% interval from 1,000 bootstrap resamples of whole sets.
`standup4ai_clean` drops laugh lines whose laugh starts before their last two words, since the rest
of those lines was spoken into the laugh, where ASR is worse.

## Results

Cross-validated AUC:

| Model | Stand-up | Stand-up, clean | TED |
| --- | --- | --- | --- |
| baselines | 0.640 | 0.628 | 0.681 |
| + surprise | 0.652 | 0.645 | **0.745** |
| + surprise + resolved | 0.653 | 0.645 | 0.743 |
| + surprise + `drop_after` (leaky) | 0.653 | 0.646 | 0.745 |
| surprise + resolved, no baselines | 0.610 | 0.600 | 0.653 |

Nested differences, with 95% intervals over sets:

| Step | Stand-up | Stand-up, clean | TED |
| --- | --- | --- | --- |
| surprise over baselines | +0.012 [+0.007, +0.018] | +0.018 [+0.011, +0.024] | +0.063 [+0.040, +0.094] |
| resolved over surprise | +0.001 [-0.000, +0.002] | -0.000 [-0.001, +0.001] | -0.001 [-0.003, -0.000] |
| `drop_after` over surprise | +0.001 [-0.001, +0.002] | +0.001 [-0.001, +0.003] | +0.000 [-0.006, +0.007] |

Single features (AUC; 0.5 is chance, below 0.5 means the laugh lines score lower):

| Feature | Stand-up | after length, position | TED | after length, position |
| --- | --- | --- | --- | --- |
| `hist` | 0.603 | | 0.679 | |
| `n_words` | 0.605 | | 0.464 | |
| `s_mean` | 0.544 | 0.576 | 0.640 | 0.628 |
| `s_max` | 0.599 | 0.568 | 0.612 | 0.632 |
| `s_last` | 0.523 | 0.538 | 0.647 | 0.635 |
| `a_mean` | 0.465 | 0.560 | 0.597 | 0.582 |
| `gain` | 0.410 | 0.485 | 0.488 | 0.452 |
| `fun_in` | 0.516 | 0.434 | 0.511 | 0.542 |
| `drop_after` | 0.587 | 0.555 | 0.592 | 0.610 |

Surprise around laughs (word surprise as a z-score within each set, averaged over every laugh and
over every sentence end with no laugh):

- TED: the last word before "(Laughter)" sits at about +1.1, an ordinary sentence end at +0.35.
  The words after it fall back to baseline at the same rate for both, so the "quick drop" is just
  what follows any sentence end.
- Stand-up: the last word before a laugh is no more surprising than any sentence end (both about
  +0.35). What differs is the five words leading up to it (+0.09 to +0.15, against about -0.03
  before other sentence ends) and the word after it (spoken into the laugh).

Figures (in the project files, `automat-laughter/`): `profile_ted.png`, `profile_standup4ai.png`,
`features_*.png`.

## Reading it

- **Surprise is a real but modest laugh signal.** In TED, where laughs are rare and marked by
  people, the punch word stands out and surprise is worth +0.06 AUC over the baselines. In stand-up,
  where a third of sentences get a laugh and the labels come from an audio detector, it is worth
  about +0.015. Stand-up is joke-shaped almost everywhere, so "which sentence" is a harder question,
  and noisy labels cap any score.
- **Resolution, as measured here, adds nothing.** The setup does not explain laugh lines better than
  other lines; it explains them worse. A punchline is more surprising given its setup than it would
  be on its own. That is the incongruity half of incongruity-resolution, and it is the half a
  next-word model can see. The "makes sense in hindsight" half would need a backward look (does the
  punchline make the setup more predictable on a second read?), which a causal model does not give
  in one pass.
- **The spike-then-drop rule is not a joke detector.** Surprise falls after every sentence end;
  laughs do not fall faster. That matters for the keep rule: a drop in surprise marks a boundary,
  not a payoff.
- **Laughter breeds laughter.** The laugh-history cue beats any surprise number. A partner that
  tracks the room's state will predict the next laugh better than one that only reads the words.

## Limits

- One small model (0.6B, instruction-tuned, not a base model). Larger models are usually better
  calibrated readers of surprise; the GPU box can rerun this with Qwen3-8B in one command
  (`--model Qwen/Qwen3-8B`).
- Text only. Timing, pauses and delivery carry much of a laugh, and none of that is here.
- StandUp4AI labels are automatic, and its punctuation comes from Whisper, which may put sentence
  breaks at the pauses laughs cause.
- 120 of 319 stand-up sets and 80 TED talks, picked at random, to fit an hour of CPU.
- `fun_in` is almost always zero on sentences this short: its 4-word smoothing and noise band leave
  little to pay. It was not tuned, to avoid fitting it to the labels.

## Reproduce

```bash
uv pip install torch "transformers==4.51.0" accelerate
python scripts/laugh_surprise.py score --model /path/to/qwen3-0.6b --out runs/laugh \
    --standup ../data/seq-Standup4AI/dataset/en_us/emnlp+jahak/all --standup-n 120 \
    --ted ../data/TED-talks/data/transcripts.csv --ted-n 80
python scripts/laugh_surprise.py eval --out runs/laugh [same --standup ... --ted ... flags]
```
