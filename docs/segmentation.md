# Step 1: segmentation against human event boundaries

Does a surprise curve peak where people say one event ends and the next begins? This is the first
step of the reordered plan (segmentation, then memory, then laughter): the robot cuts its own
stream before it decides what to keep or what to share.

## Data

Nothing here goes in git. Everything lives in `../data` next to the repo
(`~/automat_research/data` on the GPU box).

| What | Source | License | Used for |
| --- | --- | --- | --- |
| Pieman audio, 450 s (15 s music, then the story) | Narratives, OpenNeuro `ds002345/stimuli/pieman_audio.wav` | non-commercial research | the clip |
| 205 people pressing a key at each event boundary in Pieman, two runs | Michelmann et al. 2021, Zenodo 5071942 (`SegmentationData (Figure1)/alldata_run{1,2}.mat`; the zip is 8 GB, so fetch just those files by HTTP range; run 2 is also in github `phoebsc/Naturalistic-Free-Recall-Dataset/segmentation`) | CC-BY 4.0 | the human boundaries |
| Pieman word times on the same 450 s clock | `rep_results.csv` in the same GitHub folder | | transcript times |
| Four stories (pieman, eyespy, oregontrail, baseball): audio, transcripts, TextGrids, 229 people's recalls | Naturalistic Free Recall, OSF `h2pkv` | CC0 | transcripts now; recall for step 3 |

Narratives itself has neither event boundaries nor recall. The NFRD copy of Pieman is a 489.8 s cut
whose TextGrid is misaligned in the opening music, so Pieman uses the Narratives audio and
Michelmann's word times, which share the boundary data's clock.

```bash
uv run python scripts/prepare_stories.py ~/automat_research/data
```

writes `derived/stories.jsonl` (the four stories in the common format, one line per sentence),
`derived/human/pieman.run1.json` and `run2.json` and
`derived/recalls.jsonl`.

## Human boundaries

`consensus_boundaries` follows the NFRD paper's method: pool each annotator's presses into 5 s
windows, keep windows where more people pressed than in 95% of shuffled windows, place each
boundary at the millisecond of peak agreement, and drop the weaker of two boundaries closer than
5 s. Run 1 (first listen) gives 24 boundaries, run 2 (second listen) 25. The `agreement` curve is
the share of annotators who pressed in each second.

## Scoring

`automat bench segmentation RUN --human derived/human/pieman.run2.json` scores every trace in a
run, on a 1 s grid inside the speech span only (15.0 to 430.9 s), so no curve gets credit for the
music ending:

- `rho`: Spearman correlation between the curve and the agreement curve, both smoothed over 3 s.
- `hit`: the share of human boundaries with one of the curve's K highest peaks (K = 25, at least
  5 s apart) within 3 s.

p-values come from 2000 circular shifts of the curve (at least 10 s), which keep its rhythm but
break its timing. These settings were fixed before any curve was scored.

## Baselines

`loudness`, `foote` (spectral novelty) and `pause` (the silence before each word). A speaker
pausing between events is the obvious cue; a surprise curve that only finds what `pause` finds
adds nothing.

## Limits

One story, 7 minutes, 25 boundaries. That is enough to see whether a curve is far from chance,
not to rank close ones. More stories with human boundaries are the next data to find (the
Michelmann LLM-segmentation paper also annotated "Monkey in the Middle" and "Tunnel Under the
World", which is in Narratives, but that data is on request).

## First result (2026-12-08, Pieman)

`hit` = share of human boundaries with one of the curve's peaks within 3 s; `partial` = correlation
with boundary agreement after taking out pause and loudness. p from 2000 circular shifts.

| Curve | Run 1 (first listen): hit | p | partial | p | Run 2 (second listen): hit | p | partial | p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MiniCPM-o audio, wants to talk (`speak`) | **0.61** | 0.008 | 0.20 | 0.021 | **0.64** | 0.008 | 0.31 | <0.001 |
| MiniCPM-o audio, surprise (`kl`) | 0.52 | 0.017 | 0.16 | 0.044 | 0.52 | 0.031 | 0.21 | 0.008 |
| Pause before word | 0.52 | <0.001 | (control) | | 0.56 | 0.003 | (control) | |
| Loudness | 0.35 | 0.45 | (control) | | 0.40 | 0.31 | (control) | |
| Foote spectral novelty | 0.30 | 0.69 | −0.09 | 0.82 | 0.24 | 0.93 | −0.11 | 0.90 |
| Qwen3-8B text surprisal | 0.48 | 0.056 | −0.19 | 1.0 | 0.28 | 0.85 | −0.22 | 1.0 |
| MiniCPM-o text surprisal | 0.39 | 0.30 | −0.18 | 1.0 | 0.24 | 0.97 | −0.22 | 1.0 |

(`entropy` matches `speak` almost exactly and is left out; `pause` and `loudness` get no partial
because they are the controls.)

What it says, with one story behind it:

- The audio model's urge to speak finds more human boundaries than pauses do, and still tracks
  boundary agreement once pauses and loudness are taken out. It is not just a silence detector.
- Raw Bayesian surprise (`kl`) is weaker but above chance.
- Per-second text surprisal does not mark boundaries. As scored here it mostly tracks whether
  someone is talking (silent seconds get the curve's floor), so it dips at boundaries. Testing
  text models fairly needs a word-level score (is the first word after a boundary more surprising
  than other words?), which is the next thing to add before calling the text result.
- Timing: the pause curve peaks about 1 s after people press (it is stamped at the word after the
  silence); the speak curve, stamped at the end of each 1 s unit, lines up with the presses.

## EM-LLM's rule (2026-12-08)

EM-LLM (Fountas et al., ICLR 2025) cuts an episode wherever a token's surprisal exceeds the mean
plus γ standard deviations of the tokens before it (γ = 1, window 4096, minimum 8 tokens apart,
as in its shipped configs, which leave the similarity refinement off). `automat bench
segmentation` now applies that rule to every curve in bits and scores the cuts directly: recall
and precision against the human boundaries within 3 s, F1 against circular shifts of the cuts.

| Curve, EM-LLM rule | cuts | First listen: recall / precision / F1 (p) | Second listen: recall / precision / F1 (p) |
| --- | --- | --- | --- |
| Qwen3-8B, per token | 82 | 0.83 / 0.27 / 0.41 (0.94) | 0.84 / 0.32 / 0.46 (0.83) |
| Qwen3-8B, per word | 61 | 0.61 / 0.26 / 0.37 (0.96) | 0.60 / 0.28 / 0.38 (0.97) |
| MiniCPM-o text, per word | 58 | 0.57 / 0.26 / 0.35 (0.98) | 0.56 / 0.28 / 0.37 (0.97) |
| MiniCPM-o audio, wants to talk | 27 | 0.39 / 0.33 / 0.36 (0.57) | 0.44 / 0.41 / 0.42 (0.29) |
| MiniCPM-o audio, surprise (KL) | 10 | 0.17 / 0.40 / 0.24 (0.44) | 0.16 / 0.40 / 0.23 (0.52) |

Cut for cut, EM-LLM's surprisal boundaries match people no better than the same number of cuts
placed at random, in text or audio. The text cuts score worse than shifted copies of themselves
(p near 1): token surprisal peaks inside sentences, not in the gaps where people mark a change.
Its high recall comes from cutting three times as often as people do. The EM-LLM paper reports
agreement with human boundaries using different measures (graph modularity and conductance over
attention keys); this test asks the plainer question of whether its cuts land where people's do.

## The model hears the story twice (2026-12-08)

People's boundaries tighten on a second listen: in Michelmann's data, leave-one-out agreement
rises from r = 0.25 to 0.30 and boundaries come about 0.1 s earlier. To ask whether the model's
boundaries change with familiarity in the same way, MiniCPM-o audio mode takes `repeat: 2`: the
story is played twice in one duplex session, with 2 s of silence between the passes, and only the
second pass is scored, on the story's own timeline. The context window stays open
(`sliding_window: "off"`), so the first pass is still in context during the second.

The second pass differs from the first in two ways: the model knows the story, and it has 450 s
more audio in context. To separate the two, the control (`preroll`) plays 450 s of a different
story (Baseball, from the NFRD set) before Pieman, so the context is as long but none of it is
familiar. Heard once with the window open, the curves are identical to the default run, because
the window never fills on a 450 s story.

| Curve | Heard once: rho / partial | After another story | Heard twice |
| --- | --- | --- | --- |
| Wants to talk vs first listen | 0.32 / 0.20 | 0.49 / 0.35 | 0.59 / 0.43 |
| Wants to talk vs second listen | 0.40 / 0.31 | 0.40 / 0.25 | 0.50 / 0.33 |
| Surprise (KL) vs first listen | 0.23 / 0.16 | 0.45 / 0.36 | 0.52 / 0.45 |
| Surprise (KL) vs second listen | 0.26 / 0.21 | 0.34 / 0.24 | 0.38 / 0.30 |

- Most of the gain on a second listen comes from having heard a story at all. A longer context
  alone raises the first-listen correlation of the "wants to talk" curve from 0.32 to 0.49.
- Familiarity adds about 0.10 more (0.49 to 0.59 against first listeners, 0.40 to 0.50 against
  second listeners). A block bootstrap (20 s blocks, 2000 resamples) puts that difference just
  above zero for "wants to talk" (one-sided p ≈ 0.025 against both runs) and not reliably above
  zero for KL (p 0.10 and 0.24). This is one story and one run, so it is a lead, not a finding.
- EM-LLM's rule applied to the second-pass "wants to talk" curve is the first version of that
  rule to beat chance: 23 cuts, F1 0.52 (p = 0.017) against first listeners and 0.58 (p < 0.001)
  against second listeners. After the other story it is 15 cuts, F1 0.42 (p = 0.06).
- Top-peak hits get worse on the second pass (0.61 to 0.43), while the whole-curve correlation gets
  better: the curve follows the story's structure more closely but its sharpest peaks spread out.
- The model does not get earlier. People's second-listen curve leads their first by a fraction of
  a second; the model's second-pass curve peaks at the same second as its first, or a second later.
- The model also wants to talk more overall on the second pass (mean log-odds −11.4 to −8.4 bits),
  and its curve tracks pauses more (rank correlation with the pause curve 0.27 to 0.44), though
  the partial correlation, which removes pause and loudness, still rises.

Next: the same test on more stories once their human boundaries are in hand, and a third pass
to see whether the change keeps growing.
