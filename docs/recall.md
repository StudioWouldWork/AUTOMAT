# Step 2: do the model's boundaries predict what people remember?

Run with:

    uv run automat bench surprise --config configs/recall.nfrd.yaml
    uv run automat bench recall <run folder> --stories ../data/derived/stories.jsonl \
        --recalls ../data/derived/recalls.jsonl \
        --human ../data/derived/human/pieman.run1.json ../data/derived/human/pieman.run2.json

## Data

The Narrative Free Recall Dataset (Raccah, Chen, Poeppel and Vo; OSF h2pkv) has four spoken stories
(Pie Man, Eye Spy, Oregon Trail, Baseball) and 458 typed free recalls, 113 to 116 per story.
`scripts/prepare_stories.py` writes them to `derived/recalls.jsonl` (an earlier copy held only 244
because the OSF download was incomplete). Only Pie Man has human event boundaries (Michelmann et
al. 2021); the other three are scored on the curves alone.

## Method

`automat.bench.recall` has the details. In short:

1. **Which sentences did each person recall?** Story sentences and recall sentences are embedded
   with Qwen3-Embedding-0.6B. A story sentence counts as recalled when some sentence of the recall
   is closer to it than the 95th percentile of its best match against recalls of the *other*
   stories. Each sentence gets its own threshold, so generic sentences don't count as recalled
   just for looking like something. Split-half reliability of the per-sentence recall rate is
   0.98 to 0.99 in every story.
2. **`boundary`**: are sentences that open on a high curve value recalled by more people? This is
   a rank correlation, controlling for sentence length, position, and the pause and loudness
   curves.
3. **`break`**: do memories come apart where the curve peaks? Co-recall of two neighbouring
   sentences is the correlation across people of recalling one and recalling the other. A real
   episode edge should lower it. The score controls for the same things plus the two sentences'
   own similarity.
4. **Cut sets** (EM-LLM's cuts, the human consensus boundaries) are scored as mean co-recall
   within episodes minus across cuts.

All p-values come from circular shifts in sentence order. Pooled scores average the four
stories.

## First result (2026-12-08)

The first run left out the neighbour-similarity control. In that run, the "wants to talk" curve
predicted where memories break, pooled over the four stories (0.11, p < 0.001), and it held after
removing pause and loudness (0.08, p = 0.02). That turned out to be mostly an artefact.
Neighbouring sentences that say similar things get matched by the same recall sentence, and
boundaries change the subject. Once the two sentences' similarity is taken out:

| Curve | break, pooled over 4 stories (p) | boundary, pooled (p) |
| --- | --- | --- |
| MiniCPM-o audio, wants to talk | 0.05 (0.12) | −0.06 (0.95) |
| MiniCPM-o audio, surprise (KL) | 0.00 (0.46) | −0.06 (0.92) |
| Qwen3-8B text surprisal | 0.02 (0.38) | −0.07 (0.96) |
| Pause | 0.07 (0.10) | −0.03 (0.77) |
| Loudness | 0.02 (0.43) | 0.02 (0.26) |

On Pie Man, people's own boundaries split memories only weakly by this measure. Second-listen
boundaries: residual co-recall 0.020 within episodes vs −0.041 across, p = 0.048. First-listen
boundaries: p = 0.10. EM-LLM's cuts don't split memories in any story, with one exception: the
"wants to talk" cuts on Oregon Trail (p = 0.048), which is one test among twelve.

**What this means.** No curve, the model's or people's, predicts which sentences get remembered
better. And this recall measure can barely see people's own event structure. So the test is too
weak to decide the question, rather than a clean no for the model. Sentence-by-embedding matching
is coarse: a recall sentence like "he wrote the story and it went viral" covers several story
sentences at once.

## Round two: a judge model and recall order (2026-12-09)

`--judge` replaces the embedding match with Qwen3-8B (8-bit). The model reads each recall once and
then, sentence by sentence, gives the log-odds of "yes" to "does the retelling include this part of
the story?". A sentence counts as recalled above even odds. On one Pie Man recall I labelled by
hand, this separated mentioned from unmentioned sentences with AUC 0.91, against 74% accuracy for
the embedding match. The judge is stricter: 13 to 30% of sentences recalled per person, against
42 to 60% before. Split-half reliability is 0.94 to 0.97. The judge runs at batch size 1, because
LLM.int8 makes rows in one batch change each other's scores. All four stories take about 1.5 hours
on the local GPU.

A third score, `resume`, uses recall order. When people jump in their retelling (anything other
than going on to the next sentence), do they land on sentences where the curve is high? The order
comes from each recall sentence's best embedding match.

| Curve | boundary, pooled (p) | break, pooled (p) | resume, pooled (p) |
| --- | --- | --- | --- |
| MiniCPM-o audio, wants to talk | 0.01 (0.48) | 0.05 (0.13) | 0.08 (0.04) |
| MiniCPM-o audio, surprise (KL) | −0.02 (0.69) | 0.01 (0.43) | 0.08 (0.04) |
| Qwen3-8B text surprisal | −0.12 (0.99) | −0.04 (0.81) | 0.03 (0.29) |
| Pause | −0.01 (0.55) | 0.04 (0.16) | 0.08 (0.06) |
| Loudness | −0.05 (0.84) | −0.05 (0.84) | −0.05 (0.81) |
| People, Pie Man first listen | 0.19 (0.049) | 0.03 (0.40) | −0.10 (0.79) |
| People, Pie Man second listen | 0.15 (0.14) | −0.02 (0.50) | 0.06 (0.35) |

- With the judge, the classic boundary effect shows up weakly for people's own boundaries:
  sentences at first-listen boundaries are recalled by more listeners (0.19, p = 0.049). No
  model curve shows it, and per-second text surprisal points the other way.
- Neither people's nor the model's boundaries split co-recall once neighbour similarity is
  removed. So that measure is dropped as a test.
- Both MiniCPM-o audio curves predict where people land when they jump in recall (0.08,
  p = 0.04 each, beyond pause and loudness). Most of that comes from Baseball. Pauses alone come
  close (p = 0.06), and three scores times seven curves is a lot of tests. Treat it as a hint.
- EM-LLM's cuts and people's consensus cuts split nothing here.

**What this means.** Sentence-level free recall from four stories is too blunt to say whether the
model's events are the units people remember. Even people's own boundaries only just register.
The firmer evidence from steps 1 and 2 is the segmentation result: the "wants to talk" curve
matches where people mark boundaries, and more so on a second listen. The memory question in the
Spec, whether keeping an episode helps the model predict what comes later, is better tested
directly in the model (step 3, memory with versus without) than through human recall.

## Next

- Step 3 in the model itself: cut a story into episodes at the model's boundaries, keep them in
  memory or not, and measure whether keeping them lowers surprise later in the story (callbacks).
- Get human boundaries for the other three stories (or use NFRD's own HMM events) so that each
  story has a reference that the measure must recover first.
