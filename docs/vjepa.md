# Vibe-JEPA prototype 1: the picture's surprise in embedding space

Party-JEPA predicts in embedding space, not in pixels or tokens. This is its first piece, for one
viewer and the picture only: V-JEPA 2 (ViT-L, 256 px, `facebook/vjepa2-vitl-fpc64-256`) on the
four films of `docs/keep_policy.md`. The vibe proper (a second party whose reactions are read)
is step 5.

Code: `scripts/vjepa_surprise.py` (runs in its own environment, since V-JEPA 2 needs a newer
transformers than MiniCPM-o's pin; the command is in its docstring), `scripts/vjepa_cuts.py`,
and the V-JEPA parts of `scripts/keep_policy.py`. Output per film: `vjepa.npz` and
`vjepa_cuts.json` next to `curves.npz`. About 10 minutes per hour of film on the local GPU
(ffmpeg decoding is the bottleneck, not the model).

## The measure

For each second k, the encoder sees only the 3 s before it (12 frames at 4 fps). The predictor
fills in the embeddings of second k (2 tubelets), and **surprise is the L1 distance to what the
encoder makes of second k when it sees all 4 s**, layer-normed as in V-JEPA training. That is
prediction error, not change: a shot that goes on as expected scores low however much moves. For
comparison, `change` is 1 - cosine of consecutive seconds' V-JEPA embeddings, the same kind of
measure as the vision-tower change we used before (`embed`).

## Where it cuts (EM-LLM cuts, F1 within 2 s, mean over 4 films; null from circular shifts)

| Pair | F1 | chance | rho |
| --- | --- | --- | --- |
| V-JEPA error, shots | 0.63 | 0.29 | 0.53 |
| V-JEPA error, picture change (MiniCPM-o vision) | 0.59 | 0.28 | 0.55 |
| V-JEPA error, omni (MiniCPM-o seeing + hearing) | 0.41 | 0.31 | 0.19 |
| V-JEPA error, dialogue surprise | 0.30 | 0.33 | -0.05 |
| V-JEPA error, loudness | 0.34 | 0.29 | 0.01 |
| Picture change, omni | 0.36 | 0.27 | 0.18 |
| Shots, omni | 0.34 | 0.28 | 0.18 |

- V-JEPA's error finds the shots about as well as picture change does, and it matches the omni
  cuts a little better than any other picture stream (+0.10 over chance against +0.09 and +0.06).
- It has nothing to do with the dialogue: on these films the picture and the words surprise at
  different moments, as `docs/film_cuts.md` found with the older measures.

## In the keep policy

Two additions to `scripts/keep_policy.py` when `vjepa.npz` exists:

- **Features**: an episode's mean V-JEPA error and its **novelty** (1 - its largest cosine to any
  earlier episode, in V-JEPA space). They do not improve calibration (words r stays 0.41).
- **keep+diverse**: the same rule, but each candidate's worth is scaled by 1 - its largest cosine
  to the episodes already kept, so a second item from the same scene pays less (MMR-style).
- **Picture cover**, reported for every policy: for each second of the coming session, the
  largest cosine to a kept episode, averaged. How much of what is about to be seen the memory has
  already seen.

| Policy | 300 tokens | cover | 800 tokens | cover |
| --- | --- | --- | --- | --- |
| Latest lines | 0.43 [0.36, 0.51] | 0.287 | 0.70 [0.59, 0.82] | 0.374 |
| Random episodes | 0.41 [0.33, 0.50] | 0.269 | 0.69 [0.58, 0.81] | 0.362 |
| Keep (rule) | 0.46 [0.39, 0.54] | 0.235 | 0.62 [0.53, 0.71] | 0.305 |
| Keep + diverse | 0.47 [0.38, 0.56] | 0.239 | 0.67 [0.58, 0.76] | 0.318 |
| Oracle | 0.74 [0.64, 0.86] | 0.299 | 1.12 [0.95, 1.30] | 0.368 |

(Bits saved per carried word, 95% CI over 24 film x session pairs.)

- **Discounting redundancy in V-JEPA space helps where overlap was the problem**: at 800 tokens,
  keep+diverse beats the plain rule by +0.046 bits per word (paired 95% CI [0.00, 0.10]) and
  closes most of the gap to the latest lines. At 300 tokens there is little to overlap and it
  changes nothing (+0.007).
- **The rule's picks cover the coming picture worst.** Within a session, a policy's picture cover
  correlates with the bits it saves on the *dialogue* (r = 0.22 at 300 tokens, 0.24 at 800), and
  the oracle covers the picture as well as the latest lines do. The rule picks dense, surprising
  dialogue from scenes that are not coming back. What pays later is memory of the scenes that
  recur, which V-JEPA can see before the words do.
- Next for the prototype: use cover itself as a feature or target (predicting which scenes
  recur), and regroup episodes by V-JEPA neighbourhood for dreaming.
