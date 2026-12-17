# Memory across modalities and formats: what a kept token is worth

Run with:

    uv run python scripts/omni_memory.py ../data   # audio versus transcript (MiniCPM-o)
    uv run python scripts/kv_memory.py ../data     # cached state versus re-read text (Qwen3-8B)

Both use the two-session carry-over test from `docs/carryover.md`: part A of a story, memory under
a budget, then part B in a fresh context. Same 4 NFRD stories × 3 split points, scored on part
B's carried words (bits saved per word against no memory). Intervals are 95% bootstrap over the 12
tests.

## Audio versus transcript (2026-12-09)

MiniCPM-o's language model reads the memory, kept as audio or as text, then part B as text.
Every kept stretch covers the same seconds of part A, 10% of its length, either the latest
lines or random lines. "Near" means carried words in the first 200 words of part B; "far" is the
rest.

| Memory | Tokens | Carried | Near | Far | Per 100 tokens |
| --- | --- | --- | --- | --- | --- |
| Transcript, latest 10% | 148 | 0.83 | 1.37 | 0.50 | 0.56 |
| Audio, same seconds | 392 | 0.74 | 1.23 | 0.45 | 0.19 |
| Transcript, random 10% | 150 | 0.64 | 1.24 | 0.25 | 0.43 |
| Audio, same seconds | 388 | 0.60 | 1.07 | 0.27 | 0.15 |
| Latest transcript at the audio's token count | 388 | 1.49 | 2.23 | 0.87 | 0.39 |
| All of A, transcript | 1196 | 2.23 | 3.14 | 1.32 | 0.19 |
| All of A, audio | 3397 | 1.91 | 2.75 | 1.05 | 0.06 |

- **Same stretch:** audio is worth slightly less than its words, −0.09 [−0.19, 0.02], at 2.6 times
  the tokens. Per token, the transcript is worth about three times as much.
- **Equal cost:** plain next-token memory, meaning the latest transcript at the audio's token count,
  is worth twice the audio, a difference of 0.75 [0.55, 0.95].
- **Horizon:** the two formats pay off over the same horizon. The far-to-near ratio is 0.36 for
  both at 10%, and 0.42 (text) versus 0.38 (audio) for all of A.
- **What this leaves open:** part B is scored as words. Audio may carry what words can't (voice,
  timing, laughter), and that would only show when the target is audio too. The next measure is
  surprise on part B's audio.

A prompt-format bug: inside a chat turn, MiniCPM-o's language model found part B *harder* after
all of part A (4.8 to 5.6 bits per token on Pie Man). As plain text it found it easier (3.9 to
3.4), as any language model should. So memory and story are given as plain text.

## Cached state versus re-read text (2026-12-09)

Qwen3-8B, 10% budget. Each choice of spans is kept two ways. **Text** means the kept words are read
again in a fresh context. **State** means the key/value cache the model built for exactly those
tokens while reading all of A. This is how EM-LLM keeps an episode.

| Spans kept | Text | State | State − text |
| --- | --- | --- | --- |
| EM-LLM episodes, most surprising | 0.64 | 0.90 | +0.26 [+0.18, +0.34] |
| Random EM-LLM episodes | 0.76 | 0.75 | −0.02 [−0.14, +0.12] |
| Latest 10% | 0.81 | 0.64 | −0.17 [−0.27, −0.07] |
| All of A (check) | 2.22 | 2.22 | −0.01 [−0.04, +0.03] |

- **EM-LLM's surprising episodes pay off as cached state, not as text.** Kept as state, they're the
  best 10% memory tested anywhere so far (0.90). Read again as text, they're the worst. Short
  surprising fragments need the context they were read in, and the cache carries it.
- The earlier finding that surprise-chosen episodes are no better than random held for text
  memory. As state, choosing by surprise is clearly better than random (0.90 against 0.75).
- The latest lines are better as text. Read in a fresh context, they run straight on into part B.

## Next

- Score part B's audio as well as its words, to see what audio memory carries that words don't.
- Video: Tears of Steel (Blender Foundation, open film, 12 min, English subtitles; kept outside the
  repo in data/films). Get per-second video, audio and subtitle surprise. Then test episodes cut
  jointly against episodes cut by each modality's own surprise.
- Run the dreaming pass on cached-state memory, which is where surprise already pays.
