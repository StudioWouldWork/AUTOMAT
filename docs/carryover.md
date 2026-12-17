# Step 2 memory, in the model: does what it kept lower surprise later?

Run with:

    uv run python scripts/carryover.py ../data   # the six ways of choosing memory
    uv run python scripts/dream.py ../data       # what each episode was worth, and a learned rule

## Design

This follows Anthropic's "components of agent memory" (2026-11-06). Memory there is what carries
over *between* sessions, and a note is a bet that a later session will rely on it. So each test
runs in two sessions with Qwen3-8B (8-bit). In session one the model reads part A of a story. In
session two a fresh context holds only the memory, then part B. A memory is worth the surprisal
it saves on part B against an empty note. The words it should help most are **carried** words:
content words of B that appeared in A but not in the previous 100 words of B. That averages 49
words per test.

Data: the four NFRD stories, each split at 1/3, 1/2 and 2/3 of its sentences, with part B capped at
600 words, so 12 tests. Memory budgets are 10% and 25% of part A's words. Full details are in
`automat.bench.carryover`.

## Six ways of choosing memory (2026-12-09)

Bits saved per carried word against no memory, with 95% bootstrap intervals over the 12 tests.
Keeping all of part A saves 2.22 [1.86, 2.64] bits per carried word, and 0.32 on other words.

| Memory | 10% of part A | 25% of part A |
| --- | --- | --- |
| Most recent words of A | 0.81 [0.51, 1.16] | 1.26 [0.93, 1.61] |
| Even chunks, most surprising kept | 0.78 [0.61, 0.96] | 1.22 [1.03, 1.47] |
| Model's own notes | 0.68 [0.46, 0.90] | 0.80 [0.55, 1.12] |
| EM-LLM episodes, random ones kept | 0.67 [0.44, 0.90] | 1.02 [0.75, 1.30] |
| EM-LLM episodes, most surprising kept | 0.64 [0.44, 0.82] | 1.08 [0.89, 1.30] |

- Keeping EM-LLM's most surprising episodes is no better than keeping random ones (difference
  −0.03 [−0.23, 0.17] at 10%). It is slightly worse than even chunks picked the same way, so on
  this measure surprise boundaries add nothing to what gets kept.
- The model's own notes are no better than random at 10%, and worse at 25%. The notes read well
  as gists. But this measure rewards the story's exact words coming back, and notes paraphrase,
  so it undercounts them.
- The last words of A are as good as anything. Recency is a strong baseline here.

## Dreaming: which episodes paid off, and can that be learned? (2026-12-09)

Each EM-LLM episode (45 to 103 per test) was tried alone as memory. Its value is the bits it saves
on carried words, per word kept.

- **There is a lot to learn.** Keeping the episodes that actually paid off (the oracle, 10% budget)
  saves 1.32 bits per carried word. That's more than twice random (0.59), and 60% of what the
  whole of part A gives, from a tenth of the words.
- **Single cues predict it weakly.** Spearman with episode value, averaged over the 12 tests:
  - recurring content words (what the story keeps coming back to): +0.19
  - peak surprisal: +0.15
  - capitalized names: +0.12
  - mean surprisal: +0.11
  - closeness to the end of A: +0.07
  - length: 0.00
- **A rule learned on the other three stories** (linear on those features, leave one story out)
  saves 0.72 on the held-out story, against 0.64 for EM-LLM's surprise choice and 0.59 for
  random. Over random that is +0.13 [−0.03, +0.30], so not yet reliable.

**What this means.** Which chunks the model keeps matters a lot, but surprise alone barely picks
the right ones. What pays off later is closer to what the story keeps returning to, together with
surprise. That fits the idea that chunks get grouped better once you learn which memories lower
surprise: the payoff signal exists and is large, but four stories are too few to learn it from
a handful of features.

## Next

- Learn the payoff from more material (podcasts and long-form transcripts, many splits each), and
  from richer signals than six features, such as the model's own embedding of each episode.
- Regroup instead of only choosing: merge episodes around recurring entities and test whether
  merged episodes pay off more per word.
- Score notes fairly with a meaning-level measure (a judge model, or surprisal of paraphrased
  questions about part B), since word surprisal favours verbatim memory.
- Audio: the same two-session test with MiniCPM-o, using its audio surprise to cut episodes.
