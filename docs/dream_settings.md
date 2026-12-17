# Dreaming that learns its memory settings

Instead of fixing the memory by hand, the robot dreams between sessions: it rebuilds its memory
from **everything heard so far** in the film (a feature film is far longer than the context, so
this is a long-context memory test) and chooses its own settings for the context it has. Same four
films, sessions and score as `docs/keep_policy.md` (bits saved per carried word on the next
session's dialogue, 24 film x session pairs).

Code: `scripts/film_dream.py`. Results per film in `<film>/dream.json` (every setting's score per
session and context size, the dreamer's picks, its final memories).

## The settings it learns

| Setting | Values |
| --- | --- |
| Episode size (EM-LLM min gap on the omni curve) | 4, 8, 16 s |
| Episodic share of the context (the rest is semantic) | 1, 2/3, 1/3, 0 |
| Merge threshold (V-JEPA cosine, film-centred) | 0.4, 0.6 |
| Nowak error threshold for semantic memories | on, off |

39 settings, at contexts of 300, 800 and 2000 tokens. **Episodic memories** are episodes' words,
ranked by the worth rule per token. **Semantic memories** are clusters of look-alike episodes in
V-JEPA space, each written as a gist: the cluster's lines that carry its recurring names and
words, up to 120 tokens. For example, from His Girl Friday at 800 tokens:

> Tell him if you'll reprieve Earl Williams, we'll support him for Senator. ... I wish you hadn't
> done that, Hildy. If we find we can't get along in a friendly fashion, we'll get married again.
> ... Look, Hildy, I only acted like any husband who didn't want to see his home broken up. I'm
> getting married, Walter, and I'm also getting as far away from the newspaper business as I can
> get.

Dreaming picks the setting for the next session from how each setting did on the sessions
already lived (a replay of the past, so nothing it picks has seen the future).

## How it follows the Lean theorems

| Theorem | In the dream |
| --- | --- |
| `keeping_a_memory_never_hurts_on_average` | An item is admitted only if its predicted, floor-subtracted worth is positive |
| `noisy_tv_pays_no_fun` | Items are worth only what beats another film's episodes; a setting is chosen on its gain above a noise floor (a memory of the same size from another film) |
| `memory_survives_below_threshold` / `memory_fades_above_threshold` (Nowak, section 9) | A semantic memory rewritten each night survives only while L x u < log A: A its worth per token over the average candidate's, u the share of its words the rewrite changed, L its length in 50-token units |
| `above_average_memory_grows` (replicator) | Memories compete for the context by worth per token, so above-average ones take the room |
| Duet for One recall gauge | The chosen setting's running mean saving on past sessions; recall nothing when it is not positive |

## Results

| | 300 tokens | 800 tokens | 2000 tokens |
| --- | --- | --- | --- |
| Noise floor (another film) | 0.09 | 0.12 | 0.13 |
| Latest lines | 0.43 [0.36, 0.51] | 0.70 [0.59, 0.82] | 0.85 [0.74, 0.97] |
| Hand setting (8 s episodes, all episodic) | 0.44 [0.37, 0.51] | 0.64 [0.56, 0.72] | 0.95 [0.82, 1.12] |
| Dreaming (learned per session) | 0.45 [0.38, 0.53] | 0.69 [0.60, 0.77] | 0.94 [0.80, 1.12] |
| Best fixed setting in hindsight | 0.49 (all semantic) | 0.72 (1/3 episodic, 16 s) | 0.98 (all episodic, 4 s) |

Mean over settings by episodic share:

| Episodic share | 300 | 800 | 2000 |
| --- | --- | --- | --- |
| 1 | 0.45 | 0.64 | **0.96** |
| 2/3 | 0.42 | 0.68 | 0.90 |
| 1/3 | 0.43 | **0.68** | 0.85 |
| 0 | **0.46** | 0.66 | 0.79 |

- **With a large context, memory of the whole film beats the latest lines** for the first time:
  0.95 against 0.85 at 2000 tokens (paired +0.09, 95% CI [-0.03, 0.24]: likely but not certain).
- **The right mix depends on the context, the way compression should**: with little room, gists
  of recurring scenes pay best; at 800 tokens a mix of episodes and gists; with plenty of room,
  raw episodes. Longer episodes help at 800 and 2000 tokens.
- **Dreaming learns some of this but not all.** It beats the hand setting at 800 tokens (+0.05,
  CI [-0.01, 0.12]) and ties it elsewhere; it gets about half of what the best fixed setting
  gets. Each film has only 5 to 8 sessions to learn from, and it starts from the hand setting.
  Learning across films (the robot's earlier nights) is the obvious next step.
- **Nowak's threshold rarely binds here.** 6,573 of 8,367 semantic memories survived a night;
  the gists hardly change from night to night (median drift 0), so on and off score the same.
  The threshold will matter once the rewrite is a real rewrite (a model summarizing the cluster
  in its own words), which drifts.

## Round 2: learning across films, rewritten gists, character stat sheets

`scripts/film_dream.py --grid v2` (16 s episodes, merge threshold 0.6, 23 settings) adds two
memory kinds; `scripts/dream_lifelong.py` pools both grids (59 settings) for the dreamers.

**Character stat sheets** (`Sheets` in `film_dream.py`), the author's Pokémon idea: a running record
per name, updated online after every episode without rereading anything (count, time span, who
the name is heard with, running mean arousal and valence of its episodes, latest line), pruned at
night (names heard fewer than 3 times drop out) and written most-heard first. His Girl Friday at
the end:

> Hildy: heard 85 times, minutes 2-89; with Walter 18, Bruce 18, Williams 10; scenes even; last:
> "Maybe you're right, Hildy."
> Williams: heard 67 times, minutes 3-86; with Earl 18, Hartwell 12, Sheriff 10; scenes even and
> settling; last: "I mean, Sheriff, this document is authentic, and Earl Williams has been
> reprieved."

(Two-word names split, "Earl" and "Williams", "San" and "Francisco": names are single
capitalized words for now.)

**Rewritten gists**: each night MiniCPM-o rewrites a cluster's notes from last night's notes and
the new members' lines (unchanged members, unchanged notes):

> Hildy, Walter, Duffy, and Bruce. Walter offers Hildy money/raise; Duffy warns of danger. Bruce
> arrives, invites lunch, easing tension. Walter dismisses Hildy's fears. Bruce confirms a $2,500
> certified check, promising to call Hildy. Walter's ambition clashes with Hildy's concerns.

Paired differences (same setting with and without the change, all film x session pairs):

| Change | 300 tokens | 800 tokens | 2000 tokens |
| --- | --- | --- | --- |
| Stat sheets get 1/4 of the context | +0.002 [-0.012, 0.016] | +0.007 [-0.012, 0.026] | **+0.041 [0.025, 0.057]** |
| Gists rewritten in the model's words instead of copied lines | -0.013 [-0.033, 0.007] | **-0.092 [-0.116, -0.070]** | **-0.161 [-0.186, -0.137]** |

| Memory | 300 | 800 | 2000 |
| --- | --- | --- | --- |
| Stat sheets only | 0.40 | 0.64 | 0.81 |
| Latest lines | 0.43 | 0.70 | 0.85 |
| Hand (episodes only) | 0.45 | 0.66 | 0.94 |

- **The stat sheets are a strong, cheap memory**: alone they do about as well as kept episodes at
  800 tokens (0.64 against 0.66), and next to episodes they add +0.04 at 2000 tokens. They are
  kept fresh online at no cost: nothing is reread. Part of what they buy is names, which are many
  of the carried words this score counts.
- **The model's own words cost bits**: rewritten gists lose to copied lines, more so the more
  room there is (-0.16 at 2000 tokens). What recurs in a film is its exact words (names, places,
  phrases), and a paraphrase drops them. A rewritten gist is better for a person to read and worse
  for prediction.
- **Nowak's threshold now sees real drift but still rarely bites**: when a rewritten gist changes,
  it changes a lot (median u = 0.63, against 0.21 for copied gists), but 97% of those still
  survive, because a cluster's advantage A sums its members' worth (median A 6.4, so log A ~1.9
  against L x u ~0.8). A stricter A (per member, not summed) is the next thing to try.

**Learning across films does not help** (pooled grids, 59 settings; the dreamer picks by mean
floor-subtracted saving on the nights it knows, with the recall gauge):

| Dreamer learns from | 300 | 800 | 2000 |
| --- | --- | --- | --- |
| This film's earlier sessions | 0.45 | 0.66 | 0.96 |
| The other films first, then this film's earlier sessions | 0.40 | 0.64 | 0.88 |
| The films in order | 0.43 | 0.66 | 0.92 |
| Best fixed in hindsight | 0.49 | 0.72 | 0.98 |
| Latest lines | 0.43 | 0.70 | 0.85 |

With more nights the dreamer settles on the pooled best settings (all gists with 4 s episodes at
300 tokens; 1/3 episodic with 16 s episodes at 800; all episodes with 4 s episodes at 2000), and
still scores below them on the film it has not seen. The differences between good settings are
small next to how much single sessions vary (His Girl Friday session 4 at 2000 tokens: 2.29 with
4 s episodes, 0.98 with 8 s), so what wins on other films does not transfer exactly. The robust
part is the coarse rule (gists when the context is small, episodes when it is large, sheets
alongside); fine-tuning settings per film is mostly fitting noise at this amount of data.
