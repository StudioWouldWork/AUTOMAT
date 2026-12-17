# Episodes in a film: one cut for all senses, or one per sense?

Run with:

    uv run python scripts/film_surprise.py FILM OUT [--srt SUBS] [--seconds N]  # curves
    uv run python scripts/modality_cuts.py OUT [--memory]                        # cuts, memory
    uv run python scripts/film_memory_frames.py OUT --grouping joint             # kept frames

The author's question: in a film, are picture, sound and subtitles grouped into the same episodes,
or should each stream be bunched by its own surprise? And does that choice matter for memory?

## The streams

Every stream is put on the duplex loop's 1 s grid.

| Stream | What it is |
| --- | --- |
| `video` | MiniCPM-o watching the picture with no sound, one frame per second (log P(speak) / P(listen)) |
| `audio` | MiniCPM-o listening with no picture (the same readout) |
| `omni` | MiniCPM-o given the frame and the sound together, as from a live camera and microphone |
| `embed` | How far the vision tower's embedding of the frame moved from the last one (1 − cosine) |
| `text` | Bits of the subtitle words from Qwen3-8B, summed per second: plain next-token prediction |
| `shot` | ffmpeg's scene-change score (a control with no model) |
| `loud` | Change in loudness (a control with no model) |

Cuts on each stream use EM-LLM's rule: a cut where the value tops the mean + 1 sd of what came
before, at least 8 s apart. Groupings across streams use one stream per sense (embed for the
picture, audio, text):

- `joint`: EM-LLM cuts on the sum of the three z-scored curves (one grouping for everything);
- `union`: every stream's cuts, merged within 3 s;
- `vote`: only where at least two of the three cut within 2 s of each other.

Agreement between two cut sets is F1 with a 2 s tolerance, against a null that shifts one set
round the film by a random offset (1000 shifts; p is the share of shifts doing as well).

## Do the streams cut in the same places? (Tears of Steel, 734 s)

Tears of Steel (Blender Foundation, CC BY 3.0) with its English subtitles (334 words).

| Pair | F1 | Shifted null | p |
| --- | --- | --- | --- |
| embed · shot | 0.60 | 0.34 | 0.001 |
| omni · shot | 0.52 | 0.29 | 0.004 |
| omni · loud | 0.51 | 0.24 | 0.001 |
| omni · audio | 0.49 | 0.31 | 0.001 |
| omni · embed | 0.45 | 0.28 | 0.013 |
| omni · text | 0.35 | 0.20 | 0.037 |
| audio · loud | 0.52 | 0.30 | 0.001 |
| text · shot | 0.41 | 0.23 | 0.006 |
| embed · text | 0.38 | 0.23 | 0.018 |
| audio · embed | 0.44 | 0.37 | 0.16 |
| audio · text | 0.34 | 0.25 | 0.15 |
| video · anything | 0.04 to 0.22 | 0.15 to 0.22 | 0.44 or more |

- **The picture's surprise lives in embedding space, not in the duplex readout.** Watching
  silent video, MiniCPM-o is near certain it should keep listening (0.02 bits of entropy on
  average), so its `video` curve barely moves with the picture and its cuts match nothing. The
  vision tower's own embedding change tracks shot changes (F1 0.60), as it should. So "surprise
  per sense" for the picture has to be read as a prediction error in embedding space, which is
  where the author's "embedded space" point lands.
- **Sound alone cuts where it gets louder or quieter.** The `audio` cuts match the loudness
  control (0.52) and neither the picture (0.44 against 0.37 by chance) nor the dialogue.
- **Given both, the model cuts where everything else does.** The `omni` cuts are the only ones
  that match all the others: shots, embedding, sound, loudness and dialogue. Hearing and seeing
  together is not the sum of watching and listening: the picture moves the model only when sound
  comes with it.
- **The dialogue changes when the picture does.** Subtitle-surprise cuts land on shot changes
  (0.41) and embedding jumps (0.38). That is film editing: a cut often goes with a new speaker
  or a new line of talk.
- One short film, one tolerance, so read this as a pilot. A cut set with many cuts has a high
  chance F1 (`union` has 94 in 734 s), which is why each pair is compared with its own null.

## The same on a dialogue film (His Girl Friday, first 40 min)

His Girl Friday (1940, public domain in the US), first 2400 s, subtitles from Whisper
large-v3-turbo with word times (7,793 words).

The pattern mostly holds. Embedding cuts match shot changes (F1 0.51 against 0.20 by chance),
sound-alone cuts match loudness (0.42 against 0.28), and omni cuts match the embedding (0.35 /
0.21), shots (0.36 / 0.27), dialogue (0.38 / 0.31) and the sound-alone cuts (0.45 / 0.31). The
silent-picture readout now weakly follows shot changes (0.30 / 0.22) and still nothing else.
One difference: the dialogue's cuts no longer follow the picture (dialogue · shot 0.31 / 0.28),
because in this film the talk runs straight across cuts.

## Which grouping makes the best memory? (His Girl Friday)

The carry-over test on the film's dialogue: from the last 600 s of film, keep the subtitle words
of whole episodes up to 10% of the words, then read the next 180 s of dialogue in a fresh
context (Qwen3-8B). Nine splits, 180 s apart; bits saved per carried word against no memory,
95% bootstrap over splits. Each grouping's episodes are chosen in random order (3 draws) or by
its own surprise; `chunks` are fixed 20 s pieces.

| Memory | Saved per carried word |
| --- | --- |
| All 600 s of dialogue | 1.18 [0.96, 1.40] |
| Omni episodes, random | 0.59 [0.49, 0.69] |
| Latest 10% | 0.57 [0.43, 0.74] |
| Union of per-sense cuts, random | 0.56 [0.44, 0.68] |
| Sound episodes, random | 0.54 [0.47, 0.63] |
| Joint (summed z-scores), random | 0.53 [0.46, 0.60] |
| Dialogue episodes, random | 0.51 [0.40, 0.63] |
| Embedding episodes, random | 0.49 [0.41, 0.57] |
| Vote (two senses agree), random | 0.48 [0.38, 0.58] |
| Fixed 20 s chunks, random | 0.47 [0.39, 0.53] |

- **Cutting where the model sees and hears a change beats cutting by the clock**, a little:
  omni episodes +0.12 [0.01, 0.26] over 20 s chunks, and the union of per-sense cuts +0.10
  [0.01, 0.19]. No single sense's cuts, the summed curve or the vote clear chunks. Omni episodes
  are a bit shorter (about 16 s), which may account for part of it.
- **Joint or per sense makes little difference.** Omni against the summed curve is +0.06
  [−0.01, 0.15], against the union +0.02. The one grouping that is a sense's own model (omni)
  is the best, but the gaps are inside the noise of nine splits.
- **No grouping beats keeping the latest lines** (omni − latest +0.02 [−0.13, 0.17]), and
  ranking episodes by their own surprise is no better than random, as on the stories.

## Is a kept frame worth its tokens? (His Girl Friday)

MiniCPM-o's language model reads the memory, which can now hold frames (64 tokens each, the
middle frame of each kept omni episode). Same splits; gains per carried word against no memory.

| Memory | Tokens | Carried | Near (first 200 words) | Far | Per 100 tokens |
| --- | --- | --- | --- | --- | --- |
| Episode words | 286 | 0.68 | 1.30 | 0.33 | 0.24 |
| Episode words + one frame each | 670 | 0.74 | 1.36 | 0.39 | 0.11 |
| The frames alone | 381 | 0.26 | 0.49 | 0.13 | 0.07 |
| Every episode's frame (storyboard), no words | 2656 | 0.29 | 0.56 | 0.13 | 0.01 |
| More episode words, up to the tokens of words + frames | 560 | 0.74 | 1.47 | 0.33 | 0.13 |

- **A picture is worth about the words it costs, not a thousand.** Adding the frames helps
  (+0.06 [0.01, 0.11]), but spending those tokens on more dialogue helps just as much, with
  110 tokens to spare (0.00 [−0.07, 0.07]).
- **Frames alone carry real information about the talk to come** (+0.26 [0.20, 0.34]), about a
  third of what the words give, at under a third of the value per token.
- **Pictures saturate fast.** A frame from every episode (2656 tokens) is barely better than six
  of them. Presumably what the dialogue needs from the picture is who is in the room, and a
  few frames already say that.
- **Horizon:** frames add a little more to far words (0.39 vs 0.33) and extra words add more to
  near ones (1.47 vs 1.30), the hint of a longer horizon for pictures that the author guessed at,
  but small.

## Limits

One film per question, nine splits, one tolerance and one budget (10%). The memory is scored on
words only; a test that scores the next scene's picture or sound might rank the senses
differently. Subtitles for His Girl Friday are Whisper's, not a human standard.
