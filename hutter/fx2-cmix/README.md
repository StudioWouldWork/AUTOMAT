# Changes to fx2-cmix-transformer-v1 (GPL-3)

**License: GNU GPL v3, not MIT.** This folder holds changes to
[fx2-cmix-transformer-v1](https://github.com/astOwOlfo/fx2-cmix-transformer-v1), the code behind the
Hutter Prize record, at upstream commit `83f2603`. That code is GPL-3, so these changes are too.
`LICENSE` is upstream's, copied unchanged. All credit for the compressor goes to its authors; only
the diff here is ours.

| File | What it is |
| --- | --- |
| `ours-vs-upstream-83f2603-v2.diff` | The changes. Apply from the upstream root: `patch -p1 < ours-vs-upstream-83f2603-v2.diff`. The first hunk targets the makefile: upstream's makefile was copied to `makefile.asan` and the `-s` link flag dropped |
| `train/` | Scripts that build the extra input tables for the transformer and train them with the published network frozen. No trained weights are included |
| `work/` | The search scripts (`walk.py` has the four search rules: greedy, annealing, diffusion Monte Carlo, branching walk) and the FFT, recency and reordering experiments |
| `rt.py` | Round-trip runner: compress, decompress, compare, time and peak memory for one variant on one slice |
| `LICENSE` | GNU GPL v3, from upstream |

Every change is a compile switch: `PAYPRI`, `GUEST`, `CELL`, `CELLD`, `XSCTX`, `SCTX`, `RCTX`,
`CANONVOCAB`, and `TFCACHE` (set through the environment), plus the transformer's message inputs and
the FFT, recency and word-class contexts.

## What we measured: pruning hurt, messages to the network helped a little

All numbers are on a 10 MB slice of the preprocessed enwik9, every one an exact round trip. The
table is in `../results.txt`.

1. **Keep-or-drop pruning made the archive bigger every time**, by 18 to 7,888 bytes against
   871,338 unchanged. Paying slots by what they earned (`PAYPRI`) was flat (+15 bytes).
2. **`CANONVOCAB` is a measurement fix, not an improvement.** On a slice, the transformer's token
   table no longer matches the text, and fixing that saves 49,025 bytes (871,338 to 822,313). On the
   full file there is nothing to fix, so expect no gain there. On top of it, title and heading
   contexts (`XSCTX`) saved 203 bytes, and template and field contexts (`SCTX`) 96, which is noise
   at this scale.
3. **Building upstream with clang -O3 changes the preprocessed stream** (206 symbols, not the
   published 205), because of signed overflow in `phda9_preprocess.h` lines 237 and 269. Building
   with `-fwrapv` reproduces the published stream. This may help others reproduce the record.

`RCTX` and `TFCACHE` have no results.

4. **Messages into the transformer helped a little.** The record's network sees only the current
   article. We gave it four inputs that the context-mixing side already computes: the match model's
   expected byte, the match length, the kind of line, and a hash of the article title. On a 10 MB
   block, against 875,402 bytes for the published network, this gave 873,682 bytes (0.20%), and
   873,385 (0.23%) with the contexts found by search. Both passed an exact round trip in a fresh
   process. Feeding the network's confidence to the final mixer made things worse and was dropped.
   **No full-file figure yet.** A full enwik9 run of this build was in progress at the time of
   writing. Partial output has pointed in both directions, because the file is far from uniform
   (its last part compresses several times better than the rest). We quote no full-file size until
   the archive exists and decompresses exactly. On this machine the run was also over the contest's
   time limit.

We did not finish a full enwik9 run with any of these changes, so none of them is a claim about the
prize.
