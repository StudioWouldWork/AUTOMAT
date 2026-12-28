# A Hutter Prize test

Published as part of the public record of this project. This is not a prize entry: the current
enwik9 record (100,424,672 bytes, July 2026) is far below what this compressor reaches, and the
prize needs at least a 1% improvement on the record. The code and measured results are here so
anyone can rerun them.

The question: is autocomplete worth entering in the Hutter Prize later? Autocomplete is still a
plan, not code, so this tests the smallest piece of it that a compressor can hold: the
keep-or-drop law ("keep a memory only if it pays more than its upkeep",
`rule_beats_context_iff` in the Lean files), built into a standard context mixer and switched on
and off.

## The rules (checked 2026-12-12)

From [prize.hutter1.net](http://prize.hutter1.net/) and its [rules page](https://www.hutter1.net/prize/hrules.htm):

- Compress **enwik9** (the first 10^9 bytes of an English Wikipedia dump).
- Score = size of the decompressor (executable or zipped source) + size of the archive.
- Each program must run in under **70,000 / T hours**, where T is the machine's Geekbench 5
  single-core score (about 50 hours at T = 1400), with **under 10 GB RAM**, under 100 GB of
  temporary disk, and **no GPU**.
- A new entry must beat the record by **at least 1%**. Prize = 500,000 € × (1 − S/L).
- Record on the prize page: **100,424,672 bytes** (Vladimir Ivanov, 24 July 2026), so an entry
  needs under about **99.4 MB**. The previous step was Ibrahim Marcouch's cmix-lex
  (109,671,639 bytes, June 2026). The prize page does not say awards are paused.

## What the harness enforces

[`harness.py`](harness.py) runs any compressor and decompressor (standard library only, Linux or
Mac) and checks:

| Rule | How it is checked |
| --- | --- |
| One core | pinned to one CPU on Linux; CPU time must not exceed wall time |
| Under 10 GB RAM | address-space limit on Linux; peak RSS checked on both |
| Under 50 hours | the budget prorated to the slice: 70,000/T h × bytes / 10^9, each direction |
| Lossless | SHA-1 of the restored file must match |
| Score | archive + zipped decompressor source |

Prorating the time limit linearly is an assumption. It is fair for context mixers, which run at
a near-constant speed per byte, and every report states it.

## The compressor

[`ac.c`](ac.c), about 450 lines of C, written from scratch in the PAQ design: seven predictors
(the previous 0, 1, 2, 3, 4 and 6 bytes, the current word) and a long-match finder each guess the
next bit; two mixers learn how much to trust each; two small correction stages finish the
probability; an arithmetic coder turns it into bits. Two switches:

- `-s` **memory law.** When two contexts want the same table slot, the one that has paid more
  keeps it, and every defence costs it one unit of upkeep. Off: the newcomer evicts a slot chosen
  by its hash.
- `-k` **model law.** A predictor whose leave-one-out saving falls under an upkeep (0.002 bits per
  byte) is dropped and retried later.

Both off is the plain context mixer.

## Results on enwik8 (100 MB)

Cloud box, Intel Xeon at 2.3 GHz, one core. Time budget at T = 1400: 5.0 hours per direction.
All runs passed every check.

| Compressor | Total bytes | bits/byte | Compress | Decompress | Peak RAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| autocomplete-cm, both laws on, 3.3 GB of tables | 20,455,945 | 1.636 | 147 s | 155 s | 3.16 GB |
| autocomplete-cm, both laws on | 20,935,621 | 1.674 | 157 s | 161 s | 0.86 GB |
| autocomplete-cm, model law off | 20,936,768 | 1.675 | 139 s | 141 s | 0.86 GB |
| autocomplete-cm, memory law off | 21,147,531 | 1.691 | 158 s | 161 s | 0.86 GB |
| autocomplete-cm, both laws off | 21,151,863 | 1.692 | 139 s | 146 s | 0.86 GB |
| tight RAM, both laws on | 23,148,861 | 1.851 | 124 s | 130 s | 0.15 GB |
| tight RAM, both laws off | 23,577,977 | 1.886 | 115 s | 119 s | 0.15 GB |
| xz -9e | 24,831,648 | 1.986 | 127 s | 2 s | 0.66 GB |
| zstd --ultra -22 --long=27 | 25,333,645 | 2.027 | 123 s | 0 s | 0.73 GB |
| bzip2 -9 | 29,008,758 | 2.321 | 6 s | 4 s | 0.01 GB |
| gzip -9 | 36,445,248 | 2.916 | 6 s | 1 s | 0.01 GB |

System tools are scored with a decompressor size of 0, which flatters them slightly.
Published references on enwik8 ([Large Text Compression Benchmark](http://mattmahoney.net/dc/text.html)):
cmix v21 14,623,723; nncp v3.2 14,915,298; paq8px 15,849,084; zpaq 17,855,729.

**What the law did:**

- **Memory law: 1.0% smaller with 0.9 GB of tables, 1.8% smaller with 0.15 GB.** It pays more
  when memory is scarcer, which is what the theory says: keep-or-drop matters when upkeep binds.
  It costs no time. Honest caveat: keeping the slot that has been used more is already standard
  in PAQ-family compressors, so this confirms the law in a known form rather than finding
  something new.
- **Model law: nothing.** It dropped no predictor in any run, saved 0.005%, and cost 13% more time
  for its bookkeeping. The mixer's weights already turn a useless predictor down, so a hard drop
  adds nothing here. It might matter with hundreds of predictors (as in cmix), where skipping the
  useless ones saves real time.

## Measured on enwik9

These are the measured, round-trip-checked totals (decompressor plus archive), also in the paper's
table. ac is the `ac.c` in this folder; ac3 and ac4 are its later versions, described in the paper.

| | enwik9 bytes |
| --- | --- |
| ac (this folder's `ac.c`, 3.3 GB of tables) | **171,359,839** |
| ac3 | **152,150,023**, about 52% above the record |
| ac4 | Not measured: the run was stopped at 55% of the file. Measured on enwik8 only (18,240,766) |
| ac5 | **149,693,011**, the best measured result (archive 149,678,287 plus zipped source 14,724; 26.3 h to compress, 26.4 h to decompress, 8.98 GB peak) |
| Record (July 2026) | 100,424,672 |
| Needed to win | under 99.4 MB |

### The files

| File | What it is |
| --- | --- |
| `ac.c` | The first compressor (ac): build with `cc -O2 -ffp-contract=off -o ac ac.c -lm` |
| `ac3.c` | ac3, the 152 MB result: same build line. Run with `-m 23` for enwik9 |
| `ac2.c` | The working source that ac3 and ac4 grew from. Its later features (cross-stream pools `XS`, the LSTM, fused inputs) are compile switches, and with them off it gives the same output as `ac3.c`. The earlier ac2 behind the 19,181,035-byte enwik8 row was not kept separately |
| `ac4.c` | `ac2.c` with the ac4 switches set at the top. Build with `-mavx2 -mfma` added; it needs a CPU with AVX2 |
| `ac5.c` | ac5: ac4 plus a tree of repeats and stream types that the learner forms itself. Build like ac4, adding `-DTREE -DLSTYPE -DLRATE=8.f`; run with `-m 22`. About 49% above the record |
| `lstm.h` | The online LSTM that ac4 uses, written from scratch after Byron Knoll's lstm-compress and cmix LSTM |
| `prep.py` | The reversible transforms that were tried and failed (article reordering, keep-what-pays dictionary) |
| `harness.py`, `run_local.sh` | Prize-limit checks and the run script |
| `results.txt` | Every measured total, including the baselines and the fx2-cmix variants |
| `fx2-cmix/` | Changes to the record holder's code, **GPL-3**: see its README. None of them helped |

Compress and decompress on the same machine and the same binary. The models use floating point,
and ac4's LSTM relies on a fixed order of AVX2 operations.

## The estimate made before the run

| | Estimate |
| --- | --- |
| autocomplete-cm on enwik9 | about **150 to 165 MB** (the measured 171.4 MB came out worse than this) |
| Record | 100.4 MB |
| Needed to win | under 99.4 MB |
| Time used | about 30 minutes of the 50 hours |

How: on the benchmark page, strong compressors' enwik9 sizes are 7.2 to 8.0 times their enwik8
sizes (cmix 7.4, nncp 7.1, paq8px 7.9, zpaq 8.0). Ours with 3.3 GB of tables (20.46 MB on enwik8) is
assumed to land in that range. The learning curve inside enwik8 is nearly flat (about 2.1 MB per
10 MB throughout), so there is no sign that it would catch up with more data. This is an
estimate; running the real file is one command (below).

**Verdict: not worth entering now.** The gap is about 50 to 65%. Most of it is the gap between
this small mixer and cmix (ours is 40% bigger on enwik8), which is years of hand-built predictors
plus neural models using most of the 50 hours. The law gives about 1%, which happens to be the prize's minimum step, but only on
top of a compressor that is already at the record. The honest route, if ever: add the law to an
open record holder's code (cmix and its forks are open source) and measure whether it still buys
1% there. One real lever is time: this uses under 1% of the time budget.

## Run it on your machine

```bash
bash hutter/run_local.sh enwik8         # about 10 minutes in all
bash hutter/run_local.sh enwik9 24      # the real file, 3.3 GB of tables; about 1 hour each way
GEEKBENCH=2300 bash hutter/run_local.sh enwik8   # with your Geekbench 5 single-core score
```

Close CPU-heavy jobs first; a GPU job running at the same time is fine. Results go to
`hutter/results/`. Compress and decompress on the same machine: the model uses floating point, so
an archive made on one CPU family may not decode on another, which an entry would have to fix
(integer arithmetic, as PAQ uses).
