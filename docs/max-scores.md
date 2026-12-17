# How close can one open model get to the best possible score?

Written 2026-12-13. A plan, plus a first run that is ready to go. It replaces the "speedrun"
framing in [benchmarks.md](benchmarks.md) with a sharper aim.

**The aim.** Take the best open model that fits the 16 GB card and see how close it gets to the
**best possible score** on a list of standard benchmarks. "Best possible" is not always 100%: some
benchmarks have wrong answers in their key, so the ceiling is 100% minus that label noise. The
headline number for each benchmark is the **gap to ceiling**.

## The rules: what is fixed and what is free

Fixed, so the score means the same thing it means for everyone else:

- **The harness and scorer:** [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)
  0.4.13, or the benchmark's own official scorer when lm-eval doesn't have it.
- **The prompts and few-shot examples**, exactly as the task defines them.
- **The test items, and one submitted answer per item.** No second tries against the grader.
- **No looking at test labels or hidden tests**, and no tuning anything on the test split.

Free, because this is where AUTOMAT's ideas live:

- **Sampling:** temperature, how many samples, how long the model may think.
- **Verification:** run the code against the problem's *public* examples, run a math answer through
  Python, check an ARC program on the task's demonstration pairs.
- **The trust gate and keep-what-pays** (the mixer, [mixer.md](mixer.md)): weigh each sampler or
  model by the checked bits it has earned, and drop the ones that don't pay.
- **Routing** (the swarm design, PR 24): send each question to whichever model the gate trusts for
  that kind of question. Reported separately from the single-model score.

Every result is reported twice: **the fixed harness alone** (the number anyone can compare with)
and **with the surround** (what our ideas add), with cost per question and GPU joules for both.

Anything around the model is tuned only on dev data (GSM8K train, older LiveCodeBench problems,
ARC-AGI-2 training tasks), then frozen, then the test split is scored once. PR 24's rule applies:
keep a private twin of each benchmark, and if the public score rises while the private one
doesn't, don't report that release.

## The model

Candidates that fit 16 GB, with the vendors' own numbers (each vendor uses its own harness, so
these are not comparable; that's what our qualifier is for). Source:
[ThreatFrontier, December 2026](https://threatfrontier.com/articles/best-local-llm-16gb-vram-rtx-5060-ti-mac-mini-m4).

| Model | Size on the card | Vendor-reported |
| --- | --- | --- |
| gpt-oss-20b | 12.8 GB (MXFP4) | SWE-bench Verified 60.7% |
| Gemma 4 26B A4B | 14.2 GB (4-bit QAT) | LiveCodeBench v6 77.1 |
| Devstral Small 2 24B | 14.3 GB (Q4_K_M) | SWE-bench Verified 68.0% |
| Qwen3.5-9B | 5.7 GB (Q4_K_M) | tau2-bench 79.1 |

**First run uses gpt-oss-20b**: Apache 2.0, runs in Ollama with no extra work, and leaves room for
four parallel requests. Then a **qualifier**: every candidate on 100 dev questions per benchmark,
fixed harness only. The best overall becomes "the model"; the per-benchmark winners feed the
routing variant.

## The benchmarks

Picked because answers can be checked by a machine (math, code, grids) or because new questions
keep arriving after the models' training cutoffs. Times are for the local GPU and are my estimates
until the first run.

| Benchmark | Ceiling | Checkable? | Contamination | Time |
| --- | --- | --- | --- | --- |
| **GSM8K-Platinum** (1,209 grade-school maths problems) | **100%**: the [Platinum](https://arxiv.org/abs/2502.03461) cleanup removed or fixed the bad items (about 5 to 9% of the original) | Yes, numeric answer | High: the original GSM8K is old. This is the warm-up, not the headline | 1 to 3 hours |
| **AIME 2026** (30 problems, February 2026) | 100% | Yes, integer answer | Low for models with earlier cutoffs | Under an hour, but 30 items is noisy: report several seeds and intervals |
| **MATH-500** | Near 100% (a few disputed answers) | Yes | Medium | 2 to 4 hours |
| **LiveCodeBench** (problems released after the model's cutoff) | Near 100%; weak hidden tests let a few wrong programs pass, which flatters scores slightly | Yes: run against public examples before submitting | Low, if the date window starts after the cutoff | Hours, depending on the window |
| **ARC-AGI-2** public evaluation | 100% (every task was solved by people) | Yes: a candidate program can be checked on the task's demonstration pairs | Medium: the public set is public. The semi-private set needs a Kaggle entry | A day |
| **GPQA Diamond** (198 science questions) | About **92%**: Epoch estimates roughly 8% are invalid ([Epoch](https://epoch.ai/gradient-updates/gpqa-diamond-whats-left)) | No: voting only | Medium | 1 to 2 hours |
| **MMLU-Redux** | Near 100%: the corrected MMLU. Plain MMLU has about **6.5%** errors, and 57% of its virology questions are wrong ([Gema et al.](https://arxiv.org/abs/2406.04127)) | No: voting only | High | A few hours |
| **LiveBench** | Near 100% | Yes, objective answers | The public v1 set is frozen and now old. The current 2.0 sets are private, so scoring them means asking the LiveBench team | Depends on their process |
| **SWE-bench Verified** (coding agents, later phase) | **Below 100%, unknown.** OpenAI stopped reporting it in February 2026: in 138 tasks its models kept failing, 59% had broken or overly strict tests, and models could recite some fixes ([OpenAI](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/)). Report SWE-bench Pro next to it | Yes, by tests | High | Days |

## Budget

The local GPU costs only electricity, so every run here starts there. Renting is for when the card
is the bottleneck: on vast.ai, interruptible RTX 4090s started around $0.27 an hour in November
2026 ([markaicode](https://markaicode.com/pricing/vast-ai-pricing/)). **Nothing gets rented without a
budget the author approves.** A proposed first cap is $50, which buys well over 100 hours of a 4090.

## The first run (ready, $0)

gpt-oss-20b on GSM8K-Platinum, on the local GPU, in three arms. Each prints its gap to the 100%
ceiling, and `gap.md` lists the questions missed and the GPU energy for each arm.

| Arm | What runs | Our ideas used |
| --- | --- | --- |
| 1. Fixed harness | lm-eval's own `gsm8k_platinum_cot_zeroshot`, one greedy answer | None. The number anyone can compare with |
| 2. Majority of 8 | Same prompt and scorer, 8 samples, majority vote | Sampling only |
| 3. **Trust gate** | Same prompt and scorer. The gate checks answers, keeps what pays and stops early | The gate, keep-or-drop, and memory learned on dev data |
| 3b. Gate + self-memory (optional) | Arm 3, plus memory of its own past answers on the test run | All of the above, plus test-time memory. Reported separately |

```bash
OLLAMA_NUM_PARALLEL=4 ollama serve            # in one terminal
bash configs/maxscore/first_run.sh            # in another, from the repo root: 200 questions
bash configs/maxscore/first_run.sh all        # all 1,209, once the 200 look right
```

- `configs/maxscore/tasks/gsm8k-platinum-cot-zeroshot-maj.yaml` is lm-eval's own
  `gsm8k_platinum_cot_zeroshot` with only `repeats: 8`, sampling and a majority-vote filter
  added. The prompt, target, scorer and dataset were checked to be identical to the official file.
- `src/automat/maxscore/gate.py` copies lm-eval's prompt, answer extractor and exact-match scorer.
  They were checked against lm-eval 0.4.13 on test strings and agree on all of them.
- `scripts/maxscore_gap.py` reads all the arms and writes `gap.md` into the run folder.
- lm-eval runs through `uvx` in its own environment, so it doesn't touch the repo's `uv.lock`.
- My guess for 200 questions is one to three hours for all three arms. Each arm raises the
  generation limit to 4,096 tokens, because gpt-oss thinks before answering and lm-eval's default
  of 256 would cut it off. That is a budget change, not a prompt change.

The missed questions are the interesting part. On a 100% ceiling, each one is either the model's
mistake or a label the Platinum cleanup missed, and reading them tells us which.

### What the trust gate does (arm 3)

1. **It checks answers.** Besides the official prompt, it asks the model for a Python `solve()` and
   runs it in a separate process. The program's answer is **never submitted**. It counts as
   evidence for or against the official-prompt answers, so the scored answer always comes from the
   fixed prompt.
2. **It learns whom to trust, on dev data only.** On 100 GSM8K *train* questions, where using the
   labels is allowed, the mixer (`automat.mixer`) learns how often an official-prompt sample is
   right and how often the program check is right. Keep-or-drop decides whether the check pays for
   its extra call. Then the gate is **frozen**: no test label ever reaches it, and the code refuses
   to learn from labels once frozen.
3. **It keeps what pays, per question.** It draws two samples at a time and stops as soon as it is
   97% sure. Easy questions cost 3 calls (two samples and the check, if dev kept it); hard ones get up to 8 samples.
   That should cut calls and joules against arm 2, which always spends 8.

### What memory can and can't do inside a benchmark

Memory is allowed to carry **what was learned honestly**, never the answers.

- **Allowed, in the main arm: memory from dev data.** The gate's trust (how often each kind of
  answer is right) is learned with labels on GSM8K *train*, then frozen. This is ordinary training
  data, the same as a model's own training.
- **Allowed, as a separate arm: memory of its own work on the test.** With `--self-memory`, after
  a question the gate is at least 99% sure about, it updates its trust using its *own* answer.
  It never sees a label, a score or a hidden test. This can help the gate calibrate to the
  benchmark's style. It also makes question order matter, so it runs in at least two orders and
  is reported apart from arm 3.
- **Never: anything from the grader.** No test labels, no right-or-wrong feedback, no hidden
  tests and no answers found online. Any of those would leak the answers, and the score would
  stop meaning anything.

On GSM8K the questions don't depend on each other, so **memory can't add much here**: at best it
calibrates trust. Memory matters where tasks build on each other, which is what CL-Bench measures
([benchmarks.md](benchmarks.md)). That's where "infinite memory" gets its real test.

### What isn't in this run, and why

- **KV-cache eviction (PR 22).** Ollama manages its own cache, and the eviction code runs in our
  PyTorch runtime (tested on Qwen3-0.6B). GSM8K answers are a few hundred tokens, so there is
  nothing to evict. It matters for long thinking: the AIME arm will run gpt-oss in our own runtime
  with a capped cache, ledger eviction against recency, at the same cache size.
- **Talking to another model.** Routing between models (PR 24) comes after the qualifier, as its
  own reported variant.

## Later: the coding harness

Once the single-model numbers are in, the coding-agent phase compares **Pi with the AUTOMAT
package** ([harness-plan.md](harness-plan.md), PR 19) against **plain Pi**, with the same open model,
on SWE-bench Verified and SWE-bench Pro, with mini-swe-agent as a third, standard reference point.
Same model, same budget per task. The only thing that changes is the harness. This is not for
now.

## Order

1. First run (above). Read the misses.
2. The qualifier: four models × 100 dev questions × each benchmark, fixed harness only.
3. The surround, tuned on dev only: sampling, verification, trust gate, routing.
4. Score every test split once, with and without the surround, and with intervals.
5. The coding-harness phase.
6. Publish everything together: configs, run folders, misses, and the benchmarks where the
   surround didn't help.
