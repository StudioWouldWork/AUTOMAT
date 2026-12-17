# Plan: an open-source coding harness built on the AUTOMAT laws

**Status:** plan only, 2026-12-12. Nothing here is built yet.

## The short version

- **Extend [Pi](https://pi.dev) (MIT), don't fork it.** Ship the AUTOMAT rules as one Pi package.
  Pi is the smallest popular harness, and its extension hooks reach every point the rules need:
  the context sent to the model, every tool call, every turn's end, and the model provider.
- **Keep [mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent) (MIT) as the baseline.**
  PR 12 already names it as the plain loop for the same-model ablation.
- **OpenCode is the runner-up.** Bigger community and a client/server design, but its plugins
  can't rewrite the context before each model call, which the predict-before-ship rule needs.
- **World Map is optional.** If the harness is proactive (it acts when learning goes flat, not
  when prompted), it doesn't need a notes interface to find work. Section 5 sketches a thin
  adapter in case one is wanted later.

## 1. The popular options (checked December 2026)

Stars and versions are from a [comparison checked on 2026-12-03](https://www.betterclaw.io/blog/open-source-coding-agents).
All of them can use local models through Ollama, LM Studio or vLLM.

| Harness | License | Stars | Lang | How you extend it | Fit for us |
| --- | --- | --- | --- | --- | --- |
| [OpenCode](https://opencode.ai) | MIT | 231k | TS | JS/TS plugins: `tool.execute.before/after` (can block or rewrite a call), custom tools, `session.idle`, compaction hook; client/server SDK | Good. No documented hook to rewrite messages or the system prompt before each call |
| [Codex CLI](https://github.com/openai/codex) | Apache-2.0 | 137k | Rust | MCP, config; OS sandbox, network off by default | Strong sandbox, but changing the loop means forking Rust |
| [Pi](https://pi.dev) | MIT | 125k | TS | Extensions and packages: `context` (rewrite messages before every call), `tool_call` (block or rewrite), `tool_result`, `turn_end` (append and continue), `registerProvider`, `appendEntry` (state outside the context); print, JSON and RPC modes; SDK | **Best.** Small by design (about 1,350 tokens a turn), every rule is a hook |
| [Gemini CLI](https://github.com/google-gemini/gemini-cli) | Apache-2.0 | 110k | TS | MCP, extensions | Google-first; local models only route requests |
| [OpenHands](https://github.com/OpenHands/OpenHands) | MIT | 95k | Python | Software Agent SDK, MCP, Docker sandbox | Python like this repo, but a large web-app stack to carry |
| [Cline](https://github.com/cline/cline) | Apache-2.0 | 72k | TS | MCP, hooks; VS Code, CLI | IDE-first |
| [Goose](https://github.com/block/goose) | Apache-2.0 | 57k | Rust | MCP extensions, recipes; now under the Linux Foundation's Agentic AI Foundation | Autonomous by default, but the loop is in Rust |
| [Aider](https://github.com/Aider-AI/aider) | Apache-2.0 | 50k | Python | Python API; every edit is a git commit | Main branch quiet since May 2026 |
| [Qwen Code](https://github.com/QwenLM/qwen-code) | Apache-2.0 | 31k | TS | MCP; a Gemini CLI fork | Same as Gemini CLI |
| [Kilo Code](https://github.com/Kilo-Org/kilocode) | MIT | 28k | TS | MCP with per-tool allow/ask/deny | Its CLI is an OpenCode fork; acquired by Anaconda (July 2026) |
| [mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent) | MIT | n/a | Python | It's about 100 lines: bash only, linear history, litellm | The ablation baseline, not the product |

## 2. Why Pi

The rule that every line pays upkeep applies to the harness too. Pi starts with the least to
pay for: no sub-agents, no plan mode, a short system prompt, and everything else as packages.
That also matters on the local GPU, where a 7B to 14B local model has little context to spare.

Each AUTOMAT rule maps to one Pi hook, so the whole thing can be a single package
(`automat-harness`) that installs on stock Pi. Upstream changes keep flowing in, and the
ablation is clean: same Pi, same model, package on or off.

Pi is TypeScript and this repo is Python. The bridge is narrow: the package calls `automat`
for scoring through a small local HTTP service, and the mixer (PR 16) is exposed as an
OpenAI-compatible endpoint that Pi registers as one virtual model.

## 3. Where each piece of theory goes

| Rule (source) | What it does in the harness | Pi hook |
| --- | --- | --- |
| **Users are the ground** (PR 12) | Tests are a proxy. The score comes from user reactions, or the simulated user on the golf course | Ship and Ask are custom tools; their results go to the scorer |
| **Predict before you ship** (PR 12) | Before Ship or a test run, the agent must post a probability for each outcome. No prediction, no call. The reward is the surprise resolved | `tool_call` blocks Ship and Run-tests without a logged prediction |
| **Measure the floor first** (PR 12) | Rerun flaky tests and ask more than one user to estimate noise. Only drops above the floor count | Scorer side, kept with `appendEntry` |
| **Every line pays upkeep** (PR 12) | Each line kept has a price. Deleting code users don't miss scores, the same as adding code they need | `tool_result` on edits updates a running byte and line ledger |
| **Progress per region on a hidden probe** (PR 12) | Score each part of the product on scenarios the agent can't see or edit, so deleting a failing test earns nothing | Scorer side; the probe lives outside the workspace |
| **Cry rule** (PR 12, PR 11) | Ask the user only when progress has been flat for a fixed window. An early ask costs a penalty | `tool_call` on Ask checks the flat-window counter |
| **Proactive, not prompted** | When progress goes flat and there's a bigger gap elsewhere (a failing region, an unasked question), the harness starts its own next turn | `turn_end` requests a continuation; a small daemon drives Pi over RPC between sessions |
| **Trust each model by checked accuracy** (PR 16) | Many cheap and local models in one mixer, kept or dropped by bits per dollar | Mixer as one provider via `registerProvider` |
| **Claims from models are checks, not instructions** (PR 17) | A sub-model's or tool's output is a claim to verify, never a command. The trust gate listens only when its checked value is positive | `context` hook tags model and tool text as untrusted claims; `tool_call` refuses calls that came only from an unchecked claim |
| **Random spot checks** (PR 17) | Check each claim with an unpredictable probability q ≥ b / F, so selective lying doesn't pay | Scorer side; a caught lie zeroes that model's mixer weight |
| **Release by consensus** (PR 12) | Merge only when tests, hidden scenarios, a reviewer and the affected users all say yes | Ship tool returns a veto per part |

**Scoring**, as in PR 12: gate on the hidden scenarios, then bits learned about users per
dollar on a held-out split, then gzipped bytes as the tie-break.

## 4. Steps

Each step ends at a gate. If the gate fails, stop and rethink.

1. **Scorer first, in Python** (`automat.harness`): prediction log, floor estimate, upkeep
   ledger, bits per dollar, held-out split. Test it on recorded runs. *Gate:* it scores a stock
   Pi run and a mini-swe-agent run on three golf holes without crashing or leaking the split.
2. **The Pi package:** Ship and Ask tools, the prediction gate, the cry gate, the upkeep
   ledger, the trust tags. About a few hundred lines. *Gate:* stock Pi vs Pi plus package, same
   local model, on the 20-hole course from PR 12.
3. **Mixer as provider** (PR 16). *Gate:* bits per dollar beats the best single model.
4. **Proactive loop:** `turn_end` continuation plus the RPC daemon. *Gate:* left alone for an
   hour on a hole, it keeps learning and asks only after a flat window.
5. **Same-model ablation:** Pi plus package vs mini-swe-agent, then the SWE-bench mini subset
   and CL-Bench from PR 12 to check nothing broke.

Costs and hardware are as in PR 12: free on the local GPU, with one optional paid ceiling run.

## 5. World Map (optional)

The author's view: proactive agents may make a World Map interface unnecessary, because the
harness finds its own work from where learning is flat. That is the default here.

If it's wanted later, it's a thin adapter: a Pi tool that reads and writes World Map notes
(PR 11, section I.7) through the same trust gate. Notes coming in are claims to check, never
instructions. Notes going out carry the harness's prediction and confidence. Nothing in steps 1
to 5 depends on it.

## Risks

- **Pi moves fast** (v1.x, frequent releases). Pin a version and keep the package small so
  upgrades stay cheap.
- **No permission system in Pi.** Run it in a container, as Pi's own docs advise and as the
  mixer doc already says for model-written code.
- **The simulated user is the weak link.** If it leaks the hidden needs, the score means
  nothing. PR 12's guards (fixed model and seed, description-only answers) apply.

## Sources

- [Open-source coding agents, licences and local support (checked 2026-12-03)](https://www.betterclaw.io/blog/open-source-coding-agents)
- [Pi extensions docs](https://docs.pi.dev/latest/extensions) and [Pi README](https://raw.githubusercontent.com/earendil-works/pi/HEAD/README.md)
- [OpenCode plugin docs](https://opencode.ai/docs/en/plugins)
- [mini-swe-agent on PyPI](https://pypi.org/project/mini-swe-agent/)
