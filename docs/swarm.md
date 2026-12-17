# Design: a message-passing swarm of models

Status: design, nothing built beyond `automat mixer`. December 2026.

## The short version

The swarm is the mixer (`docs/mixer.md`) turned into a service. Many models answer, the world
grades them, and a trust gate decides who gets asked next. The nodes are of three kinds: our own
GPU, rented GPUs running open-weight models, and outside model APIs. The router is the gate from
the Lean work: keep a node while the checked bits it saves beat what it costs. The swarm offers its
own API, and public benchmarks are how it shows outsiders what it can do.

Two things the author expects are written here as **hypotheses to test**, not facts. Nothing in the
Lean proves either one:

- **H1, information arbitrage:** nodes that pass neural messages (latents, KV caches) to each other
  learn or answer better per dollar than nodes that talk in English.
- **H2, beating the frontier:** a swarm of cheaper nodes beats the best single frontier model on
  tasks that matter.

The design runs the cheapest experiments that could prove either one wrong first.

Growth and retirement stay under human control. Nodes retire on their own when they stop paying,
which is keep-or-drop, the "death drive". Nothing spawns, rents or spends without a budget a person
set, and one command stops everything. The swarm does not copy itself or get its own compute.

## 1. Precedents

| System | What it does | What we take from it |
| --- | --- | --- |
| Bittensor | A network where nodes are paid in tokens for answers that validators score | Paying nodes for scored work. Its known failure: validators can be gamed, and nodes learn to please the scorer instead of being right. Our scores come from outside truth (tests, held-out answers), not from another model's opinion. |
| Petals | Runs one large open model split across volunteer GPUs | Rented or donated GPUs can host open models. Its lesson is about latency: every hop between machines costs time. |
| OpenRouter | One API in front of hundreds of models, with real per-call cost reported | The thin layer we already use. The swarm is a router on top of a router, and it has to add value beyond that thin layer. |
| Mixture-of-Agents (Wang et al. 2024) | Layers of models refine each other's answers; open models alone topped AlpacaEval 2.0 in 2024 | Ensembles can beat single models. **Self-MoA (Li et al. 2025)** found that sampling the best model several times beat mixing different models by 6.6 points on AlpacaEval 2.0, because weaker members dilute quality more than diversity helps. That is exactly what the gate is for: drop the members that don't pay. |
| Cache-to-Cache (ICLR 2026) | One model's KV cache is projected straight into another's, with a small trained "fuser" | The best evidence for H1 so far (section 4). |

## 2. The parts

```
          client ──► swarm API (OpenAI-compatible)
                         │
                    ┌────▼─────┐     budgets, approvals, kill switch
                    │  router  │◄─── (human-set, outside the router)
                    │  = gate  │
                    └┬───┬───┬─┘
         text        │   │   │        text
   ┌─────────────────┘   │   └──────────────────┐
   ▼                     ▼                      ▼
 outside APIs     rented GPU nodes ◄──latent──► rented GPU nodes
 (closed or        (open weights)     (only between nodes that
  open weights)                        share a trained fuser)
                         │
                    ┌────▼─────┐
                    │  ledger  │  checked bits, dollars, seconds per node
                    └────┬─────┘
                         ▼
               spot checks on held-out tasks
```

**Nodes.** Anything that takes a message and answers. Each node has a price (dollars per call,
or per hour for a rented GPU, including idle time), a latency, and the views it can read (text,
image, latent).

**Messages.** One envelope for everything:

```json
{"task": "t-0192", "from": "router", "to": "qwen-27b@gpu-2", "kind": "text|latent",
 "payload": "... or a pointer to a tensor ...", "space": "qwen3-kv-v1",
 "claim_bits": 3.1, "cost_usd": 0.0004, "latency_s": 1.8, "checked": false}
```

`kind: latent` is allowed only between nodes whose `space` has a trained translator (section 4).
Outside APIs only ever see `kind: text`. `claim_bits` is what the sender says its answer is worth.
`checked` flips to true only when outside truth (tests, a held-out answer) confirms it.

**Router (the gate).** This is the mixer's rule, run per task kind. Keep a node while

    bits_saved_per_call × calls  >  bits_per_usd × cost  +  floor

where "bits saved" is the swarm's surprise on checked tasks without the node minus with it.
Ask several nodes only while each extra answer still pays. Price latency as well as dollars,
because a user waiting is a cost.

**Ledger.** Per node and per task kind: checked bits, dollars, seconds, and spot-check outcomes.
A dropped node keeps its row, and the router re-probes it now and then. That is "never delete
structure" from the mixer: a provider that ships a better model rejoins as soon as it pays again.

**Spot checks.** A share of real traffic is also sent to held-out tasks whose answers the swarm
knows and the nodes don't. Nodes can't tell these apart from normal traffic. Section 3 sets the
rate.

**Swarm API.** An OpenAI-compatible `/v1/chat/completions` endpoint, so any client can use it. Each
response carries a receipt: which nodes answered, what it cost, and whether the answer was checked
(code that passed tests) or only proposed. Selling a checked answer and an unchecked one at the
same price would hide the swarm's one real advantage.

## 3. What the Lean results give, and what they don't

| Result (AutomatUnified.lean) | What it says for the swarm |
| --- | --- |
| **The gate**, `keep_what_pays_is_best` (38) | Calling exactly the nodes with positive net value earns at least as much as any fixed mix of trust weights between 0 and 1. The router has no better static policy to find. It holds with no assumptions about the world, but only for the values as measured: a bad estimate of value gives a bad gate. |
| `gate_is_best_trust`, `gated_broadcast_never_hurts` (31) | Taking a node's message through the gate never lowers what the swarm gains. So adding a node is safe *if* the gate's estimates are honest, which is what spot checks protect. |
| **The ledger**, `master_ledger_bound` (36) and `grounded_ledger` (39) | If the only outside input is checks worth `ρ` bits each, then after `T` checks the swarm has learned at most `(Φ₀ + Tρ)/(1 − k)`. `Φ₀` is what the nodes already know. **The swarm can't learn more than its members know plus what its checks tell it.** Routing rearranges knowledge; only checks add to it. |
| `yes_no_checks_carry_at_most_one_bit`, `checks_needed` (39) | A pass/fail test carries at most 1 bit. Learning `H` bits about which node to trust takes at least `H` checks. This sets how long the router needs before its weights mean anything. |
| **Spot checks**, `spot_checks_deter_lies` (32) | A node that would gain `b` from a lie (a cheap, unverified answer billed as a real one) and loses `F` when caught is deterred exactly when the check rate `q ≥ b/F`. Make `F` large (caught once means dropped and re-probed only after a long wait) and `q` can be small. The same rule works the other way: outsiders trust the swarm's own benchmark claims only if they can spot-check them. |
| **Shared decoder**, section 43 (`separate_ledgers_freeze`, `shared_ledger_keeps_learning`, `shared_space_nucleates_iff`) | Nodes that only ever see their own view stop at their own floor. A shared space lowers the floor by exactly the mutual information `I` between what the nodes see, and never more. It is worth building when uses × `I` beat the upkeep. **The condition is `I > 0`**: two nodes that know the same things have nothing to gain from a shared space. |
| `independent_talk_carries_no_ground` (31, 41) | Messages that don't depend on the world carry nothing about it. Two nodes agreeing with each other proves nothing without a check. |
| `channel_caps_teaching` (31) | What a channel teaches is capped by its capacity times the trust in it. This is where H1 has its one formal foothold (section 4). |

What none of it says: that real nodes obey these idealised ledgers (that gets measured), that the
swarm beats any particular model, or that latent messages beat text.

## 4. H1: do neural messages beat English?

**What is true.** An English message of `T` tokens from a vocabulary of `V` carries at most
`T log₂ V` bits. That is a cap per message, and `channel_caps_teaching` turns it into a cap on what
a text channel can teach per round. A KV cache carries far more numbers per token, so it can, in
principle, carry more per round.

**What does not follow.** "Prompts are in English, so APIs are provably limited" is not proved, and
in its strong form it is false. Any finite amount of information fits in English given enough
tokens; the cap is on cost and speed, not on what can be said. And the model behind an API doesn't
think in English. Its answer quality is set by its weights, not by the language of the prompt.
English input limits what *we can tell it per dollar*, not what *it can do*.

**What the evidence says.** Cache-to-Cache tested this directly on small open models (0.5B to 14B,
Qwen, Llama, Gemma). Passing a projected KV cache beat passing text by about 3 to 5 points of
accuracy, beat either model alone by 8.5 to 10.5, and ran about 2× faster. That supports H1 at small
scale, between models we can open. It says nothing yet about large models.

**Where the arbitrage can exist.** Only between nodes whose weights we run. A closed API takes text
and returns text, so no latent channel to it is possible. The design follows:

- open nodes on rented GPUs talk to each other in latents, through a trained fuser;
- every message to or from an outside API is text;
- the gain, if any, is that the open part of the swarm talks cheaper and faster internally.

**Section 43 says when to build a fuser.** A shared space between two nodes pays exactly when
`uses × I > upkeep`, where `I` is how much one node's state tells you about what the other needs,
and the upkeep is training and serving the fuser. Two copies of the same model have `I` near the
level of plain text already. A code model and a maths model may have more.

**The test (pre-registered before any run).**
1. Two open models on one rented GPU, e.g. a coder and a generalist from different families.
2. Three channels at matched compute: text-to-text, C2C latent, and the better model alone sampled
   as many times (the Self-MoA baseline, which is the one to beat).
3. Private held-out code tasks with hidden tests, plus one public post-cutoff set.
4. **Pass:** latent beats both baselines on checked bits per dollar, with a 95% interval that
   excludes zero, on the private set. **Fail:** it doesn't, and the swarm uses text everywhere.

**A security cost.** Latent channels open a new attack path. CHASM (2026) found that a model which
followed 0.4% of prompt injections natively followed up to 44.2% when they arrived through a
KV-cache mapper. So the swarm accepts latents only from nodes it runs itself, never from outside
nodes, and screens them before use.

## 5. H2: can the swarm beat the frontier?

The ledger says routing can't create knowledge. The swarm knows at most what its members know plus
what its checks add. So it beats the best member only in these ways:

1. **Selection with a verifier.** On tasks with a checker (code with tests, maths with an answer,
   anything with a cheap check), asking several nodes and keeping one that passes beats any one
   node's single try. This is pass@k against pass@1, and it is the swarm's clearest edge.
2. **Different errors.** Nodes that fail on different tasks cover each other. Self-MoA is the warning:
   when one model is clearly better, mixing in weaker ones hurts unless they are gated out.
3. **Price.** Matching a frontier model's checked accuracy at a fraction of its cost is a real win
   and the most likely one.

What would count as "beats the frontier", decided before testing:

- **Strong:** a swarm without any frontier model in it beats the best frontier model's score on a
  post-cutoff benchmark, 95% interval excluding zero, under the benchmark's own rules.
- **Per dollar:** a swarm matches a frontier model's score at under a third of the cost per task.
- **Trivial (not to be claimed):** a swarm that contains the frontier model and adds checks. That
  shows checking works, not that the swarm is smarter.

Without a verifier, the evidence points against the strong form: judges and votes amplify shared
mistakes. So the first claims, if any, should be about verifiable tasks only.

## 6. Benchmarks: the outward signal, without gaming them

The author's point stands: benchmarks are how the swarm talks to people outside, and a swarm that
reports nothing won't grow. The risk is that a router tuned on a benchmark learns the benchmark.
The rules:

1. **The router never sees public test items.** Its weights are learned only on private held-out
   tasks and on live traffic checks. Public benchmarks are run once per frozen release.
2. **Keep a private twin of each public benchmark.** Same kind of tasks, written or generated after
   the models' training cutoffs, never published. **The gap between public and private scores is
   the gaming alarm.** If the public score rises and the private one doesn't, the swarm is
   overfitting, and that release isn't reported.
3. **Prefer benchmarks that refresh.** LiveBench and LiveCodeBench add new questions over time, which
   limits contamination. Report the date window used.
4. **Report the way outsiders can check.** Cost per task, latency, intervals over several seeds,
   which nodes were in the swarm, and the exact config. A claim of "first place" needs an interval,
   not a mean (Oh, ICML 2026, on state-of-the-art claims).
5. **Let others spot-check.** Publish the harness and the per-task logs, so `spot_checks_deter_lies`
   works in the swarm's favour: a claim that can be checked cheaply is one people can trust.

## 7. Growth and retirement, under human limits

The author described the swarm as a self-replicating organism with a death drive. This design keeps the
death drive and leaves out the self-replication.

**Retirement is automatic, inside the limits.** When a node stops paying, the gate stops calling it,
and an idle rented GPU is released. Its ledger row stays, and it is re-probed later. Retiring can
only lower spend, so it needs no approval.

**Growth is not automatic.** Anything that raises spend or reach needs a person:

| Action | Who decides |
| --- | --- |
| Stop calling a node, release an idle rental | The gate, automatically |
| Re-probe a dropped node, within the budget | The gate, automatically |
| Add a new provider, model or rented GPU type | The author approves; the router can *propose* it with its expected bits per dollar |
| Raise a budget | The author only |
| Open the swarm API to new users | The author only |

**Budgets are enforced outside the router.** Spend limits are set at each provider (prepaid credit,
provider-side caps) and on the rental account, so a bug in the router can't overspend. The router
also keeps its own cap, as `max_usd` does today.

**Kill switch.** One command (`automat swarm stop`) stops all calls, shuts down all rented machines
and revokes the API keys the swarm holds. It is tested on every release.

**What the swarm never does.** It never creates accounts, buys compute, moves money, copies its code
or weights to new machines, or changes its own budgets or approval rules. Those stay with people.

## 8. Provider terms

- **OpenAI** (services agreement, checked December 2026): building an application on the API and
  offering it to your own end users is allowed (2.2). Reselling or leasing account access (3.1),
  trading API keys (3.3(g)) and using output to develop models that compete with OpenAI (3.3(e)) are
  not. So a swarm API that calls OpenAI as one node is a customer application. Training the swarm's
  open nodes or fuser on OpenAI outputs is not allowed.
- **Anthropic and Google** have comparable clauses. Read each provider's current terms before adding
  it as a node; the approval step in section 7 is where that happens.
- **Open-weight models**: the license table in `docs/mixer.md` applies. Llama's license adds naming
  rules for distributed models trained on its outputs.
- **What the swarm keeps is small.** The router keeps a few numbers per node, and the checked bits
  come from tests, not from copying any model. Training fusers or open nodes on swarm traffic is
  where the terms bite. Use only outputs of models whose licenses allow it (Apache 2.0 families) for
  that.

## 9. Coordination cost

Every extra message costs tokens, dollars and seconds, and a layered ensemble multiplies them.
Mixture-of-Agents with 3 layers of 6 models is 18 calls per answer. The gate already prices calls,
and it should also price latency and the router's own compute. A swarm that is right but takes a
minute per answer will lose to one fast model for most uses. Two habits help: ask the cheapest node
first and escalate only when its answer fails a check, and cache checked answers.

## 10. Stages, each with a pass mark

| Stage | What | Cost | Pass mark (set before running) |
| --- | --- | --- | --- |
| 0 | `automat mixer` offline and on free models (exists) | $0 | Bits learned > 0 on the sim; live run finishes |
| 1 | Router as a local service with the envelope and ledger, cheap APIs only | ≤ $5 | Checked bits per dollar beat the best single node on private held-out code tasks |
| 2 | One rented GPU with an open model, the author approves the rental | ≤ $20 | The rented node stays in the gate once its idle time is priced in |
| 3 | H1 test: C2C latent vs text vs Self-MoA on one rented GPU | ≤ $40 | Section 4's pass mark |
| 4 | Swarm API, private beta, first public benchmark report | set then | Public-private gap within the private set's interval; the H2 claim in section 5's terms, or no claim |

Stage 1 is the next step and needs no new approvals beyond the existing `max_usd`.

## Risks

- **Gaming the scorer.** Nodes, or the router itself, learn what the checks reward. Hidden spot
  checks, private twins and the public-private gap are the guards.
- **Benchmark gaming by us.** The same guards, plus never routing on public test items.
- **No real H1 gain at scale.** C2C's results are on small models. A fail at stage 3 is a fine
  result: the swarm still works over text.
- **Coordination cost eats the edge.** Section 9.
- **Terms change.** Providers revise terms often; re-read before each new node.
- **Latent attacks.** Accept latents only from our own nodes.
- **Provider logging.** Free providers may log and train on prompts. Never route personal data
  through them.

## Sources

- Mixture-of-Agents: https://arxiv.org/abs/2406.04692
- Rethinking Mixture-of-Agents (Self-MoA): https://arxiv.org/abs/2502.00674
- Cache-to-Cache: https://arxiv.org/abs/2510.03215
- Latent-in-the-Middle (CHASM): https://arxiv.org/abs/2611.34278
- LiveBench: https://arxiv.org/abs/2406.19314
- LiveCodeBench: https://arxiv.org/abs/2403.07974
- State-of-the-art claims need state-of-the-art evidence: https://arxiv.org/abs/2605.17273
- OpenAI services agreement: https://openai.com/policies/services-agreement/
- Lean results: `automat-lean/AutomatUnified.lean` and `UNIFIED.md` (sections 31, 32, 36 to 39, 43)
