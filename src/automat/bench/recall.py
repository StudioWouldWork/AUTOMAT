"""Step 2 memory: do a curve's boundaries predict what people remember of a story?

The NFRD stories each come with ~115 typed free recalls. A story sentence counts as recalled by a
participant when some sentence of their recall is closer to it, by embedding cosine, than that
story sentence ever gets to the recalls of the *other* three stories, at their 95th percentile.
So every sentence gets its own threshold, and generic sentences ("And then he left.") do not count
as recalled just because they look like anything. The result is a participants x sentences 0/1
matrix per story.

Two questions are then asked of every curve, at the onset of each sentence (the curve's maximum
from `BEFORE` s before the first word to `AFTER` s after it):

- `boundary`: are sentences that open on a high value recalled by more people? Event boundaries
  are known to be remembered better. Spearman correlation between the curve value and the share
  of participants recalling the sentence, after taking out (by rank regression) the sentence's
  length in words and its position in the story.
- `break`: do memories come apart where the curve peaks? For each pair of neighbouring sentences,
  the correlation across participants of recalling one and recalling the other (co-recall). If
  the curve marks real episode edges, co-recall should be low across a high value: the score is
  the Spearman correlation between the curve at the onset of the second sentence and the pair's
  co-recall, sign flipped so higher is better, with the same controls.

- `resume`: when people skip ahead or back in their retelling, do they land on sentences where
  the curve is high? For each sentence, the share of the times it is retold that it is reached by
  a jump rather than from the sentence before (order from each recall sentence's best match).
  Same controls as `break`, sentences retold fewer than `MIN_ARRIVALS` times left out.

All three get a p-value from circular shifts of the curve's sentence values (at least `MIN_SHIFT`
sentences), and a pooled version over stories sums the per-story statistics with independent
shifts. Boundary *sets* (human consensus, EM-LLM cuts) are scored with `break` only, as the mean
co-recall of pairs within an episode minus pairs across a cut.

Neighbouring sentences that say similar things tend to be matched by the same recall sentence, and
a boundary usually changes the subject, so co-recall would drop at boundaries for that reason
alone. `break` and the cut scores therefore take out the cosine similarity of the two sentences
(added after the first run showed the drop, before reading any controlled scores). With it taken
out, `within` and `across` are residual co-recall, centred on zero.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.stats import rankdata

from automat.surprise.base import Trace

EMBED_MODEL = "Qwen/Qwen3-Embedding-0.6B"
NULL_PCTL = 95.0
BEFORE = 1.0
AFTER = 2.0
MIN_SHIFT = 5
N_SHIFTS = 2000

_SPLIT = re.compile(r"(?<=[.!?])[\"')\]]*\s+|\n+")


def recall_sentences(text: str, min_words: int = 3) -> list[str]:
    """A free recall split into sentences; fragments under `min_words` words are joined on."""
    out: list[str] = []
    for s in (x.strip() for x in _SPLIT.split(text)):
        if not s:
            continue
        if out and len(s.split()) < min_words:
            out[-1] = f"{out[-1]} {s}"
        else:
            out.append(s)
    return out


def embed(
    texts: Sequence[str], model_id: str = EMBED_MODEL, batch: int = 64
) -> NDArray[np.float32]:
    """Unit-norm sentence embeddings (last-token pooling, as Qwen3-Embedding is trained)."""
    import torch  # pyright: ignore[reportMissingImports]
    from transformers import AutoModel, AutoTokenizer  # pyright: ignore

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    model = AutoModel.from_pretrained(model_id, torch_dtype=torch.float16).to(device).eval()
    out = []
    with torch.inference_mode():
        for i in range(0, len(texts), batch):
            enc = tok(
                list(texts[i : i + batch]),
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            ).to(device)
            h = model(**enc).last_hidden_state[:, -1]
            out.append(torch.nn.functional.normalize(h.float(), dim=-1).cpu().numpy())
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return np.concatenate(out).astype(np.float32)


def best_match(story: NDArray[np.float32], recall: NDArray[np.float32]) -> NDArray[np.float32]:
    """Each story sentence's highest cosine to any sentence of one recall."""
    if len(recall) == 0:
        return np.full(len(story), -1.0, dtype=np.float32)
    return (story @ recall.T).max(axis=1)


def recall_matrix(
    story: NDArray[np.float32],
    own: Sequence[NDArray[np.float32]],
    other: Sequence[NDArray[np.float32]],
    pctl: float = NULL_PCTL,
) -> tuple[NDArray[np.bool_], NDArray[np.float32]]:
    """(participants x sentences recalled, per-sentence threshold). `own` are this story's
    recalls, `other` the recalls of other stories, which set each sentence's threshold."""
    null = np.stack([best_match(story, r) for r in other])
    threshold = np.percentile(null, pctl, axis=0).astype(np.float32)
    sims = np.stack([best_match(story, r) for r in own])
    return sims > threshold, threshold


def recall_order(
    story: NDArray[np.float32], own: Sequence[NDArray[np.float32]], threshold: NDArray[np.float32]
) -> NDArray[np.int64]:
    """For each recall, the story sentence each of its sentences best matches (above that story
    sentence's threshold), else -1; rows padded with -1 to the longest recall."""
    rows = []
    for r in own:
        if len(r) == 0:
            rows.append(np.zeros(0, dtype=np.int64))
            continue
        sim = r @ story.T  # recall sentences x story sentences
        best = sim.argmax(axis=1)
        ok = sim[np.arange(len(r)), best] > threshold[best]
        rows.append(np.where(ok, best, -1).astype(np.int64))
    width = max((len(x) for x in rows), default=0)
    out = np.full((len(rows), width), -1, dtype=np.int64)
    for i, x in enumerate(rows):
        out[i, : len(x)] = x
    return out


def resume_rate(
    order: NDArray[np.int64], n: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """(share of arrivals at each sentence that come by a jump, arrivals). Consecutive repeats
    are dropped; a jump is any move other than to the next sentence, and a recall's first
    sentence counts as a jump."""
    jumps = np.zeros(n)
    arrivals = np.zeros(n)
    for row in order:
        seq = [int(x) for x in row if x >= 0]
        seq = [x for i, x in enumerate(seq) if i == 0 or x != seq[i - 1]]
        for i, x in enumerate(seq):
            arrivals[x] += 1
            if i == 0 or x != seq[i - 1] + 1:
                jumps[x] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        rate = np.where(arrivals > 0, jumps / arrivals, np.nan)
    return rate, arrivals


def onset_values(trace: Trace, onsets: NDArray[np.float64]) -> NDArray[np.float64]:
    """The curve's maximum from BEFORE s before each onset to AFTER s after (its floor if none)."""
    ok = np.isfinite(trace.value)
    t, v = trace.t[ok], trace.value[ok]
    floor = float(v.min()) if len(v) else 0.0
    out = np.full(len(onsets), floor)
    for i, o in enumerate(onsets):
        m = (t >= o - BEFORE) & (t <= o + AFTER)
        if m.any():
            out[i] = v[m].max()
    return out


def co_recall(r: NDArray[np.bool_]) -> NDArray[np.float64]:
    """Correlation across participants of recalling sentence i and sentence i+1."""
    x = r.astype(np.float64)
    a, b = x[:, :-1], x[:, 1:]
    a, b = a - a.mean(0), b - b.mean(0)
    den = np.sqrt((a**2).sum(0) * (b**2).sum(0))
    with np.errstate(invalid="ignore", divide="ignore"):
        c = (a * b).sum(0) / den
    return np.nan_to_num(c, nan=0.0)


def _residual(y: NDArray[np.float64], controls: NDArray[np.float64]) -> NDArray[np.float64]:
    r = rankdata(y)
    x = np.column_stack([np.ones_like(r), *[rankdata(c) for c in controls.T]])
    return r - x @ np.linalg.lstsq(x, r, rcond=None)[0]


def _corr(x: NDArray[np.float64], y: NDArray[np.float64]) -> float:
    sx, sy = x.std(), y.std()
    return (
        0.0 if sx == 0 or sy == 0 else float(np.mean((x - x.mean()) * (y - y.mean())) / (sx * sy))
    )


@dataclass
class StoryRecall:
    """What the curves are scored against, for one story."""

    story: str
    onsets: NDArray[np.float64]  # sentence start times, s
    n_words: NDArray[np.float64]
    recalled: NDArray[np.bool_]  # participants x sentences
    # cosine between each sentence and the next: neighbours that say similar things are matched
    # by the same recall sentence, so co-recall is read with this taken out
    similarity: NDArray[np.float64] | None = None
    # more per-sentence controls, such as the pause and loudness curves at each onset
    extra: NDArray[np.float64] | None = None
    # participants x recall sentences: the story sentence each recall sentence retells, in the
    # order told, or -1 where it matches none (padded with -1)
    order: NDArray[np.int64] | None = None

    @property
    def rate(self) -> NDArray[np.float64]:
        return self.recalled.mean(axis=0)

    @property
    def controls(self) -> NDArray[np.float64]:
        base = [self.n_words, np.arange(len(self.onsets), dtype=np.float64)]
        if self.extra is not None:
            base += list(np.atleast_2d(self.extra.T))
        return np.column_stack(base)

    def split_half(self, seed: int = 0, n: int = 200) -> float:
        """Spearman-Brown corrected split-half reliability of the per-sentence recall rates."""
        rng = np.random.default_rng(seed)
        rs = []
        p = len(self.recalled)
        for _ in range(n):
            idx = rng.permutation(p)
            a = self.recalled[idx[: p // 2]].mean(0)
            b = self.recalled[idx[p // 2 :]].mean(0)
            rs.append(_corr(rankdata(a), rankdata(b)))
        r = float(np.mean(rs))
        return 2 * r / (1 + r)


@dataclass(frozen=True)
class RecallScore:
    model: str
    story: str
    boundary: float
    boundary_p: float
    brk: float
    brk_p: float
    resume: float = float("nan")
    resume_p: float = float("nan")


MIN_ARRIVALS = 5


def _stats(v: NDArray[np.float64], s: StoryRecall) -> tuple[float, float, float]:
    ctl = s.controls
    boundary = _corr(_residual(v, ctl), _residual(s.rate, ctl))
    # pair (i, i+1): the curve at sentence i+1's onset vs co-recall, controls of sentence i+1
    pair = ctl[1:] if s.similarity is None else np.column_stack([ctl[1:], s.similarity])
    brk = -_corr(_residual(v[1:], pair), _residual(co_recall(s.recalled), pair))
    resume = float("nan")
    if s.order is not None:
        rate, arrivals = resume_rate(s.order, len(v))
        keep = arrivals[1:] >= MIN_ARRIVALS  # sentence 0 has no neighbour before it
        if keep.sum() > 10:
            c = pair[keep]
            resume = _corr(_residual(v[1:][keep], c), _residual(rate[1:][keep], c))
    return boundary, brk, resume


def score_curve(
    model: str, values: NDArray[np.float64], s: StoryRecall, seed: int = 0
) -> tuple[RecallScore, NDArray[np.float64]]:
    """Score one curve's sentence-onset values; also returns the shift null (N_SHIFTS x 3)."""
    obs = np.array(_stats(values, s))
    n = len(values)
    rng = np.random.default_rng(seed)
    shifts = rng.integers(MIN_SHIFT, n - MIN_SHIFT, size=N_SHIFTS)
    null = np.array([_stats(np.roll(values, sh), s) for sh in shifts])
    return _score(model, s.story, obs, null), null


def _score(
    model: str, story: str, obs: NDArray[np.float64], null: NDArray[np.float64]
) -> RecallScore:
    p = (1 + (null >= obs).sum(0)) / (1 + len(null))
    p = np.where(np.isnan(obs), np.nan, p)
    return RecallScore(model, story, *(float(x) for pair in zip(obs, p, strict=True) for x in pair))


def pooled(scores: Sequence[RecallScore], nulls: Sequence[NDArray[np.float64]]) -> RecallScore:
    """Mean of the per-story statistics, against the mean of independent per-story shifts."""
    obs = np.array([[x.boundary, x.brk, x.resume] for x in scores]).mean(0)
    return _score(scores[0].model, "pooled", obs, np.mean(np.stack(nulls), axis=0))


@dataclass(frozen=True)
class CutScore:
    model: str
    story: str
    n_cuts: int
    within: float  # mean co-recall of neighbouring sentences in the same episode
    across: float  # ... on either side of a cut
    p: float


def cuts_to_pairs(cuts: NDArray[np.floating], onsets: NDArray[np.float64]) -> NDArray[np.bool_]:
    """Neighbouring-sentence pairs (i, i+1) that a cut falls between: each cut goes to the
    sentence whose onset is nearest, and splits it from the one before."""
    across = np.zeros(len(onsets) - 1, dtype=bool)
    for c in cuts:
        j = int(np.argmin(np.abs(onsets - c)))
        if j > 0:
            across[j - 1] = True
    return across


def score_cuts(model: str, cuts: NDArray[np.floating], s: StoryRecall, seed: int = 0) -> CutScore:
    across = cuts_to_pairs(cuts, s.onsets)
    c = co_recall(s.recalled)
    if s.similarity is not None:  # co-recall beyond what neighbour similarity predicts
        x = np.column_stack([np.ones_like(c), s.similarity])
        c = c - x @ np.linalg.lstsq(x, c, rcond=None)[0]

    def diff(a: NDArray[np.bool_]) -> float:
        if a.all() or not a.any():
            return 0.0
        return float(c[~a].mean() - c[a].mean())

    obs = diff(across)
    rng = np.random.default_rng(seed)
    n = len(across)
    null = np.array(
        [diff(np.roll(across, sh)) for sh in rng.integers(MIN_SHIFT, n - MIN_SHIFT, size=N_SHIFTS)]
    )
    within = float(c[~across].mean()) if (~across).any() else float("nan")
    acr = float(c[across].mean()) if across.any() else float("nan")
    return CutScore(
        model,
        s.story,
        int(across.sum()),
        within,
        acr,
        float((1 + (null >= obs).sum()) / (1 + N_SHIFTS)),
    )


def recall_table(scores: Sequence[RecallScore]) -> str:
    w = max(len(x.model) for x in scores) + 2
    lines = [
        f"{'model':<{w}}{'story':<13}{'boundary':>9}{'p':>8}{'break':>8}{'p':>8}"
        f"{'resume':>8}{'p':>8}"
    ]
    for x in scores:
        lines.append(
            f"{x.model:<{w}}{x.story:<13}{x.boundary:>9.3f}{x.boundary_p:>8.4f}"
            f"{x.brk:>8.3f}{x.brk_p:>8.4f}{x.resume:>8.3f}{x.resume_p:>8.4f}"
        )
    return "\n".join(lines)


def cut_table(scores: Sequence[CutScore]) -> str:
    w = max(len(x.model) for x in scores) + 2
    lines = [f"{'cuts':<{w}}{'story':<13}{'n':>5}{'within':>8}{'across':>8}{'p':>8}"]
    for x in scores:
        lines.append(
            f"{x.model:<{w}}{x.story:<13}{x.n_cuts:>5}{x.within:>8.3f}{x.across:>8.3f}{x.p:>8.4f}"
        )
    return "\n".join(lines)


def as_dicts(scores: Sequence[RecallScore | CutScore]) -> list[dict[str, object]]:
    return [asdict(x) for x in scores]


def build_story_recalls(
    stories: list[dict[str, object]],
    recalls: list[dict[str, str]],
    model_id: str = EMBED_MODEL,
    pctl: float = NULL_PCTL,
) -> dict[str, StoryRecall]:
    """Score every recall against its story (see the module docstring). `stories` are rows of
    derived/stories.jsonl, `recalls` rows of derived/recalls.jsonl."""
    names = sorted({r["story"] for r in recalls} & {str(s["id"]) for s in stories})
    split = [recall_sentences(r["text"]) for r in recalls]
    story_lines = {str(s["id"]): s["lines"] for s in stories if str(s["id"]) in names}
    texts = [str(ln["text"]) for n in names for ln in story_lines[n]]  # pyright: ignore
    flat = [x for xs in split for x in xs]
    vec = embed(texts + flat, model_id)
    story_vec, recall_vec = vec[: len(texts)], vec[len(texts) :]
    per_recall, i = [], 0
    for xs in split:
        per_recall.append(recall_vec[i : i + len(xs)])
        i += len(xs)
    out, j = {}, 0
    for n in names:
        lines = story_lines[n]
        sv = story_vec[j : j + len(lines)]  # pyright: ignore
        j += len(lines)  # pyright: ignore
        own = [v for v, r in zip(per_recall, recalls, strict=True) if r["story"] == n]
        other = [v for v, r in zip(per_recall, recalls, strict=True) if r["story"] != n]
        recalled, threshold = recall_matrix(sv, own, other, pctl)
        order = recall_order(sv, own, threshold)
        out[n] = StoryRecall(
            n,
            np.array([float(ln["t_start"]) for ln in lines]),  # pyright: ignore
            np.array([float(len(ln["words"])) for ln in lines]),  # pyright: ignore
            recalled,
            (sv[:-1] * sv[1:]).sum(axis=1).astype(np.float64),
            order=order,
        )
    return out


JUDGE_MODEL = "Qwen/Qwen3-8B"
_JUDGE_HEAD = "Here is someone's retelling, from memory, of a story they heard:\n<retelling>\n"
_JUDGE_ASK = (
    "\n</retelling>\n\nDoes the retelling include this part of the story, even if in different "
    'words or only roughly?\n"{sentence}"\nAnswer yes or no.'
)


def judge_recalls(
    sentences: Sequence[str],
    recalls: Sequence[str],
    model_id: str = JUDGE_MODEL,
    batch: int = 1,
) -> NDArray[np.float32]:
    """recalls x sentences: log-odds (nats) that a judge model says the recall includes the
    sentence. Each recall is read once and its cache reused for every sentence. On one Pie Man
    recall hand-labelled sentence by sentence, this prompt separated mentioned from unmentioned
    sentences with AUC 0.91 (two rewordings scored 0.81 and 0.78)."""
    import copy

    import torch  # pyright: ignore[reportMissingImports]
    from transformers import (  # pyright: ignore
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
    )

    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=BitsAndBytesConfig(load_in_8bit=True),
        device_map="cuda",
        torch_dtype=torch.bfloat16,
    ).eval()

    def ids(text: str) -> list[int]:
        return tok(text, add_special_tokens=False)["input_ids"]

    marker = "\x00RECALL\x00"
    full = tok.apply_chat_template(
        [{"role": "user", "content": _JUDGE_HEAD + marker + _JUDGE_ASK}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    pre, post = full.split(marker)
    q_pre, q_post = post.split("{sentence}")
    yes = [ids(w)[0] for w in ("yes", "Yes")]
    no = [ids(w)[0] for w in ("no", "No")]
    suffixes = [ids(q_pre + s + q_post) for s in sentences]
    # LLM.int8 picks outlier columns from the whole batch, so rows in one batch change each
    # other's numbers (by up to ~7 nats here); the default batch of 1 keeps scores reproducible.
    # Larger batches only group suffixes of equal length, so at least nothing is padded.
    by_len: dict[int, list[int]] = {}
    for k, sfx in enumerate(suffixes):
        by_len.setdefault(len(sfx), []).append(k)
    batches = [g[i : i + batch] for g in by_len.values() for i in range(0, len(g), batch)]
    out = np.zeros((len(recalls), len(sentences)), dtype=np.float32)
    dev = model.device
    with torch.inference_mode():
        for r, recall in enumerate(recalls):
            p_ids = torch.tensor([ids(pre + recall)], device=dev)
            cache = model(p_ids, use_cache=True).past_key_values
            n_pre = p_ids.shape[1]
            for group in batches:
                chunk = [suffixes[k] for k in group]
                b, width = len(chunk), len(chunk[0])
                x = torch.tensor(chunk, device=dev)
                c = copy.deepcopy(cache)
                c.batch_repeat_interleave(b)
                pos = torch.arange(n_pre, n_pre + width, device=dev).expand(b, -1)
                logits = model(x, past_key_values=c, position_ids=pos).logits[:, -1].float()
                lp = torch.log_softmax(logits, dim=-1)
                lo = torch.logsumexp(lp[:, yes], -1) - torch.logsumexp(lp[:, no], -1)
                out[r, group] = lo.cpu().numpy()
    del model
    torch.cuda.empty_cache()
    return out
