"""Does surprise predict where the audience laughs? (docs/laughter.md)

    # score: one .npz per session (in-context word bits, and each line scored alone)
    python scripts/laugh_surprise.py score --model /path/to/Qwen3-0.6B --out runs/laugh \
        --standup ../data/seq-Standup4AI/dataset/en_us/emnlp+jahak/all \
        --ted ../data/TED-talks/data/transcripts.csv --ted-n 100
    # evaluate: features, AUCs, cross-validated models, figure
    python scripts/laugh_surprise.py eval --out runs/laugh [same --standup/--ted]

Scoring is resumable: sessions already in --out are skipped.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from automat.bench.laughter import (
    FEATURES_BASE,
    FEATURES_LEAKY,
    FEATURES_RESOLVED,
    FEATURES_SURPRISE,
    alone_word_bits,
    auc,
    bootstrap_auc_diff,
    features,
    grouped_cv_scores,
    matrix,
    read_standup4ai_csv,
    read_ted,
    session_word_bits,
)
from automat.data.corpus import Session


def sessions(args: argparse.Namespace) -> list[Session]:
    out: list[Session] = []
    if args.standup:
        files = sorted(Path(args.standup).glob("*.csv"))
        if args.standup_n and args.standup_n < len(files):
            pick = np.random.default_rng(0).choice(len(files), args.standup_n, replace=False)
            files = [files[int(i)] for i in sorted(pick)]
        out += [read_standup4ai_csv(p) for p in files]
    if args.ted:
        out += read_ted(Path(args.ted), args.ted_n, seed=0)
    return [s for s in out if len(s.lines) >= 5]


def cmd_score(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(args.threads)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32).eval()
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0

    def score(ids: list[int]) -> np.ndarray:
        with torch.inference_mode():
            x = torch.tensor([ids])
            lp = torch.log_softmax(model(input_ids=x).logits[0, :-1].float(), -1)
            return lp.gather(1, x[0, 1:, None])[:, 0].numpy()

    def score_batch(seqs: list[list[int]]) -> list[np.ndarray]:
        out: list[np.ndarray] = [np.zeros(0)] * len(seqs)
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
        for k in range(0, len(order), 32):
            idx = order[k : k + 32]
            n = max(len(seqs[i]) for i in idx)
            x = torch.full((len(idx), n), pad)
            m = torch.zeros((len(idx), n), dtype=torch.long)
            for r, i in enumerate(idx):
                x[r, : len(seqs[i])] = torch.tensor(seqs[i])
                m[r, : len(seqs[i])] = 1
            with torch.inference_mode():
                lp = torch.log_softmax(
                    model(input_ids=x, attention_mask=m).logits[:, :-1].float(), -1
                )
                got = lp.gather(2, x[:, 1:, None])[:, :, 0].numpy()
            for r, i in enumerate(idx):
                out[i] = got[r, : len(seqs[i]) - 1]
        return out

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    todo = sessions(args)
    t0 = time.time()
    for j, s in enumerate(todo):
        path = outdir / f"{s.source}__{s.id}.npz"
        if path.exists():
            continue
        wb = session_word_bits(s, tok, score, args.max_context, args.stride)
        alone = alone_word_bits(s.lines, tok, score_batch)
        np.savez_compressed(
            path,
            word_bits=wb,
            alone=np.concatenate(alone),
            alone_sizes=np.array([len(a) for a in alone]),
        )
        print(
            f"[{j + 1}/{len(todo)}] {s.source} {s.id} {len(wb)} words {time.time() - t0:.0f}s",
            flush=True,
        )
    (outdir / "model.json").write_text(
        json.dumps({"model": args.model, "max_context": args.max_context, "stride": args.stride})
    )


def _fmt(x: float) -> str:
    return "nan" if math.isnan(x) else f"{x:.3f}"


def cmd_eval(args: argparse.Namespace) -> None:
    outdir = Path(args.out)
    by_source: dict[str, list] = {}
    profiles: dict[str, tuple[list, list]] = {}
    for s in sessions(args):
        path = outdir / f"{s.source}__{s.id}.npz"
        if not path.exists():
            continue
        z = np.load(path)
        alone = np.split(z["alone"], np.cumsum(z["alone_sizes"])[:-1])
        by_source.setdefault(s.source, []).extend(features(s, z["word_bits"], alone))
        _collect_profile(profiles.setdefault(s.source, ([], [])), s, z["word_bits"])

    report: dict = {}
    models = {
        "baselines": FEATURES_BASE,
        "baselines + surprise": FEATURES_BASE + FEATURES_SURPRISE,
        "baselines + surprise + resolved": FEATURES_BASE + FEATURES_SURPRISE + FEATURES_RESOLVED,
        "baselines + surprise + drop_after (leaky)": FEATURES_BASE
        + FEATURES_SURPRISE
        + FEATURES_LEAKY,
        "surprise + resolved only": FEATURES_SURPRISE + FEATURES_RESOLVED,
    }
    if "standup4ai" in by_source:
        by_source["standup4ai_clean"] = [r for r in by_source["standup4ai"] if r.clean]
    for source, rows in sorted(by_source.items()):
        names = FEATURES_BASE + FEATURES_SURPRISE + FEATURES_RESOLVED + FEATURES_LEAKY
        X = matrix(rows, names)
        keep = ~np.isnan(X).any(axis=1)
        rows = [r for r, k in zip(rows, keep, strict=True) if k]
        X = X[keep]
        y = np.array([r.laugh for r in rows])
        groups = [r.session for r in rows]
        rep: dict = {
            "sessions": len(set(groups)),
            "lines": len(rows),
            "laugh_rate": float(y.mean()),
            "single_auc": {k: auc(y, X[:, names.index(k)]) for k in names},
        }
        # partial: each surprise feature after regressing out length and position, so a long
        # sentence's extra chances to be laughed at cannot pass as surprise
        L = np.column_stack(
            [
                np.ones(len(y)),
                X[:, names.index("n_words")],
                np.log(X[:, names.index("n_words")]),
                X[:, names.index("pos")],
            ]
        )
        rep["auc_after_length_position"] = {}
        for k in FEATURES_SURPRISE + FEATURES_RESOLVED + FEATURES_LEAKY:
            v = X[:, names.index(k)]
            resid = v - L @ np.linalg.lstsq(L, v, rcond=None)[0]
            rep["auc_after_length_position"][k] = auc(y, resid)
        scores = {}
        for label, cols in models.items():
            sc = grouped_cv_scores(X[:, [names.index(c) for c in cols]], y, groups)
            scores[label] = sc
        rep["cv_auc"] = {k: auc(y, v) for k, v in scores.items()}
        rep["cv_delta"] = {}
        for a, b in [
            ("baselines + surprise", "baselines"),
            ("baselines + surprise + resolved", "baselines + surprise"),
            ("baselines + surprise + drop_after (leaky)", "baselines + surprise"),
        ]:
            d, lo, hi = bootstrap_auc_diff(y, scores[a], scores[b], groups)
            rep["cv_delta"][f"{a} vs {b}"] = [d, lo, hi]
        # where in the sentence the laugh-line's surprise sits: mean in-context bits by
        # word position from the end, laugh lines vs not
        report[source] = rep
        _figure(outdir, source, rows, y, X, names)

    report["profile"] = {k: _profile_figure(outdir, k, *v) for k, v in profiles.items()}
    (outdir / "results.json").write_text(json.dumps(report, indent=2))
    for source, rep in report.items():
        if source == "profile":
            continue
        print(
            f"\n== {source}: {rep['sessions']} sessions, {rep['lines']} lines, "
            f"laugh rate {rep['laugh_rate']:.3f}"
        )
        print("single-feature AUC:", {k: _fmt(v) for k, v in rep["single_auc"].items()})
        print(
            "AUC after length/position:",
            {k: _fmt(v) for k, v in rep["auc_after_length_position"].items()},
        )
        print("cross-validated AUC:", {k: _fmt(v) for k, v in rep["cv_auc"].items()})
        for k, (d, lo, hi) in rep["cv_delta"].items():
            print(f"  {k}: {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")


PROFILE = 12  # words either side


def _collect_profile(acc: tuple[list, list], s: Session, wb: np.ndarray) -> None:
    """Word surprise around each laugh (the last word before it) and around sentence ends
    with no laugh, each as a z-score within the session."""
    z = (wb - np.nanmean(wb)) / np.nanstd(wb)
    k = 0
    for ln in s.lines:
        n = len(ln.text.split())
        if ln.words and len(ln.words) == n:
            marks = [k + j for j, w in enumerate(ln.words) if w.laugh_after]
        else:
            marks = [k + n - 1] if ln.laugh else []
        targets = (acc[0], marks) if marks else (acc[1], [k + n - 1])
        for m in targets[1]:
            if PROFILE <= m < len(z) - PROFILE:
                targets[0].append(z[m - PROFILE : m + PROFILE + 1])
        k += n


def _profile_figure(outdir: Path, source: str, laugh: list, other: list) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = np.arange(-PROFILE, PROFILE + 1)
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    out = {}
    for arr, label, color in [
        (laugh, "last word before a laugh", "#d9822b"),
        (other, "sentence end, no laugh", "#8a8f98"),
    ]:
        a = np.array(arr)
        m = np.nanmean(a, 0)
        se = np.nanstd(a, 0) / np.sqrt(np.sum(~np.isnan(a), 0))
        ax.plot(x, m, color=color, label=f"{label} (n={len(a)})")
        ax.fill_between(x, m - 1.96 * se, m + 1.96 * se, color=color, alpha=0.2, lw=0)
        out[label] = {"n": len(a), "mean": m.tolist()}
    ax.axvline(0, color="#444", lw=0.6)
    ax.set_xlabel("words from the mark (0 = last word before the laugh / the sentence end)")
    ax.set_ylabel("word surprise (z within set)")
    ax.legend(fontsize=7, frameon=False)
    ax.set_title(f"{source}: surprise around laughs", fontsize=9)
    fig.tight_layout()
    fig.savefig(outdir / f"profile_{source}.png", dpi=150)
    plt.close(fig)
    return out


def _figure(outdir: Path, source: str, rows, y, X, names) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    show = [
        "s_mean",
        "s_max",
        "s_last",
        "a_mean",
        "gain",
        "fun_in",
        "drop_after",
        "n_words",
        "hist",
    ]
    fig, axes = plt.subplots(1, len(show), figsize=(2.0 * len(show), 2.6))
    for ax, k in zip(axes, show, strict=True):
        v = X[:, names.index(k)]
        lo, hi = np.percentile(v, [1, 99])
        bins = np.linspace(lo, hi, 30)
        ax.hist(v[~y], bins=bins, density=True, alpha=0.55, color="#8a8f98", label="no laugh")
        ax.hist(v[y], bins=bins, density=True, alpha=0.55, color="#d9822b", label="laugh")
        ax.set_title(f"{k}\nAUC {auc(y, v):.2f}", fontsize=8)
        ax.tick_params(labelsize=6)
        ax.set_yticks([])
    axes[0].legend(fontsize=6, frameon=False)
    fig.suptitle(f"{source}: laugh lines vs other lines", fontsize=9)
    fig.tight_layout()
    fig.savefig(outdir / f"features_{source}.png", dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("cmd", choices=["score", "eval"])
    p.add_argument("--out", required=True)
    p.add_argument("--standup", help="folder of StandUp4AI word CSVs")
    p.add_argument("--ted", help="TED transcripts.csv")
    p.add_argument("--standup-n", type=int, default=0, help="random sets to use (0: all)")
    p.add_argument("--ted-n", type=int, default=100)
    p.add_argument("--model", help="local folder or Hugging Face id of a causal LM")
    p.add_argument("--max-context", type=int, default=1024)
    p.add_argument("--stride", type=int, default=768)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args(argv)
    {"score": cmd_score, "eval": cmd_eval}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
