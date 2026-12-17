"""loss of the published weights on chosen articles, with a chosen split length. usage: evalchk.py DATA MB SEL(first:K|every:K)"""
import os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from load_ref import load
from pysrc.data import CollatedArticlesDataLoader
D, MB, sel = sys.argv[1], int(sys.argv[2]), sys.argv[3]
model, _ = load(os.environ.get("TFW", "../work/tf.weights"))
L = CollatedArticlesDataLoader(tokens_filename=f"{D}/t.uint8", priors_filename=f"{D}/p.float16",
    article_boundaries_filename=f"{D}/b.int32", mmap=True, epochs=1, micro_batch_tokens=MB, gradient_accumulation_steps=1,
    max_article_tokens=MB, max_merge_tokens=None, device=torch.device("cuda"), rank=0, world_size=1)
if os.environ.get("PRIORS205"):
    object.__setattr__(L, "_priors", np.memmap(os.environ["PRIORS205"], dtype=np.float16, mode="r", shape=(len(L._tokens), 205)))
s = L.article_starts; na = len(s) - 1; k, K = sel.split(":"); K = int(K)
arts = [a for a in (range(min(K, na)) if k == "first" else range(0, na, K)) if s[a + 1] - s[a] > 1]
tot = cnt = 0.0
with torch.no_grad():
    for a_, mb in L.iter_micro_batches(arts):
        tot += model(input_tokens=mb.input_tokens, priors=mb.priors, loss_mask=mb.loss_mask, output_tokens=mb.output_tokens,
              cumulative_sequence_lengths=mb.cumulative_sequence_lengths).item(); cnt += mb.loss_mask.sum().item()
print(f"{D} MB {MB} {sel}: articles {len(arts)} tokens {int(cnt)} loss {tot/cnt:.5f} nats/byte", flush=True)
