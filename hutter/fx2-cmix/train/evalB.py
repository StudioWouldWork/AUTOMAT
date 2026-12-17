"""loss of an arm-B checkpoint (model + extra tables) on chosen articles. usage: evalB.py DATA MB SEL CKPT"""
import os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from load_ref import load
from pysrc.data import CollatedArticlesDataLoader
D, MB, sel, ck = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
dev = torch.device("cuda"); model, _ = load("../work/tf.weights"); c = torch.load(ck, map_location=dev)
model.load_state_dict(c["model"]); D_ = model.cfg.d_model
extra = torch.nn.ModuleList([torch.nn.Embedding(n, D_) for n in (206, 8, 206, 64)]).to(dev); extra.load_state_dict(c["extra"])
feat = np.fromfile(f"{D}/f.uint32", dtype=np.uint32); F = {}
orig = model.embedding.forward
def fwd(x, initialize_scales):
    y = orig(x, initialize_scales); f = F["c"]
    return y + (extra[0](f & 255) + extra[1]((f >> 8) & 7) + extra[2]((f >> 11) & 255) + extra[3]((f >> 19) & 63)).to(y.dtype)
model.embedding.forward = fwd
L = CollatedArticlesDataLoader(tokens_filename=f"{D}/t.uint8", priors_filename=f"{D}/p.float16",
    article_boundaries_filename=f"{D}/b.int32", mmap=True, epochs=1, micro_batch_tokens=MB, gradient_accumulation_steps=1,
    max_article_tokens=MB, max_merge_tokens=None, device=dev, rank=0, world_size=1)
s = L.article_starts; na = len(s) - 1; k, K = sel.split(":"); K = int(K)
arts = [a for a in (range(min(K, na)) if k == "first" else range(0, na, K)) if s[a + 1] - s[a] > 1]
tot = cnt = 0.0; model.eval()
with torch.no_grad():
    for a_, mb in L.iter_micro_batches(arts):
        v = np.zeros(MB, dtype=np.int64); p = 0
        for a in a_:
            n = int(s[a + 1]) - int(s[a]) - 1; v[p:p + n] = feat[int(s[a]):int(s[a + 1]) - 1]; p += n
        F["c"] = torch.from_numpy(v).view(1, -1).to(dev)
        tot += model(input_tokens=mb.input_tokens, priors=mb.priors, loss_mask=mb.loss_mask, output_tokens=mb.output_tokens,
              cumulative_sequence_lengths=mb.cumulative_sequence_lengths).item(); cnt += mb.loss_mask.sum().item()
print(f"B {D} MB {MB} {sel}: articles {len(arts)} tokens {int(cnt)} loss {tot/cnt:.5f} nats/byte", flush=True)
