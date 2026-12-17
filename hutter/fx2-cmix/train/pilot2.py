"""Pilot 2, two arms on the same data, steps and learning rate:
  A  continued training of the published weights
  B  the same, plus the compressor's own messages as extra inputs (match model's expected token and
     length, line type, title hash; train/feat.c), added to the token embedding through zero-initialised
     tables, so B starts exactly at A's starting point.
Reports held-in loss (nats/byte) before and after on a fixed set of articles (every 40th).
usage (cwd fx2-cmix-T, PYTHONPATH=.): python ../train/pilot2.py DATA_DIR ARM STEPS LR OUT_PREFIX [EXTRA_LR]"""
import os, sys, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("WANDB_MODE", "disabled")
from load_ref import load
from pysrc.data import CollatedArticlesDataLoader
from pysrc.optimizer import AdamWConfig, MuonConfig, OptimizerConfig, make_optimizers
from pysrc.export_weights import export_weights

d, arm, steps, lr, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
xlr = float(sys.argv[6]) if len(sys.argv) > 6 else 3e-3
MB = int(os.environ.get("MB", 16384)); GA = int(os.environ.get("GA", 64))
dev = torch.device("cuda")
torch.manual_seed(0)
model, _ = load(os.environ.get("TFW", "../work/tf.weights"))
L = CollatedArticlesDataLoader(tokens_filename=f"{d}/t.uint8", priors_filename=f"{d}/p.float16",
    article_boundaries_filename=f"{d}/b.int32", mmap=True, epochs=int(os.environ.get('EPOCHS', 4)), micro_batch_tokens=MB,
    gradient_accumulation_steps=GA, max_article_tokens=MB, max_merge_tokens=None, device=dev, rank=0, world_size=1)
starts = L.article_starts
FEAT = {"cur": None}
extra = None
if arm == "B":
    feat = np.fromfile(f"{d}/f.uint32", dtype=np.uint32)
    D = model.cfg.d_model
    extra = torch.nn.ModuleList([torch.nn.Embedding(n, D) for n in (206, 8, 206, 64)]).to(dev)
    for e in extra: torch.nn.init.zeros_(e.weight)
    orig = model.embedding.forward
    def fwd(x, initialize_scales):
        y = orig(x, initialize_scales)
        f = FEAT["cur"]
        z = extra[0](f & 255) + extra[1]((f >> 8) & 7) + extra[2]((f >> 11) & 255) + extra[3]((f >> 19) & 63)
        return y + z.to(y.dtype)
    model.embedding.forward = fwd
    def feats_for(articles):
        v = np.zeros(MB, dtype=np.int64); p = 0
        for a in articles:
            s, e = int(starts[a]), int(starts[a + 1]); n = e - s - 1
            v[p:p + n] = feat[s:e - 1]; p += n
        return torch.from_numpy(v).view(1, -1).to(dev)
else:
    feats_for = lambda articles: None

def fwd_mb(arts, mb):
    FEAT["cur"] = feats_for(arts)
    return model(input_tokens=mb.input_tokens, priors=mb.priors, loss_mask=mb.loss_mask, output_tokens=mb.output_tokens,
                 cumulative_sequence_lengths=mb.cumulative_sequence_lengths, override_window_size=None)

na = len(starts) - 1
ev = [a for a in range(0, na, 40) if starts[a + 1] - starts[a] > 1]
def eval_loss():
    model.eval(); tot, cnt = 0.0, 0
    with torch.no_grad():
        for arts, mb in L.iter_micro_batches(ev):
            tot += fwd_mb(arts, mb).item(); cnt += mb.loss_mask.long().sum().item()
    model.train(); return tot / cnt, cnt

l0, n0 = eval_loss(); print(f"arm {arm} eval articles {len(ev)} tokens {n0} loss before {l0:.5f} nats/byte", flush=True)
opt = make_optimizers(model, OptimizerConfig(learning_rate_multiplier_schedule=lambda f: 1.0,
    second_order_config=MuonConfig(base_learning_rate=lr, weight_decay=0.1, momentum=0.95, adjust_lr_fn="match_rms_adamw"),
    adamw_config=AdamWConfig(base_learning_rate=lr, weight_decay=0.01, betas=(0.95, 0.99))))
xopt = torch.optim.Adam(extra.parameters(), lr=xlr, betas=(0.9, 0.99)) if extra is not None else None
# training batches, in a fixed shuffled order (same for both arms): reuse the loader's own batching
groups = (g for perm in L._permutations for g in L._iter_batch_article_groups(perm))
t0 = time.time(); ntok = 0
for step in range(1, steps + 1):
    opt.update_learning_rate_schedule(fraction_done=0.0)
    tl, tc = 0.0, 0
    for arts in next(groups):
        mb = L._make_micro_batch(arts)
        l = fwd_mb(arts, mb)
        tl += l.detach(); tc += mb.loss_mask.long().sum(); (l / GA).backward(); ntok += mb.input_tokens.numel()
    opt.step(); opt.zero_grad()
    if xopt: xopt.step(); xopt.zero_grad()
    print(f"step {step} loss {(tl/tc).item():.5f} tok/s {ntok/(time.time()-t0):.0f} mem {torch.cuda.max_memory_allocated()/2**30:.1f}GB", flush=True)
    if step % 20 == 0 or step == steps:
        l1, _ = eval_loss(); print(f"eval step {step} loss {l1:.5f} nats/byte (change {100*(l1/l0-1):+.3f}%)", flush=True)
if arm == "A":
    torch.save(model.state_dict(), f"{out}.pt"); export_weights(model, f"{out}.bin"); print("exported", f"{out}.bin")
else:
    torch.save({"extra": extra.state_dict(), "model": model.state_dict()}, f"{out}.pt")
    nx = sum(p.numel() for p in extra.parameters()); print(f"extra params {nx}")
