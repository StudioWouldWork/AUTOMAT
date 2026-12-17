"""Longer run of an arm (A: published weights trained on; B: plus the compressor's messages as added inputs),
checkpointed, with a learning-rate decay over the last DECAY fraction, held-in evals on two fixed sets.
PRIORS206=path reads an O3-stream extraction's 206-column priors through a remapping view (prepE.py).
usage (cwd fx2-cmix-T, PYTHONPATH=.): python ../train/train3.py DATA_DIR ARM STEPS LR OUT_PREFIX [EXTRA_LR]
env: EPOCHS, CK (checkpoint every CK steps), EV (eval every EV steps), DECAY, RESUME=1"""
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
CK = int(os.environ.get("CK", 100)); EV = int(os.environ.get("EV", 50)); DECAY = float(os.environ.get("DECAY", 0.2))
dev = torch.device("cuda"); torch.manual_seed(0)
model, _ = load(os.environ.get("TFW", "../work/tf.weights"))
L = CollatedArticlesDataLoader(tokens_filename=f"{d}/t.uint8", priors_filename=f"{d}/p.float16",
    article_boundaries_filename=f"{d}/b.int32", mmap=True, epochs=int(os.environ.get("EPOCHS", 4)), micro_batch_tokens=MB,
    gradient_accumulation_steps=GA, max_article_tokens=MB, max_merge_tokens=None, device=dev, rank=0, world_size=1)
if os.environ.get("PRIORS206"):
    class Remap:
        def __init__(self, path, n): self.m = np.memmap(path, dtype=np.float16, mode="r", shape=(n, 206))
        def __getitem__(self, sl):
            q = np.asarray(self.m[sl, 1:]).astype(np.float32); q /= q.sum(1, keepdims=True); return q.astype(np.float16)
    object.__setattr__(L, "_priors", Remap(os.environ["PRIORS206"], len(L._tokens)))
if os.environ.get("PRIORS205"):  # a complete 205-column extraction, longer than the trimmed token file
    object.__setattr__(L, "_priors", np.memmap(os.environ["PRIORS205"], dtype=np.float16, mode="r", shape=(len(L._tokens), 205)))
starts = L.article_starts
FEAT = {"cur": None}; extra = None
if arm == "B":
    feat = np.fromfile(f"{d}/f.uint32", dtype=np.uint32)
    D = model.cfg.d_model
    extra = torch.nn.ModuleList([torch.nn.Embedding(n, D) for n in (206, 8, 206, 64)]).to(dev)
    for e in extra: torch.nn.init.zeros_(e.weight)
    if os.environ.get("INIT_B"):  # start from an earlier arm-B checkpoint
        c = torch.load(os.environ["INIT_B"], map_location=dev); model.load_state_dict(c["model"]); extra.load_state_dict(c["extra"])
    orig = model.embedding.forward
    def fwd(x, initialize_scales):
        y = orig(x, initialize_scales); f = FEAT["cur"]
        return y + (extra[0](f & 255) + extra[1]((f >> 8) & 7) + extra[2]((f >> 11) & 255) + extra[3]((f >> 19) & 63)).to(y.dtype)
    model.embedding.forward = fwd
    def feats_for(articles):
        v = np.zeros(MB, dtype=np.int64); p = 0
        for a in articles:
            s, e = int(starts[a]), int(starts[a + 1]); n = e - s - 1; v[p:p + n] = feat[s:e - 1]; p += n
        return torch.from_numpy(v).view(1, -1).to(dev)
else:
    feats_for = lambda articles: None
def fwd_mb(arts, mb):
    FEAT["cur"] = feats_for(arts)
    return model(input_tokens=mb.input_tokens, priors=mb.priors, loss_mask=mb.loss_mask, output_tokens=mb.output_tokens,
                 cumulative_sequence_lengths=mb.cumulative_sequence_lengths, override_window_size=None)
na = len(starts) - 1
EVS = {"first1878": [a for a in range(min(1878, na)) if starts[a + 1] - starts[a] > 1],
       "every200": [a for a in range(0, na, 200) if starts[a + 1] - starts[a] > 1]}
def eval_loss():
    model.eval(); r = {}
    with torch.no_grad():
        for k, ev in EVS.items():
            tot, cnt = 0.0, 0
            for arts, mb in L.iter_micro_batches(ev):
                tot += fwd_mb(arts, mb).item(); cnt += mb.loss_mask.long().sum().item()
            r[k] = tot / cnt
    model.train(); return r
step0 = 0
if os.environ.get("RESUME") and os.path.exists(f"{out}_ck.pt"):
    c = torch.load(f"{out}_ck.pt", map_location=dev); model.load_state_dict(c["model"]); step0 = c["step"]
    if extra is not None: extra.load_state_dict(c["extra"])
    print("resumed at step", step0, flush=True)
r0 = eval_loss(); print(f"arm {arm} step {step0} eval", " ".join(f"{k} {v:.5f}" for k, v in r0.items()), flush=True)
opt = make_optimizers(model, OptimizerConfig(learning_rate_multiplier_schedule=lambda f: 1.0 if f < 1 - DECAY else max(0.1, (1 - f) / DECAY),
    second_order_config=MuonConfig(base_learning_rate=lr, weight_decay=0.1, momentum=0.95, adjust_lr_fn="match_rms_adamw"),
    adamw_config=AdamWConfig(base_learning_rate=lr, weight_decay=0.01, betas=(0.95, 0.99))))
xopt = torch.optim.Adam(extra.parameters(), lr=xlr, betas=(0.9, 0.99)) if extra is not None else None
groups = (g for perm in L._permutations for g in L._iter_batch_article_groups(perm))
for _ in range(step0): next(groups)
def save_ck(step):
    c = {"model": model.state_dict(), "step": step}
    if extra is not None: c["extra"] = extra.state_dict()
    torch.save(c, f"{out}_ck.tmp"); os.replace(f"{out}_ck.tmp", f"{out}_ck.pt")
    if os.environ.get("CKKEEP"): torch.save(c, f"{out}_s{step}.pt")
t0 = time.time(); ntok = 0
for step in range(step0 + 1, steps + 1):
    frac = (step - 1) / steps
    opt.update_learning_rate_schedule(fraction_done=frac)
    if xopt:
        for g in xopt.param_groups: g["lr"] = xlr * (1.0 if frac < 1 - DECAY else max(0.1, (1 - frac) / DECAY))
    tl, tc = 0.0, 0
    for arts in next(groups):
        mb = L._make_micro_batch(arts); l = fwd_mb(arts, mb)
        tl += l.detach(); tc += mb.loss_mask.long().sum(); (l / GA).backward(); ntok += mb.input_tokens.numel()
    opt.step(); opt.zero_grad()
    if xopt: xopt.step(); xopt.zero_grad()
    if step % 10 == 0: print(f"step {step} loss {(tl/tc).item():.5f} tok/s {ntok/(time.time()-t0):.0f}", flush=True)
    if step % EV == 0 or step == steps:
        r = eval_loss(); print(f"eval step {step}", " ".join(f"{k} {v:.5f} ({100*(v/r0[k]-1):+.3f}%)" for k, v in r.items()), flush=True)
    if step % CK == 0 or step == steps: save_ck(step)
torch.save({"model": model.state_dict(), "extra": extra.state_dict() if extra is not None else None}, f"{out}.pt")
print("done", flush=True)
