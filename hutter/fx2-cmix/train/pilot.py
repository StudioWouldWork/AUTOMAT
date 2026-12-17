"""Pilot: fine-tune the published transformer on a prefix of the training data, export it in
the compressor's weight format, and report loss and throughput.
usage (cwd fx2-cmix-T, PYTHONPATH=.): python ../train/pilot.py DATA_DIR N_TOKENS STEPS LR OUT_PREFIX"""
import os, sys, time, math, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("WANDB_MODE", "disabled")
from load_ref import load
from pysrc.data import CollatedArticlesDataLoader
from pysrc.optimizer import AdamWConfig, MuonConfig, OptimizerConfig, make_optimizers
from pysrc.export_weights import export_weights

data_dir, n_tok, steps, lr, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
MB = int(os.environ.get("MB", 2**16)); GA = int(os.environ.get("GA", 16))

SEP = bytes([0x08,0x08,0x25,0xac,0x65,0x27,0x05,0x08,0x08,0x08,0x08,0x25,0xac,0x68,0x27])
def prefix_files(n):
    """our enwik9 stream has 206 symbols: the block header's length byte 0x00 occurs once and is not
    in the 205-symbol vocabulary the transformer was trained on (it sits at index 0). Drop it:
    tokens above 0 shift down by one, its prior column is removed and the priors renormalised.
    Article boundaries are the ends of the encoded separator, found in the remapped tokens."""
    d = f"{out}_data"; os.makedirs(d, exist_ok=True)
    tok = np.memmap(f"{data_dir}/ppmd-bytes.uint8", dtype=np.uint8, mode="r")
    V = 206
    pri = np.memmap(f"{data_dir}/ppmd-probs.float16", dtype=np.float16, mode="r")
    n = min(n, len(tok), len(pri) // V)
    t = np.asarray(tok[:n]).astype(np.int16); t = np.where(t > 0, t - 1, 0).astype(np.uint8)
    starts = [0]; s_ = bytes(t); i = s_.find(SEP)
    while i >= 0: starts.append(i + 15); i = s_.find(SEP, i + 1)
    n = starts[-1]; b = np.array(starts, dtype=np.int32)
    t[:n].tofile(f"{d}/t.uint8")
    with open(f"{d}/p.float16", "wb") as f:
        for a in range(0, n, 1 << 20):
            z = min(n, a + (1 << 20))
            q = np.asarray(pri[a * V: z * V]).reshape(-1, V).astype(np.float32)
            q = np.delete(q, 0, axis=1); q /= q.sum(1, keepdims=True)
            q.astype(np.float16).tofile(f)
    b.tofile(f"{d}/b.int32")
    print("articles", len(b) - 1, flush=True)
    return d, n

d, n = prefix_files(n_tok)
print("tokens", n, flush=True)
dev = torch.device("cuda")
model, _ = load(os.environ.get("TFW", "../work/tf.weights"))
def loader(epochs):
    return CollatedArticlesDataLoader(tokens_filename=f"{d}/t.uint8", priors_filename=f"{d}/p.float16",
        article_boundaries_filename=f"{d}/b.int32", mmap=True, epochs=epochs, micro_batch_tokens=MB,
        gradient_accumulation_steps=GA, max_article_tokens=MB, max_merge_tokens=None, device=dev, rank=0, world_size=1)

def run_loss(m, batches):
    tot, cnt = 0.0, 0
    with torch.no_grad():
        for i, batch in enumerate(loader(1)):
            if i >= batches: break
            for mb in batch.micro_batches:
                l = m(input_tokens=mb.input_tokens, priors=mb.priors, loss_mask=mb.loss_mask, output_tokens=mb.output_tokens,
                      cumulative_sequence_lengths=mb.cumulative_sequence_lengths, override_window_size=None)
                tot += l.item(); cnt += mb.loss_mask.long().sum().item()
    return tot / cnt

model.eval(); l0 = run_loss(model, 2); print(f"loss before {l0:.5f} nats/byte", flush=True)
model.train()
opt = make_optimizers(model, OptimizerConfig(learning_rate_multiplier_schedule=lambda f: 1.0,
    second_order_config=MuonConfig(base_learning_rate=lr, weight_decay=0.1, momentum=0.95, adjust_lr_fn="match_rms_adamw"),
    adamw_config=AdamWConfig(base_learning_rate=lr, weight_decay=0.01, betas=(0.95, 0.99))))
t0 = time.time(); ntok = 0; step = 0
data = loader(1000)
for batch in data:
    if step >= steps: break
    opt.update_learning_rate_schedule(fraction_done=0.0)
    tl, tc = 0.0, 0
    for mb in batch.micro_batches:
        l = model(input_tokens=mb.input_tokens, priors=mb.priors, loss_mask=mb.loss_mask, output_tokens=mb.output_tokens,
                  cumulative_sequence_lengths=mb.cumulative_sequence_lengths, override_window_size=None)
        tl += l.detach(); tc += mb.loss_mask.long().sum(); (l / GA).backward(); ntok += mb.input_tokens.numel()
    opt.step(); opt.zero_grad(); step += 1
    print(f"step {step} loss {(tl/tc).item():.5f} tok/s {ntok/(time.time()-t0):.0f} mem {torch.cuda.max_memory_allocated()/2**30:.1f}GB", flush=True)
model.eval(); l1 = run_loss(model, 2); print(f"loss after {l1:.5f} nats/byte", flush=True)
torch.save(model.state_dict(), f"{out}.pt")
export_weights(model, f"{out}.bin")
print("exported", f"{out}.bin")
