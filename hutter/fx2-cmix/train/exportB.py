"""arm-B checkpoint -> base weights (.bin, for weights_compress) + added tables (.extra, float32 [484][192])"""
import os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from load_ref import load
from pysrc.export_weights import export_weights
ck, out = sys.argv[1], sys.argv[2]
model, _ = load("../work/tf.weights"); c = torch.load(ck, map_location="cuda"); model.load_state_dict(c["model"])
export_weights(model, f"{out}.bin")
if c.get("extra") is None: print("no extra (arm A)"); sys.exit(0)
x = [c["extra"][f"{i}.weight"].float().cpu().numpy() for i in range(4)]
a = np.concatenate(x, 0).astype(np.float32); assert a.shape == (484, 192); a.tofile(f"{out}.extra")
print("extra rows", a.shape, "absmax", np.abs(a).max(), "rms per table", [float(np.sqrt((t**2).mean())) for t in x])
