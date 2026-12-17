"""Rebuild the published transformer from its compressed weights file (tf.weights, FX2TFWC2)
as a PyTorch model, then re-export and check the export is bit-identical to the file.
usage (from fx2-cmix-T): .venv/bin/python ../train/load_ref.py ../work/tf.weights out.pt"""
import sys, numpy as np, torch
import functools, pysrc.model as _pm
_TC = _pm.TransformerConfig
@functools.wraps(_TC)
def _tc(*a, **k):
    k.setdefault("query_key_norm_gain", False)  # the shipped model predates this field (save_outputs.py: False)
    return _TC(*a, **k)
_pm.TransformerConfig = _tc
from pysrc.weights_compress import _read_compressed
from pysrc.export_weights import make_reference_config, export_weights, read_tensor_file
from pysrc.model import Transformer

def bf16_to_f32(bits): return torch.from_numpy(bits.astype(np.uint16).view(np.int16).copy()).view(torch.bfloat16).float()

def load(path, device="cuda"):
    t = _read_compressed(path)
    model = Transformer(make_reference_config()).to(device)
    sd = model.state_dict(); new = {}
    for key, v in sd.items():
        if key.endswith(".weight") and key[:-7] + ".quantize_weight.scale" in sd:
            q = torch.from_numpy(t[key + ".q"][1].astype(np.float32))
            s = bf16_to_f32(t[key + ".scale"][1])
            new[key] = (q * s.unsqueeze(-1)).to(device)
            new[key[:-7] + ".quantize_weight.scale"] = s.to(device)
        elif key.endswith(".quantize_weight.scale"):
            continue
        elif key in t:
            code, arr = t[key]
            new[key] = (bf16_to_f32(arr) if code == 1 else torch.from_numpy(arr.copy())).to(device).reshape(v.shape).to(v.dtype)
        else:
            raise KeyError(key)
    missing = set(sd) - set(new)
    assert not missing, missing
    model.load_state_dict(new)
    model.eval()
    return model, t

if __name__ == "__main__":
    model, t = load(sys.argv[1])
    export_weights(model, "reexport.bin")
    back = read_tensor_file("reexport.bin")
    bad = [k for k in t if not (back[k][0] == t[k][0] and np.array_equal(back[k][1], t[k][1]))]
    print("tensors", len(t), "mismatched", len(bad), bad[:5])
    torch.save(model.state_dict(), sys.argv[2])
