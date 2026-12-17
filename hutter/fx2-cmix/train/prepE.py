"""a training dir over all extracted tokens of an O3-stream extraction without copying its priors:
t.uint8 (remapped to 205 symbols), b.int32, and p.float16 as a sparse placeholder of the right size;
train3.py reads the real 206-column priors through a remapping view (env PRIORS206).  usage: prepE.py SRC OUT"""
import sys, os, numpy as np
src, d = sys.argv[1], sys.argv[2]; os.makedirs(d, exist_ok=True)
SEP = bytes([0x08,0x08,0x25,0xac,0x65,0x27,0x05,0x08,0x08,0x08,0x08,0x25,0xac,0x68,0x27])
rows = os.path.getsize(f"{src}/ppmd-probs.float16") // (2 * 206)
tok = np.fromfile(f"{src}/ppmd-bytes.uint8", dtype=np.uint8, count=rows)
t = tok.copy(); t[t > 0] -= 1; del tok
s_ = t.tobytes(); starts = [0]; i = s_.find(SEP)
while i >= 0:
    if i + 15 <= rows: starts.append(i + 15)
    i = s_.find(SEP, i + 1)
n = starts[-1]; t[:n].tofile(f"{d}/t.uint8"); np.array(starts, dtype=np.int32).tofile(f"{d}/b.int32")
with open(f"{d}/p.float16", "wb") as f: f.truncate(n * 205 * 2)
print("rows", rows, "tokens", n, "articles", len(starts) - 1)
