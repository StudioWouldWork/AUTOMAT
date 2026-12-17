"""prefix of the extracted stream as a training data dir (remapping the O3 stream's extra 0x00 symbol, as pilot.py does)
usage: python prep2.py SRC_DIR N_TOKENS OUT_DIR"""
import sys, numpy as np, os
src, n, d = sys.argv[1], int(sys.argv[2]), sys.argv[3]; os.makedirs(d, exist_ok=True)
SEP = bytes([0x08,0x08,0x25,0xac,0x65,0x27,0x05,0x08,0x08,0x08,0x08,0x25,0xac,0x68,0x27])
tok = np.memmap(f"{src}/ppmd-bytes.uint8", dtype=np.uint8, mode="r"); V = 206
pri = np.memmap(f"{src}/ppmd-probs.float16", dtype=np.float16, mode="r")
n = min(n, len(tok), len(pri) // V)
t = np.asarray(tok[:n]).astype(np.int16); t = np.where(t > 0, t - 1, 0).astype(np.uint8)
starts = [0]; s_ = bytes(t); i = s_.find(SEP)
while i >= 0: starts.append(i + 15); i = s_.find(SEP, i + 1)
n = starts[-1]; t[:n].tofile(f"{d}/t.uint8"); np.array(starts, dtype=np.int32).tofile(f"{d}/b.int32")
with open(f"{d}/p.float16", "wb") as f:
    for a in range(0, n, 1 << 20):
        z = min(n, a + (1 << 20))
        q = np.asarray(pri[a * V: z * V]).reshape(-1, V).astype(np.float32)
        q = np.delete(q, 0, axis=1); q /= q.sum(1, keepdims=True); q.astype(np.float16).tofile(f)
print("tokens", n, "articles", len(starts) - 1)
