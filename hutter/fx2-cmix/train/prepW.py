"""training dir over the -fwrapv extraction (205 symbols, no remap): t.uint8, b.int32 (article starts after the separator),
p.float16 -> the extraction's probs (symlink, made when it is complete)"""
import sys, os, numpy as np
src, d = sys.argv[1], sys.argv[2]; os.makedirs(d, exist_ok=True)
SEP = bytes([0x08,0x08,0x25,0xac,0x65,0x27,0x05,0x08,0x08,0x08,0x08,0x25,0xac,0x68,0x27])
t = np.fromfile(f"{src}/ppmd-bytes.uint8", dtype=np.uint8); print("tokens", len(t), "max", t.max(), "symbols", len(np.unique(t)))
s_ = t.tobytes(); starts = [0]; i = s_.find(SEP)
while i >= 0: starts.append(i + 15); i = s_.find(SEP, i + 1)
n = starts[-1]; print("last article end", n, "of", len(t))
t[:n].tofile(f"{d}/t.uint8"); np.array(starts, dtype=np.int32).tofile(f"{d}/b.int32"); print("articles", len(starts) - 1)
