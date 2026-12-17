"""article order test on ~30 MB: the same set of pages in (a) the authors' order, (b) enwik9's original order,
(c) a greedy min-hash chain (each next page = most similar unused page by 64 min-hashes over word 4-shingles,
searched among candidates sharing a band bucket, else the next page in the authors' order)."""
import sys, re, numpy as np, zlib
src = sys.argv[1]; start_frac = float(sys.argv[2]); size = int(sys.argv[3])
R = open(f"{src}/.main_reordered", "rb").read()
P = R.split(b"  <page>\n")[1:]; P = [b"  <page>\n" + p for p in P]
offs = np.cumsum([0] + [len(p) for p in P]); i0 = int(np.searchsorted(offs, start_frac * offs[-1]))
sel = []; tot = 0
while tot < size: sel.append(i0); tot += len(P[i0]); i0 += 1
M = open(f"{src}/.main", "rb").read()
pos = {}  # original position via the page's <id>
idre = re.compile(rb"<id>(\d+)</id>")
for k in sel: pos[k] = M.find(P[k][:200])
a = b"".join(P[k] for k in sel)
b = b"".join(P[k] for k in sorted(sel, key=lambda k: pos[k]))
NH = 64; rng = np.random.default_rng(1); A_ = rng.integers(1, 2**61 - 1, NH, dtype=np.int64); B_ = rng.integers(0, 2**61 - 1, NH, dtype=np.int64)
def sig(t):
    w = t.split(); sh = {zlib.crc32(b" ".join(w[j:j+4])) for j in range(max(1, len(w) - 3))}
    x = np.array(sorted(sh), dtype=np.int64)
    return ((x[:, None] * A_[None, :] + B_[None, :]) % (2**61 - 1)).min(0)
S = {k: sig(P[k]) for k in sel}
bands = {}
for k in sel:
    for bnd in range(16):
        bands.setdefault((bnd, S[k][bnd*4:bnd*4+4].tobytes()), []).append(k)
used = set(); order = []; cur = sel[0]
rest = list(sel)
while True:
    order.append(cur); used.add(cur)
    if len(order) == len(sel): break
    cands = set()
    for bnd in range(16):
        for k in bands[(bnd, S[cur][bnd*4:bnd*4+4].tobytes())]:
            if k not in used: cands.add(k)
    if cands:
        cur = max(sorted(cands), key=lambda k: (S[k] == S[cur]).sum())
    else:
        cur = next(k for k in rest if k not in used)
c = b"".join(P[k] for k in order)
for n, d in (("authors", a), ("original", b), ("minhash", c)): open(n, "wb").write(d)
print("pages", len(sel), "bytes", len(a), len(b), len(c))
