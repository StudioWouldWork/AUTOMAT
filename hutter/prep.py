"""Reversible transforms in front of ac2. Everything the decoder needs is inside the output stream.

  prep.py fwd MODE in out     MODE: reorder | dict-pays | dict-top | reorder+dict-pays ...
  prep.py inv in out

reorder: choose what to read. Pages (<page>...</page>) are put in an order where each page
  follows the one most like it (min-hash over word pairs, greedy chain), so a context mixer
  meets related text together. The permutation is stored in the stream.
dict-pays: keep-what-pays dictionary. A word gets a code only if the bytes it is estimated to
  save across its uses exceed what its dictionary entry costs (MDL). dict-top: the N most
  frequent words, the plain dictionary, with N equal to the number of codes.
"""

from __future__ import annotations

import re
import struct
import sys
import zlib
from collections import Counter

MAGIC = b"AP1"


# ---------- reorder ----------
def split_pages(d: bytes) -> tuple[bytes, list[bytes], bytes]:
    starts = [m.start() for m in re.finditer(rb"  <page>", d)]
    if not starts:
        return d, [], b""
    head = d[: starts[0]]
    pages = []
    for i, s in enumerate(starts):
        e = starts[i + 1] if i + 1 < len(starts) else len(d)
        pages.append(d[s:e])
    # the last page may run into a trailer (</mediawiki> or a cut): keep it as is, it is a page
    return head, pages, b""


def signature(page: bytes, k: int = 24) -> tuple[int, ...]:
    words = re.findall(rb"[A-Za-z]{3,}", page[:20000].lower())
    pairs = {zlib.crc32(words[i] + b" " + words[i + 1]) for i in range(len(words) - 1)}
    if not pairs:
        return tuple([0] * k)
    return tuple(min((h * (2 * j + 1) + j * 0x9E3779B1) & 0xFFFFFFFF for h in pairs) for j in range(k))


def chain_order(sigs: list[tuple[int, ...]]) -> list[int]:
    """Greedy: from page 0, go to the unvisited page sharing most min-hash values (LSH buckets
    keep it near linear); no candidate: the next unvisited page in the original order."""
    n = len(sigs)
    k = len(sigs[0]) if n else 0
    bands = []
    for b in range(0, k, 2):
        idx: dict[tuple[int, ...], list[int]] = {}
        for i, s in enumerate(sigs):
            idx.setdefault(s[b : b + 2], []).append(i)
        bands.append(idx)
    seen = [False] * n
    order = []
    nxt = 0
    cur = 0
    for _ in range(n):
        seen[cur] = True
        order.append(cur)
        best, bestv = -1, 0
        cand: Counter[int] = Counter()
        for bi, b in enumerate(range(0, k, 2)):
            for j in bands[bi].get(sigs[cur][b : b + 2], ()):
                if not seen[j]:
                    cand[j] += 1
        for j, v in cand.items():
            if v > bestv or (v == bestv and j < best):
                best, bestv = j, v
        if best < 0 or bestv < 2:
            while nxt < n and seen[nxt]:
                nxt += 1
            if nxt >= n:
                break
            best = nxt
        cur = best
    return order


def reorder_fwd(d: bytes) -> bytes:
    head, pages, tail = split_pages(d)
    order = chain_order([signature(p) for p in pages]) if pages else []
    # permutation as deltas from the previous index, zigzag varints, then zlib
    perm = bytearray()
    prev = -1
    for i in order:
        dlt = i - prev - 1
        z = (dlt << 1) ^ (dlt >> 63)
        while z >= 128:
            perm.append((z & 127) | 128)
            z >>= 7
        perm.append(z)
        prev = i
    permz = zlib.compress(bytes(perm), 9)
    body = head + b"".join(pages[i] for i in order) + tail
    return b"R" + struct.pack("<II", len(order), len(permz)) + permz + body


def reorder_inv(s: bytes) -> bytes:
    n, lp = struct.unpack("<II", s[1:9])
    perm = zlib.decompress(s[9 : 9 + lp])
    body = s[9 + lp :]
    order, prev, i = [], -1, 0
    for _ in range(n):
        z, sh = 0, 0
        while True:
            c = perm[i]
            i += 1
            z |= (c & 127) << sh
            sh += 7
            if c < 128:
                break
        dlt = (z >> 1) ^ -(z & 1)
        prev = prev + dlt + 1
        order.append(prev)
    head, pages, tail = split_pages(body)
    out = [b""] * n
    for pos, orig in enumerate(order):
        out[orig] = pages[pos]
    return head + b"".join(out) + tail


# ---------- dictionary ----------
WORD = re.compile(rb"[A-Za-z]{2,}")


def dict_fwd(d: bytes, mode: str) -> bytes:
    free = [b for b in range(256) if b not in set(d)]
    if len(free) < 4:
        return b"N" + d
    n1 = min(8, len(free) // 4)  # one-byte codes
    ones, prefixes = free[:n1], free[n1:]
    ncodes = n1 + len(prefixes) * 256
    cnt = Counter(WORD.findall(d))

    def codelen(rank: int) -> int:
        return 1 if rank < n1 else 2

    if mode == "top":
        words = [w for w, _ in cnt.most_common(ncodes)]
    else:
        # MDL: an entry pays if its uses save more than it costs. Saved: (len - code) bytes per use,
        # at the mixer's rate for word tails (~0.25 of a raw byte); cost: the entry, len + 1 bytes
        # at ~0.4 of a raw byte once compressed.
        scored = []
        for w, c in cnt.items():
            gain = c * (len(w) - 2) * 0.25 - (len(w) + 1) * 0.4
            if gain > 0:
                scored.append((-c * (len(w) - 1), w))
        scored.sort()
        words = [w for _, w in scored[:ncodes]]
        # the shortest codes to the biggest earners
    code = {}
    for r, w in enumerate(words):
        code[w] = bytes([ones[r]]) if r < n1 else bytes([prefixes[(r - n1) >> 8], (r - n1) & 255])
    out = WORD.sub(lambda m: code.get(m.group(0), m.group(0)), d)
    hdr = b"D" + struct.pack("<II", len(free), len(words)) + bytes(free) + b"\n".join(words) + b"\n"
    return hdr + out


def dict_inv(s: bytes) -> bytes:
    nf, nw = struct.unpack("<II", s[1:9])
    free = list(s[9 : 9 + nf])
    p = 9 + nf
    words = []
    for _ in range(nw):
        e = s.index(b"\n", p)
        words.append(s[p:e])
        p = e + 1
    n1 = min(8, nf // 4)
    ones, prefixes = free[:n1], free[n1:]
    onemap = {b: i for i, b in enumerate(ones)}
    premap = {b: i for i, b in enumerate(prefixes)}
    out = bytearray()
    body = s[p:]
    i = 0
    while i < len(body):
        c = body[i]
        if c in onemap and onemap[c] < len(words):
            out += words[onemap[c]]
            i += 1
        elif c in premap:
            out += words[n1 + (premap[c] << 8) + body[i + 1]]
            i += 2
        else:
            out.append(c)
            i += 1
    return bytes(out)


def fwd(mode: str, d: bytes) -> bytes:
    for step in mode.split("+"):
        if step == "reorder":
            d = reorder_fwd(d)
        elif step in ("dict-pays", "dict-top"):
            d = dict_fwd(d, "top" if step == "dict-top" else "pays")
        else:
            raise SystemExit(f"unknown step {step}")
        d = MAGIC + d
    return d


def inv(d: bytes) -> bytes:
    while d.startswith(MAGIC):
        d = d[len(MAGIC) :]
        t = d[:1]
        d = reorder_inv(d) if t == b"R" else dict_inv(d) if t == b"D" else d[1:]
    return d


if __name__ == "__main__":
    if sys.argv[1] == "fwd":
        data = open(sys.argv[3], "rb").read()
        open(sys.argv[4], "wb").write(fwd(sys.argv[2], data))
    else:
        open(sys.argv[3], "wb").write(inv(open(sys.argv[2], "rb").read()))
