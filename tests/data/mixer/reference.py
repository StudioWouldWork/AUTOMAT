"""Reference answers for the coding tasks, so CI checks every expected output."""
# ruff: noqa

import datetime
import math


def roman(n):
    v = [
        (1000, "M"),
        (900, "CM"),
        (500, "D"),
        (400, "CD"),
        (100, "C"),
        (90, "XC"),
        (50, "L"),
        (40, "XL"),
        (10, "X"),
        (9, "IX"),
        (5, "V"),
        (4, "IV"),
        (1, "I"),
    ]
    s = ""
    for a, b in v:
        while n >= a:
            s += b
            n -= a
    return s


def rle(s):
    import itertools

    return "".join(f"{len(list(g))}{k}" for k, g in itertools.groupby(s))


def balanced(s):
    st = []
    p = {")": "(", "]": "[", "}": "{"}
    for c in s:
        if c in "([{":
            st.append(c)
        elif c in p:
            if not st or st.pop() != p[c]:
                return False
    return not st


def nth_prime(n):
    c = 0
    k = 1
    while c < n:
        k += 1
        if all(k % d for d in range(2, int(k**0.5) + 1)):
            c += 1
    return k


def merge(iv):
    out = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def edit(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return d[-1]


def to_base(n, b):
    if n == 0:
        return "0"
    s = ""
    neg = n < 0
    n = abs(n)
    while n:
        s = "0123456789abcdefghijklmnopqrstuvwxyz"[n % b] + s
        n //= b
    return "-" * neg + s


def spiral(m):
    out = []
    while m:
        out += m.pop(0)
        m = [list(r) for r in zip(*m)][::-1]
    return out


def weekday(y, m, d):
    return datetime.date(y, m, d).strftime("%A")


def islands(g):
    seen = set()
    c = 0
    for r in range(len(g)):
        for k in range(len(g[0])):
            if g[r][k] == "#" and (r, k) not in seen:
                c += 1
                st = [(r, k)]
                while st:
                    a, b = st.pop()
                    if (
                        (a, b) in seen
                        or not (0 <= a < len(g) and 0 <= b < len(g[0]))
                        or g[a][b] != "#"
                    ):
                        continue
                    seen.add((a, b))
                    st += [(a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)]
    return c


def topo(n, edges):
    import heapq

    ind = [0] * n
    adj = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        ind[v] += 1
    h = [i for i in range(n) if not ind[i]]
    heapq.heapify(h)
    o = []
    while h:
        u = heapq.heappop(h)
        o.append(u)
        for v in adj[u]:
            ind[v] -= 1
            if not ind[v]:
                heapq.heappush(h, v)
    return o if len(o) == n else []


def wrap(text, width):
    lines = []
    cur = ""
    for w in text.split():
        if not cur:
            cur = w
        elif len(cur) + 1 + len(w) <= width:
            cur += " " + w
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def palin(s):
    best = ""
    for i in range(len(s)):
        for j in range(i, len(s)):
            t = s[i : j + 1]
            if t == t[::-1] and len(t) > len(best):
                best = t
    return best


def lis(a):
    import bisect

    t = []
    for x in a:
        i = bisect.bisect_left(t, x)
        if i == len(t):
            t.append(x)
        else:
            t[i] = x
    return len(t)


def change(coins, amount):
    w = [1] + [0] * amount
    for c in coins:
        for i in range(c, amount + 1):
            w[i] += w[i - c]
    return w[amount]


def evalrpn(t):
    st = []
    for x in t:
        if x in "+-*/" and len(x) == 1:
            b = st.pop()
            a = st.pop()
            st.append(
                a + b if x == "+" else a - b if x == "-" else a * b if x == "*" else int(a / b)
            )
        else:
            st.append(int(x))
    return st[0]


def isbn(s):
    s = s.replace("-", "")
    if len(s) != 10:
        return False
    tot = 0
    for i, c in enumerate(s):
        if c == "X" and i == 9:
            v = 10
        elif c.isdigit():
            v = int(c)
        else:
            return False
        tot += (10 - i) * v
    return tot % 11 == 0


def collatz(n):
    k = 0
    while n != 1:
        n = n // 2 if n % 2 == 0 else 3 * n + 1
        k += 1
    return k


def anagrams(words):
    g = {}
    for w in words:
        g.setdefault("".join(sorted(w)), []).append(w)
    return list(g.values())


def sqrt_floor(n):
    return math.isqrt(n)
