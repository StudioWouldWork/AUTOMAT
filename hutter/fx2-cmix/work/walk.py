"""Keep-what-pays random walk over generated contexts (ours).

Each proposal is one change to the kept stack: a new random context, a one-feature mutation of a kept one,
or (stack full) a replacement. It is measured by compressing a fixed slice with the transformer replayed
from a cache, and kept only if the archive shrinks by more than MIN_GAIN bytes. Deterministic: the RNG is
seeded, and every proposal's hash salt is its step number, so any line of the log can be rebuilt.

usage: python3 walk.py SLICE CACHE [steps]
"""
import csv, fcntl, math, os, random, subprocess, sys, time

W = os.path.dirname(os.path.abspath(__file__))
BIN = os.path.join(W, os.environ.get("WALK_BIN", "cmix_scr"))
DIC = os.path.join(W, "dict.dic")
TF = os.path.join(W, "tf.weights")
SLICE, CACHE = sys.argv[1], sys.argv[2]
STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 10**9
SEED = int(os.environ.get("WALK_SEED", "1"))
CORE = os.environ.get("WALK_CORE", "5")
MIN_GAIN = int(os.environ.get("MIN_GAIN", "10"))
RC_N = 6
YIELD = os.environ.get("WALK_YIELD", "1") == "1"
LOG = os.path.join(W, "results", f"walk_{os.path.basename(SLICE)}_{SEED}.csv")
STATE = LOG[:-4] + ".state"

FEAT = ["c1", "c2", "c3", "c4", "b5", "b6", "b8", "word0", "word1", "word2", "title", "head",
        "tmpl", "field", "fieldno", "depth", "col", "above", "fc", "bracket", "classes4",
        "tf_top", "tf_top2", "tf_conf", "tf_hit", "match", "number", "link"]
# draw weights: plain byte history is what the model already has most of, so it is drawn less
WT = [3, 2, 1, 1, 1, 1, 1, 3, 3, 2, 2, 2, 2, 2, 2, 1, 2, 2, 2, 2, 2, 4, 3, 3, 2, 2, 1, 2]


def names(m):
    return "+".join(FEAT[k] for k in range(len(FEAT)) if m >> k & 1)


def spec(stack):
    return ",".join(f"{m:x}:{s}" for m, s in stack)


def slot_free():
    """True if a big job may start: >= 14 GB available and fewer than 2 cmix jobs."""
    avail = int(open("/proc/meminfo").read().split("MemAvailable:")[1].split()[0]) // 1048576
    ps = subprocess.run(["pgrep", "-af", "cmix"], capture_output=True, text=True).stdout.splitlines()
    n = sum(1 for l in ps if "ppmd-only" not in l and "queue" not in l and "pgrep" not in l and "walk.py" not in l
            and any(f in f" {l} " for f in (" -c ", " -d ", " -e ")))
    # the slice queue goes first: the walk only takes the slot while queue.txt is empty
    queued = os.path.exists(os.path.join(W, "queue.txt")) and open(os.path.join(W, "queue.txt")).read().strip()
    return avail >= 14 and n < 2 and not (YIELD and queued)


SLICES = os.environ.get("WALK_SLICES", "m0,m1,m2,m3").split(",")
CORES = os.environ.get("WALK_CORES", "1,2,3,4").split(",")
JOB_GB = float(os.environ.get("WALK_JOB_GB", "2.6"))


def slots_free(k):
    """True if k screening jobs may start: 8 GB stays free for the desktop, at most 2 big jobs besides."""
    avail = int(open("/proc/meminfo").read().split("MemAvailable:")[1].split()[0]) / 1048576
    return avail >= 8 + k * JOB_GB


def run(stack, tag):
    """One evaluation: compress every screening slice in parallel (own directory and core each,
    transformer replayed from its cache) and return the summed archive bytes."""
    lock = open(os.path.join(W, "slot.lock"), "w")
    while True:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if slots_free(len(SLICES)):
            break
        fcntl.flock(lock, fcntl.LOCK_UN)
        time.sleep(30)
    t = time.time()
    procs = []
    for sl, core in zip(SLICES, CORES):
        d = os.path.join(W, "walkrun", f"{tag}_{sl}")
        os.makedirs(d, exist_ok=True)
        out = os.path.join(d, "a.cmx")
        if os.path.exists(out):
            os.remove(out)
        env = dict(os.environ, RCTX=spec(stack), TFCACHE_R=os.path.join(W, f"tfc_{sl}.bin"))
        p = subprocess.Popen(["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=3G", "-p", "MemorySwapMax=0",
                              "taskset", "-c", core, BIN, "-c", DIC, os.path.join(W, sl), out, "--transformer", TF],
                             cwd=d, env=env, stdout=subprocess.DEVNULL, stderr=open(os.path.join(d, "err"), "w"))
        procs.append((p, out))
    time.sleep(10)
    fcntl.flock(lock, fcntl.LOCK_UN)
    total = 0
    for p, out in procs:
        rc = p.wait()
        if rc != 0 or not os.path.exists(out) or os.path.getsize(out) == 0:
            total = None
        elif total is not None:
            total += os.path.getsize(out)
    return total, time.time() - t


PEN = int(os.environ.get("WALK_PEN", "5"))      # bytes charged per active context: a stand-in for its time
WALKERS = [  # name, seed, T0 (bytes), cooling per own step; T0 = 0 is greedy keep-what-pays
    ("greedy", SEED, 0.0, 1.0),
    ("anneal", SEED + 1, float(os.environ.get("WALK_T0", "40")), float(os.environ.get("WALK_COOL", "0.97"))),
]


def U(size, stack):
    return size + PEN * len(stack)


def propose(rng, stack, step):
    cand = list(stack)
    r = rng.random()
    if stack and (len(stack) >= RC_N or r < 0.45):
        i = rng.randrange(len(stack))
        m, _ = stack[i]
        r2 = rng.random()
        if r2 < 0.15:
            del cand[i]
            return cand, "remove", i, m
        if len(stack) >= RC_N and r2 < 0.5:
            op, m = "replace", 0
            for _ in range(rng.choice([1, 2, 2, 3, 3, 4])):
                m |= 1 << rng.choices(range(len(FEAT)), WT)[0]
        else:
            op = "mutate"
            m ^= 1 << rng.choices(range(len(FEAT)), WT)[0]
            if m == 0:
                m = 1 << rng.choices(range(len(FEAT)), WT)[0]
        cand[i] = (m, step)
        return cand, op, i, m
    m = 0
    for _ in range(rng.choice([1, 2, 2, 3, 3, 4])):
        m |= 1 << rng.choices(range(len(FEAT)), WT)[0]
    cand.append((m, step))
    return cand, "add", len(cand) - 1, m


DMC_N = int(os.environ.get("DMC_N", "4"))          # population size
DMC_TAU = float(os.environ.get("DMC_TAU", "20"))   # bytes: the imaginary-time step
# population methods: name -> (kind, N, children per parent)
POPS = {"dmc": ("dmc", DMC_N, 1), "brw4": ("brw", 4, 2), "brw8": ("brw", 8, 2)}


def main():
    """Three searches take turns in one memory slot, one evaluation each turn, so each gets the same
    budget of evaluations, from the same proposal generator and the same starting point.
      greedy: Metropolis at T = 0 (keep a change only if U falls).
      anneal: Metropolis, worse moves taken with probability exp(-dU/T), T cooling geometrically.
      dmc:    diffusion Monte Carlo (imaginary-time Schrodinger): a population of DMC_N walkers; each
              takes an unconditional random step (diffusion), then branches with weight
              exp(-(U - U_ref)/tau) (walkers multiply where U is low and die where it is high);
              U_ref is the population mean, and the population is held at DMC_N.
    U = bytes + PEN * contexts. Every evaluation is logged."""
    if os.path.exists(STATE):
        st = eval(open(STATE).read())
    else:
        base, secs = run([], "base")
        ub = U(base, [])
        st = {"base": base, "base_secs": secs, "evals": 0,
              "w": {n: {"stack": [], "cur": ub, "best": base, "best_stack": [], "step": 0, "T": t0,
                        "rng": random.Random(sd).getstate()} for n, sd, t0, _ in WALKERS},
              "pops": {pm: {"pop": [{"stack": [], "u": ub}] * POPS[pm][1], "gen": 0, "i": 0, "new": [], "best": base,
                      "best_stack": [], "step": 0, "rng": random.Random(SEED + 2 + j).getstate()}
                       for j, pm in enumerate(POPS)}}
        open(STATE, "w").write(repr(st))
    new = not os.path.exists(LOG)
    f = open(LOG, "a", newline="")
    w = csv.writer(f)
    if new:
        w.writerow(["method", "step", "T_or_gen", "op", "slot", "mask", "features", "bytes", "U", "dU", "secs",
                    "accepted", "best_bytes", "stack"])
        w.writerow(["base", 0, 0, "base", "", "", "", st["base"], U(st["base"], []), 0, round(st["base_secs"]), 1,
                    st["base"], ""])
        f.flush()
    methods = [n for n, *_ in WALKERS] + list(POPS)
    nsteps = lambda m: st["pops"][m]["step"] if m in POPS else st["w"][m]["step"]
    turn = st["evals"]
    while True:
        name = methods[turn % len(methods)]
        if min(nsteps(m) for m in methods) >= STEPS:
            break
        turn += 1
        st["evals"] = turn
        if name in POPS:
            kind, N, K = POPS[name]
            d = st["pops"][name]
            rng = random.Random(); rng.setstate(d["rng"])
            d["step"] += 1
            parent = d["pop"][d["i"] // K]
            cand, op, slot, m = propose(rng, parent["stack"], d["step"] * 10 + 2 + list(POPS).index(name))
            size, secs = run(cand, name)
            u = U(size, cand) if size is not None else None
            if size is not None:
                d["new"].append({"stack": cand, "u": u})
                if size < d["best"]:
                    d["best"], d["best_stack"] = size, cand
            elif kind == "dmc":
                d["new"].append(parent)
            w.writerow([name, d["step"], d["gen"], op, slot, f"{m:x}", names(m), size, u,
                        (u - parent["u"]) if u is not None else None, round(secs), 1, d["best"], spec(cand)])
            d["i"] += 1
            if d["i"] == len(d["pop"]) * K:  # generation done
                if kind == "dmc":  # branch with weight exp(-(U - U_ref)/tau), U_ref = population mean
                    uref = sum(x["u"] for x in d["new"]) / len(d["new"])
                    nxt = []
                    for x in d["new"]:
                        nxt += [x] * int(math.exp(-(x["u"] - uref) / DMC_TAU) + rng.random())
                    nxt.sort(key=lambda x: x["u"])
                    if not nxt:
                        nxt = [min(d["new"], key=lambda x: x["u"])]
                    while len(nxt) < N:
                        nxt.append(nxt[0])
                    d["pop"] = nxt[:N]
                else:  # branching random walk: truncation selection, the best N children survive
                    kids = sorted(d["new"], key=lambda x: x["u"]) or d["pop"]
                    while len(kids) < N:
                        kids.append(kids[0])
                    d["pop"] = kids[:N]
                d["new"], d["i"], d["gen"] = [], 0, d["gen"] + 1
            d["rng"] = rng.getstate()
        else:
            cool = dict((n, c) for n, _, _, c in WALKERS)[name]
            ws = st["w"][name]
            rng = random.Random(); rng.setstate(ws["rng"])
            ws["step"] += 1
            cand, op, slot, m = propose(rng, ws["stack"], ws["step"] * 10 + (0 if name == "greedy" else 1))
            size, secs = run(cand, name)
            if size is None:
                acc, dU, u = False, None, None
            else:
                u, dU = U(size, cand), U(size, cand) - ws["cur"]
                T = ws["T"]
                acc = dU < 0 or (T > 0 and rng.random() < math.exp(-dU / T))
            if acc:
                ws["stack"], ws["cur"] = cand, u
                if size < ws["best"]:
                    ws["best"], ws["best_stack"] = size, cand
            w.writerow([name, ws["step"], round(ws["T"], 2), op, slot, f"{m:x}", names(m), size, u, dU, round(secs),
                        int(acc), ws["best"], spec(ws["stack"])])
            ws["T"] *= cool
            ws["rng"] = rng.getstate()
        f.flush()
        open(STATE, "w").write(repr(st))


if __name__ == "__main__":
    main()
