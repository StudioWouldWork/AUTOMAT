"""screen the FFT-suggested distances (bytes at distance 9 and 62) as single context slots, cached transformer,
same slices and settings as the search; uses the search's lock and memory gate."""
import os, time, fcntl, subprocess
W = os.path.dirname(os.path.abspath(__file__)); SL, CORES = ["m0", "m1", "m2", "m3"], ["8", "9", "10", "11"]
def avail(): return int(open("/proc/meminfo").read().split("MemAvailable:")[1].split()[0]) / 1048576
specs = {"d9": f"{1<<28:x}:90", "d62": f"{1<<29:x}:91", "c1+d9": f"{(1<<28)|1:x}:92", "c1+d62": f"{(1<<29)|1:x}:93",
         "c1+c2 (control)": f"{3:x}:94"}
for name, sp in specs.items():
    lock = open(os.path.join(W, "slot.lock"), "w")
    while True:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if avail() >= 8 + 4 * 2.6: break
        fcntl.flock(lock, fcntl.LOCK_UN); time.sleep(20)
    ps = []
    for sl, c in zip(SL, CORES):
        d = os.path.join(W, "fftrun", f"{name.split()[0]}_{sl}"); os.makedirs(d, exist_ok=True); out = os.path.join(d, "a.cmx")
        env = dict(os.environ, RCTX=sp, TFCACHE_R=os.path.join(W, f"tfc_{sl}.bin"))
        ps.append((out, subprocess.Popen(["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=3G", "-p", "MemorySwapMax=0",
            "taskset", "-c", c, os.path.join(W, "cmix_scr2"), "-c", os.path.join(W, "dict.dic"), os.path.join(W, sl), out,
            "--transformer", os.path.join(W, "tf.weights")], cwd=d, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)))
    time.sleep(10); fcntl.flock(lock, fcntl.LOCK_UN)
    tot = sum(os.path.getsize(o) if p.wait() == 0 else 10**9 for o, p in ps)
    print(name, tot, tot - 449585, flush=True)
