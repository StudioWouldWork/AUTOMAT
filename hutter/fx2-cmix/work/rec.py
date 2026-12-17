"""Compress the four screening slices with a given transformer weights file (no cache: the network runs),
same binary and settings as the search's base, recording the network's rows for later replay.
Takes the search's slot.lock and memory gate, so it waits its turn.  usage: python3 rec.py NAME TFW"""
import os, sys, time, fcntl, subprocess
W = os.path.dirname(os.path.abspath(__file__)); name, tfw = sys.argv[1], os.path.abspath(sys.argv[2])
SL, CORES, JOB_GB = ["m0", "m1", "m2", "m3"], ["8", "9", "10", "11"], 2.6
def avail(): return int(open("/proc/meminfo").read().split("MemAvailable:")[1].split()[0]) / 1048576
lock = open(os.path.join(W, "slot.lock"), "w")
while True:
    fcntl.flock(lock, fcntl.LOCK_EX)
    if avail() >= 8 + 4 * JOB_GB: break
    fcntl.flock(lock, fcntl.LOCK_UN); time.sleep(20)
t = time.time(); ps = []
for sl, c in zip(SL, CORES):
    d = os.path.join(W, "recrun", f"{name}_{sl}"); os.makedirs(d, exist_ok=True); out = os.path.join(d, "a.cmx")
    env = dict(os.environ, RCTX="", TFCACHE_W=os.path.join(W, f"tfc_{name}_{sl}.bin"))
    ps.append((sl, out, subprocess.Popen(["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=3G", "-p", "MemorySwapMax=0",
        "taskset", "-c", c, os.path.join(W, os.environ.get("BIN", "cmix_scr")), "-c", os.path.join(W, "dict.dic"), os.path.join(W, sl), out,
        "--transformer", tfw], cwd=d, env=env, stdout=subprocess.DEVNULL, stderr=open(os.path.join(d, "err"), "w"))))
time.sleep(10); fcntl.flock(lock, fcntl.LOCK_UN)
tot = 0
for sl, out, p in ps:
    rc = p.wait(); b = os.path.getsize(out) if rc == 0 else -1; tot += b; print(name, sl, b, rc, flush=True)
print(name, "sum", tot, "secs", round(time.time() - t), flush=True)
