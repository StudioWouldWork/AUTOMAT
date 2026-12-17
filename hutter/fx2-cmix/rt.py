"""Round-trip one cmix variant on one slice: compress, decompress, compare, time, peak RSS.
No address-space cap (the PPMD maps a 14.7 GB sparse file; the prize limit is on RAM used).

  python3 rt.py NAME BINARY SLICE CORE   -> appends one JSON line to results/variants.jsonl
"""
import hashlib, json, os, resource, subprocess, sys, time

name, binary, slice_, core = sys.argv[1], os.path.abspath(sys.argv[2]), os.path.abspath(sys.argv[3]), sys.argv[4]
if "@" in name: name, _tfw = name.split("@", 1); os.environ["TFW"] = _tfw  # NAME@weights_path from the queue
W = os.path.dirname(os.path.abspath(__file__))
d = os.path.join(W, "v_" + name + "_" + os.path.basename(slice_))
os.makedirs(d, exist_ok=True)
dic, tf = os.path.join(W, "dict.dic"), os.path.abspath(os.environ.get("TFW", os.path.join(W, "tf.weights")))


def run(args):
    t = time.time()
    p = subprocess.Popen(["taskset", "-c", core] + args, cwd=d, stdout=subprocess.DEVNULL,
                         stderr=open(os.path.join(d, "err.log"), "ab"))
    _, status, ru = os.wait4(p.pid, 0)
    return {"ok": status == 0, "wall_s": round(time.time() - t, 1), "cpu_s": round(ru.ru_utime + ru.ru_stime, 1),
            "peak_rss_gb": round(ru.ru_maxrss / 1048576, 2)}


arc, back = os.path.join(d, "a.cmx"), os.path.join(d, "back")
c = run([binary, "-c", dic, slice_, arc, "--transformer", tf])
size = os.path.getsize(arc) if os.path.exists(arc) else None
dd = run([binary, "-d", dic, arc, back, "--transformer", tf]) if c["ok"] else None
sha = lambda p: hashlib.sha1(open(p, "rb").read()).hexdigest() if os.path.exists(p) else None
r = {"name": name, "slice": os.path.basename(slice_), "tf": os.path.basename(tf), "archive_bytes": size, "compress": c, "decompress": dd,
     "round_trip": bool(dd and dd["ok"] and sha(back) == sha(slice_)), "when": time.strftime("%F %T", time.gmtime())}
for f in ("ppm.temp", back):
    if os.path.exists(f if os.path.isabs(f) else os.path.join(d, f)):
        os.remove(f if os.path.isabs(f) else os.path.join(d, f))
os.makedirs(os.path.join(W, "results"), exist_ok=True)
open(os.path.join(W, "results", "variants.jsonl"), "a").write(json.dumps(r) + "\n")
print(json.dumps(r))
