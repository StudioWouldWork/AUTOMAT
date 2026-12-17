"""Run a compressor under Hutter Prize conditions and score it.

The rules (prize.hutter1.net, hrules.htm, checked 2026-12-12):
  * total size S = length(decompressor, zipped) + length(archive)
  * each program (compressor and decompressor) must run in under 70'000/T hours, where T is the
    machine's Geekbench 5 single-core score; T = 1400 gives 50 hours. No GPU.
  * at most 10 GB RAM and 100 GB of temporary disk
  * a new entry must beat the record by at least 1%

What this harness enforces on a slice of n bytes:
  * one core: the child is pinned to one CPU (Linux) and its CPU time must not exceed its wall
    time, which a multi-threaded program would break
  * RAM: an address-space limit of 10 GB (Linux; macOS ignores it, so peak RSS is checked after)
  * time: the 50-hour budget prorated to the slice, 70'000/T h x n / 1e9, for each direction.
    Linear proration is an assumption: most context-mixing compressors run at a near-constant
    speed per byte, so it is fair for them, and it is stated in every report
  * exact round trip, checked by SHA-1

Standard library only, so it runs on the cloud box and on a Mac alike.

  python hutter/harness.py run --name xz --input enwik8 \
      --compress 'xz -9e -k -c {in} > {out}' --decompress 'xz -d -c {in} > {out}' \
      --decompressor-size 0
  python hutter/harness.py report hutter/results/results.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import resource
import shlex
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

GB = 1024**3
ENWIK9 = 1_000_000_000


def sha1(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def zipped_size(paths: list[Path]) -> int:
    """S1: the decompressor's files in one zip at the strongest deflate level."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in paths:
            z.write(p, p.name)
    return len(buf.getvalue())


def run_limited(cmd: str, *, mem_bytes: int, cpu_seconds: float, core: int) -> dict:
    """Run one shell command with one core and a memory cap; return wall, CPU time and peak RSS."""

    def limits() -> None:
        if hasattr(os, "sched_setaffinity"):
            os.sched_setaffinity(0, {core})
        if sys.platform.startswith("linux"):
            resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
        cap = int(cpu_seconds) + 1
        resource.setrlimit(resource.RLIMIT_CPU, (cap, cap))

    with tempfile.TemporaryFile("w+") as err:
        t0 = time.perf_counter()
        proc = subprocess.Popen(cmd, shell=True, preexec_fn=limits, stderr=err)
        _, status, ru = os.wait4(proc.pid, 0)
        wall = time.perf_counter() - t0
        err.seek(0)
        stderr = err.read()
    rss = ru.ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    return {
        "ok": os.waitstatus_to_exitcode(status) == 0,
        "wall_s": round(wall, 2),
        "cpu_s": round(ru.ru_utime + ru.ru_stime, 2),
        "peak_rss_bytes": rss,
        "stderr_tail": stderr[-4000:],
    }


def progress_curve(stderr: str) -> list[tuple[int, int]]:
    return [(int(a), int(b)) for a, b in re.findall(r"progress (\d+) (\d+)", stderr)]


def fill(cmd: str, src: Path, dst: Path) -> str:
    return cmd.replace("{in}", shlex.quote(str(src))).replace("{out}", shlex.quote(str(dst)))


def cmd_run(a: argparse.Namespace) -> None:
    src = Path(a.input).resolve()
    n = src.stat().st_size
    budget_h = 70_000 / a.geekbench
    budget_s = budget_h * 3600 * n / ENWIK9
    mem = int(a.mem_gb * GB)
    with tempfile.TemporaryDirectory() as tmp:
        arc, back = Path(tmp) / "archive", Path(tmp) / "restored"
        comp = run_limited(
            fill(a.compress, src, arc), mem_bytes=mem, cpu_seconds=budget_s, core=a.core
        )
        if not comp["ok"] or not arc.exists():
            sys.exit(f"compressor failed:\n{comp['stderr_tail']}")
        dec = run_limited(
            fill(a.decompress, arc, back), mem_bytes=mem, cpu_seconds=budget_s, core=a.core
        )
        s2 = arc.stat().st_size
        exact = dec["ok"] and back.exists() and sha1(back) == sha1(src)
    if a.decompressor_size is not None:
        s1 = a.decompressor_size
    else:
        s1 = zipped_size([Path(p) for p in a.decompressor])
    checks = {
        "round_trip_exact": exact,
        "one_core": all(r["cpu_s"] <= r["wall_s"] * 1.05 + 0.5 for r in (comp, dec)),
        "ram_under_limit": max(comp["peak_rss_bytes"], dec["peak_rss_bytes"]) < mem,
        "compress_in_time": comp["wall_s"] <= budget_s,
        "decompress_in_time": dec["wall_s"] <= budget_s,
    }
    row = {
        "name": a.name,
        "input": src.name,
        "input_bytes": n,
        "input_sha1": sha1(src),
        "s1_decompressor_bytes": s1,
        "s2_archive_bytes": s2,
        "total_bytes": s1 + s2,
        "bits_per_byte": round(8 * s2 / n, 4),
        "compress": {k: v for k, v in comp.items() if k != "stderr_tail"},
        "decompress": {k: v for k, v in dec.items() if k != "stderr_tail"},
        "curve": progress_curve(comp["stderr_tail"]),
        "models_dropped_bytes": dict(re.findall(r"ac: (\w+)\t(\d+)", comp["stderr_tail"])),
        "budget_s_each_way": round(budget_s, 1),
        "geekbench5_assumed": a.geekbench,
        "checks": checks,
        "passed": all(checks.values()),
        "machine": "",  # left blank on purpose
        "when": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "note": a.note,
    }
    out = Path(a.results)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps(row, indent=1))


def cmd_report(a: argparse.Namespace) -> None:
    with open(a.results) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if a.input:
        rows = [r for r in rows if r["input"] == a.input]
    rows.sort(key=lambda r: r["total_bytes"])
    print(
        "| Compressor | Archive | Decompressor (zip) | Total | bits/byte "
        "| Compress | Decompress | Peak RAM | Limits |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in rows:
        ram = max(r["compress"]["peak_rss_bytes"], r["decompress"]["peak_rss_bytes"]) / GB
        print(
            f"| {r['name']} | {r['s2_archive_bytes']:,} | {r['s1_decompressor_bytes']:,} | "
            f"{r['total_bytes']:,} | {r['bits_per_byte']:.3f} | {r['compress']['wall_s']:.0f} s | "
            f"{r['decompress']['wall_s']:.0f} s | {ram:.2f} GB | "
            f"{'pass' if r['passed'] else 'FAIL'} |"
        )


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--name", required=True)
    r.add_argument("--input", required=True)
    r.add_argument("--compress", required=True, help="shell command with {in} and {out}")
    r.add_argument("--decompress", required=True, help="shell command with {in} and {out}")
    g = r.add_mutually_exclusive_group(required=True)
    g.add_argument("--decompressor", nargs="+", help="files counted as the decompressor (zipped)")
    g.add_argument("--decompressor-size", type=int, help="fixed S1, e.g. 0 for a system tool")
    r.add_argument("--geekbench", type=float, default=1400, help="Geekbench 5 single-core score")
    r.add_argument("--mem-gb", type=float, default=10)
    r.add_argument("--core", type=int, default=0)
    r.add_argument("--results", default=str(Path(__file__).parent / "results" / "results.jsonl"))
    r.add_argument("--note", default="")
    r.set_defaults(fn=cmd_run)
    q = sub.add_parser("report")
    q.add_argument("results")
    q.add_argument("--input")
    q.set_defaults(fn=cmd_report)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
