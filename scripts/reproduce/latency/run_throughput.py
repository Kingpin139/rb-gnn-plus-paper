#!/usr/bin/env python3
"""RG-84 throughput: run W independent streaming worker processes (W = 1, 2, 4, 8), each pinned to
its own core, each scoring transactions one at a time through the full architecture with its own
state. Total throughput = sum of transactions scored / wall time from the common start barrier until
the last worker finishes. Peak RAM = max over time of the summed RSS of all workers (sampled).

Usage: python run_throughput.py --dataset sffsd --workers 4 --n 1500
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(d for d in _Path(__file__).resolve().parents if (d / 'paths.py').exists())))
import paths  # noqa: E402  (configurable data/output locations)
import argparse, json, os, subprocess, sys, time
from pathlib import Path
import psutil

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", choices=["sffsd", "ieee"], required=True)
ap.add_argument("--workers", type=int, required=True)
ap.add_argument("--n", type=int, default=1500)
ap.add_argument("--warmup", type=int, default=100)
ARGS = ap.parse_args()
OUT = Path(str(paths.LATENCY_DIR))
script = OUT / ("bench_sffsd_latency.py" if ARGS.dataset == "sffsd" else "bench_ieee_latency.py")
tag = f"{ARGS.dataset}_w{ARGS.workers}"
barrier = f"/tmp/rg84_barrier_{tag}_{os.getpid()}"
for p in Path("/tmp").glob(f"rg84_barrier_{tag}_*"):
    pass
env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
load_before = os.getloadavg()
procs = []
for w in range(ARGS.workers):
    cmd = ["taskset", "-c", str(w), sys.executable, str(script), "--threads", "1", "--tag", f"tp_{tag}_{w}",
           "--throughput", str(w + 1), "--workers", str(ARGS.workers), "--n", str(ARGS.n),
           "--warmup", str(ARGS.warmup), "--barrier", barrier]
    procs.append(subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, text=True))

peak_sum_rss = 0.0
peak_sys_used = 0.0
t_start = None
def sample():
    global peak_sum_rss, peak_sys_used
    s = 0.0
    for p in procs:
        try:
            pr = psutil.Process(p.pid)
            s += pr.memory_info().rss
            for c in pr.children(recursive=True):
                s += c.memory_info().rss
        except Exception:
            pass
    peak_sum_rss = max(peak_sum_rss, s / 1e6)
    vm = psutil.virtual_memory()
    peak_sys_used = max(peak_sys_used, (vm.total - vm.available) / 1e6)

# wait until all workers ready
while not all(os.path.exists(barrier + f".ready{w}") for w in range(ARGS.workers)):
    if any(p.poll() is not None for p in procs):
        break
    sample()
    time.sleep(0.05)
Path(barrier).write_text("go")
t_start = time.perf_counter()
done_times = {}
while len(done_times) < len(procs):
    sample()
    for k, p in enumerate(procs):
        if k not in done_times and p.poll() is not None:
            done_times[k] = time.perf_counter()
    time.sleep(0.01)
wall = max(done_times.values()) - t_start
outs = []
for p in procs:
    o = p.communicate()[0]
    line = [l for l in o.splitlines() if l.startswith("RESULT ")]
    outs.append(json.loads(line[0][7:]) if line else {"error": o[-2000:]})
total_tx = sum(o.get("n", 0) for o in outs)
res = {"dataset": ARGS.dataset, "workers": ARGS.workers, "n_per_worker": ARGS.n, "warmup_per_worker": ARGS.warmup,
       "wall_seconds": wall, "total_transactions": total_tx,
       "throughput_tx_per_sec_total": total_tx / wall if wall > 0 else None,
       "per_worker": outs,
       "peak_sum_worker_rss_mb": peak_sum_rss,
       "peak_worker_rss_mb_max": max((o.get("peak_rss_mb", 0) for o in outs), default=None),
       "peak_system_used_mb": peak_sys_used,
       "load_average_before": load_before, "load_average_after": os.getloadavg()}
(OUT / f"throughput_{tag}.json").write_text(json.dumps(res, indent=2))
print(json.dumps({k: res[k] for k in ["dataset", "workers", "wall_seconds", "total_transactions",
                                      "throughput_tx_per_sec_total", "peak_sum_worker_rss_mb", "peak_worker_rss_mb_max"]}, indent=1))
for o in outs:
    if "error" in o:
        print(o["error"])
for w in range(ARGS.workers):
    try:
        os.remove(barrier + f".ready{w}")
    except FileNotFoundError:
        pass
try:
    os.remove(barrier)
except FileNotFoundError:
    pass
