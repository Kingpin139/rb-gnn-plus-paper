#!/usr/bin/env python3
"""RG-84 IEEE-CIS throughput with fork: one process loads data and warms state, then forks W workers
(copy-on-write shared memory) so 2/4/8 workers fit in RAM. Each worker is pinned to its own core and
scores transactions one at a time through the full architecture.

Throughput = total transactions / slowest worker's own scoring time (workers start together at the barrier).
Peak RAM = max over time of summed PSS (proportional set size, shared pages counted once) of the process tree,
plus summed RSS for reference.

Usage: python run_throughput_ieee_fork.py --workers 4 --n 1500
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(d for d in _Path(__file__).resolve().parents if (d / 'paths.py').exists())))
import paths  # noqa: E402  (configurable data/output locations)
import argparse, json, os, subprocess, sys, time
from pathlib import Path
import psutil

ap = argparse.ArgumentParser()
ap.add_argument("--workers", type=int, required=True)
ap.add_argument("--n", type=int, default=1500)
ap.add_argument("--warmup", type=int, default=100)
ARGS = ap.parse_args()
OUT = Path(str(paths.LATENCY_DIR))
W = ARGS.workers
tag = f"ieee_fork_w{W}"
barrier = f"/tmp/rg84_barrier_{tag}_{os.getpid()}"
env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
load_before = os.getloadavg()
cmd = [sys.executable, str(OUT / "bench_ieee_latency.py"), "--threads", "1", "--tag", tag,
       "--fork-workers", str(W), "--n", str(ARGS.n), "--warmup", str(ARGS.warmup), "--barrier", barrier]
parent = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, text=True)

peak_pss = peak_rss = 0.0
def sample():
    global peak_pss, peak_rss
    pss = rss = 0.0
    try:
        pr = psutil.Process(parent.pid)
        procs = [pr] + pr.children(recursive=True)
    except Exception:
        return
    for p in procs:
        try:
            rss += p.memory_info().rss
            pss += p.memory_full_info().pss
        except Exception:
            pass
    peak_pss = max(peak_pss, pss / 1e6)
    peak_rss = max(peak_rss, rss / 1e6)

while not all(os.path.exists(barrier + f".ready{w}") for w in range(W)):
    if parent.poll() is not None:
        break
    sample()
    time.sleep(0.05)
Path(barrier).write_text("go")
while parent.poll() is None:
    sample()
    time.sleep(0.02)
out = parent.communicate()[0]
outs = [json.loads(l[7:]) for l in out.splitlines() if l.startswith("RESULT ")]
total_tx = sum(o["n"] for o in outs)
slowest = max(o["seconds"] for o in outs) if outs else None
res = {"dataset": "ieee", "mode": "fork (copy-on-write shared setup)", "workers": W,
       "n_per_worker": ARGS.n, "warmup_per_worker": ARGS.warmup, "total_transactions": total_tx,
       "slowest_worker_seconds": slowest,
       "throughput_tx_per_sec_total": total_tx / slowest if slowest else None,
       "per_worker": outs,
       "peak_tree_pss_mb": peak_pss, "peak_tree_rss_sum_mb": peak_rss,
       "load_average_before": load_before, "load_average_after": os.getloadavg()}
(OUT / f"throughput_{tag}.json").write_text(json.dumps(res, indent=2))
print(json.dumps({k: res[k] for k in res if k != "per_worker"}, indent=1))
print(outs)
if not outs:
    print(out[-3000:])
for w in range(W):
    for suf in (f".ready{w}", f".result{w}"):
        try:
            os.remove(barrier + suf)
        except FileNotFoundError:
            pass
try:
    os.remove(barrier)
except FileNotFoundError:
    pass
