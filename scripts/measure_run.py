"""
Run any module in-process and record wall time and peak GPU memory, for the compute estimate.

    python -m scripts.measure_run --log results/week3/compute_log.jsonl --tag audit_biased \
        -- src.grad_cam_auditor --manifest ... --checkpoint ... --out ...

Appends one JSON line per run: tag, module, seconds, peak GPU memory (MB), GPU name.
"""

import argparse
import json
import runpy
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--log", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("module")
ap.add_argument("args", nargs=argparse.REMAINDER)
a = ap.parse_args()

try:
    import torch  # noqa: E402
    cuda = torch.cuda.is_available()
except ImportError:  # lets the wrapper run on a CPU-only machine without PyTorch
    torch, cuda = None, False
if cuda:
    torch.cuda.reset_peak_memory_stats()
sys.argv = [a.module] + [x for x in a.args if x != "--"]
t0 = time.time()
runpy.run_module(a.module, run_name="__main__", alter_sys=True)
if cuda:
    torch.cuda.synchronize()
rec = {"tag": a.tag, "module": a.module, "seconds": round(time.time() - t0, 2),
       "peak_gpu_mem_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1) if cuda else None,
       "gpu": torch.cuda.get_device_name(0) if cuda else "cpu",
       "precision": "fp32"}
with open(a.log, "a") as f:
    f.write(json.dumps(rec) + "\n")
print("[measure_run]", json.dumps(rec))
