"""Q21 RERUN-A: run a script under a CUDA allocator ceiling without editing the script.

usage: python memcap_run.py <fraction> <script.py> [script args ...]

Same logic as RERUN-B's q21/c/code/memcap_run.py (md5 cd2b1e72): torch.cuda.set_per_process_memory_fraction(<fraction>, 0),
then <script.py> runs as __main__ with sys.argv = [<script.py>, args ...] and __file__ = <script.py>, so the script's own path
logic and recorded argv are those of a direct run. When an allocation would cross the ceiling, the caching allocator first
releases its unused cached blocks and retries; only a genuine need above the ceiling raises torch.cuda.OutOfMemoryError,
which the RERUN-A scripts treat as fatal (non-zero exit). The ceiling changes no computed value. s7gate_q21.sh asks every
job to hold itself to its NEED_GB; the fraction is NEED_GB/80.
"""
import os
import runpy
import sys

import torch

frac = float(sys.argv[1])
script = os.path.abspath(sys.argv[2])
if not (0.0 < frac <= 1.0):
    raise SystemExit(f"[memcap] bad fraction {frac}")
if not torch.cuda.is_available():
    raise SystemExit("[memcap] CUDA is not available; refusing to run without the ceiling")
torch.cuda.set_per_process_memory_fraction(frac, 0)
tot = torch.cuda.get_device_properties(0).total_memory
print(f"[memcap] set_per_process_memory_fraction({frac}) -> ceiling {frac * tot / 2**30:.2f} GiB of "
      f"{tot / 2**30:.2f} GiB; running {script}", flush=True)
sys.argv = [script] + sys.argv[3:]
sys.path[0] = os.path.dirname(script)
runpy.run_path(script, run_name="__main__")
