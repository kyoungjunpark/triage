"""Shared plumbing for the core entry points.

Every entry point in this directory except train_prior.py is a THIN RUNNER: it locates the
original script in the release tree and executes it unchanged, as __main__, with the arguments
it was given (screen_transfer.py then applies its threshold to the result). Nothing here alters
what those scripts compute. The core exists to name the four operations -- (A) train the prior,
(B) calibrate, (C) run, (D) screen a new model -- and their real dependencies, not to
reimplement them.

Paths are resolved relative to the repository root (the parent of this directory) and can all be
overridden by environment variable; see env.sh. AA_CODE, if set, is a colon-separated list of
directories to search for a target script; by default it is lib/ plus the three entry-point
directories (calibration, baselines, analysis).
"""
from __future__ import annotations

import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.environ.get("AA_ROOT") or os.path.dirname(HERE)

# The release tree is split by role, so the search path is a list, not one directory. `lib/` first
# because it holds the shared modules; the rest are entry-point directories.
_DEFAULT_DIRS = ("lib", "calibration", "baselines", "analysis")
if os.environ.get("AA_CODE"):
    DIRS = [d for d in os.environ["AA_CODE"].split(os.pathsep) if d]
else:
    DIRS = [os.path.join(REPO_ROOT, d) for d in _DEFAULT_DIRS]
CODE = os.pathsep.join(DIRS)


def code_path(script: str) -> str:
    """Find <script> in the release tree, searching DIRS in order."""
    for d in DIRS:
        p = os.path.join(d, script)
        if os.path.exists(p):
            return p
    sys.exit("[core] %s not found under %s. Set AA_CODE to a colon-separated list of the\n"
             "       directories holding the scripts (see env.sh)." % (script, ", ".join(DIRS)))


def on_path():
    """Put every release directory on sys.path (for `import`-style reuse) and return the list."""
    for d in reversed(DIRS):
        if d not in sys.path:
            sys.path.insert(0, d)
    return DIRS


def require_device_pin(script: str):
    """Refuse to start a CUDA-only target unless the operator has pinned a device.

    Two of the targets -- asr_calib_wer.py and asr_full_matrix.py -- hardcode `dev = 'cuda'` and
    expose no --device flag. With CUDA_VISIBLE_DEVICES unset they silently take GPU 0, which on a
    shared machine is somebody else's. This guard lives in the launcher, not in those scripts, so
    it changes nothing about what they compute; it only makes the device choice explicit.

    Set CUDA_VISIBLE_DEVICES (e.g. to "1"), or set AA_ALLOW_ANY_GPU=1 to bypass.
    """
    if os.environ.get("AA_ALLOW_ANY_GPU") == "1":
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES") is None:
        sys.exit(
            "[core] %s is CUDA-only (it hardcodes dev='cuda' and has no --device flag), and\n"
            "       CUDA_VISIBLE_DEVICES is unset, so it would take GPU 0 by default.\n"
            "       Pin a device first, e.g.:  CUDA_VISIBLE_DEVICES=1 python core/%s\n"
            "       Or set AA_ALLOW_ANY_GPU=1 if you really want the default device."
            % (script, os.path.basename(sys.argv[0])))


def run(script: str, argv=None, cuda_only: bool = False):
    """Execute <AA_CODE>/<script> as __main__ with argv (default: our own argv[1:])."""
    if cuda_only and not any(h in (argv if argv is not None else sys.argv[1:])
                             for h in ("-h", "--help")):
        require_device_pin(script)
    path = code_path(script)
    argv = sys.argv[1:] if argv is None else list(argv)
    on_path()
    sys.argv = [path] + argv
    print("[core] exec %s" % path, file=sys.stderr, flush=True)
    runpy.run_path(path, run_name="__main__")
