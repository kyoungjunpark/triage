#!/usr/bin/env python3
"""(B) No-GPU contract test for the selector. Thin runner for test_pick_ops.py, unchanged.

Two hand-derivable cases over a synthetic calib2-shaped grid. Exits non-zero on failure. It runs
the real pick_ops.py (the target sets its own cwd), so this tests the deployed selector, not a
copy.

    python test_pick_ops.py
"""
import aa_core
aa_core.run("test_pick_ops.py")
