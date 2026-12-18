#!/usr/bin/env python3
"""(B) One table of deployed operating points over both tasks. Thin runner for ops_table.py.

Walks a results directory, runs each grid's selector over it (pick_ops on calib_*.json,
pick_ops_asr on asr_calib_wer_*.json), and prints task / model / bench / one column per tier.
CPU only.

    python ops_table.py "$RESULTS_DIR"
    python ops_table.py "$RESULTS_DIR" --corpus --tsv
"""
import aa_core
aa_core.run("ops_table.py")
