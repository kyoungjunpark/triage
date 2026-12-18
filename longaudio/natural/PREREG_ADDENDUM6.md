### Addendum 6 (2026-09-24 01:08 CDT): deployment timing on the continuation set (30B, 45.6-60 min)

**When.** Written before any run of this addendum. No result of it exists.
- The continuation set's batch-1 cold timings (Addendum 3, section 7 protocol) exist and stay as they are. So do its accuracies.
- This addendum measures time and memory only.
- Every letter it produces is compared with the Addendum-3 letter as an equality check. The comparison is not a result.

**Why.** Addendum 5 times the main set (20.7-42.9 min). The continuation set is the longest natural range in the paper, and its batched cost is not measured. This addendum applies Addendum 5's design to it unchanged.

**Script.** `code/longnat_throughput.py`, the same file as Addendum 5. The md5 as run is recorded in every `meta_*.json`. It imports `code/longnat_qa.py` (md5 `064e85102ab7c52df5649acbc66206d8`) without change, with the universal priors of section 3.

**Data.** `data/longnat_ext` (Addendum 3; EXT_READY, manifest sha256 e416fda45b6bded5...). All 27 stories (`--stride 1`), each with its `time1` question. The stride uses no accuracy.

**Machine.** Host C (A100 80GB), GPU0, running nothing else. It is held through the host's gate with the Addendum-5 timing lock, and a run that yields is discarded and redone.

**Model and arms.**
- The 30B only: noaudio (floor), full (reference), s2prec@cons (.85/.55), s2prec@aggr (.65/.35).
- The 3B is excluded, because its conservative point is INFEASIBLE_K on every story of this set (Addendum 3).

**Configurations.** Addendum 5's sanity, T1 (with `t1enc`), T2a (composed from T1), T3 and max B, unchanged.
- Amended 2026-09-24 02:45 CDT, before any run: T1/T3 use the exact encoder path, `--win_per_call 1 --fe_dev cpu` (see Addendum 7).
- B is in {1, 2, 4, 8}.
- T2b is not run. Addendum 5 already measures it on the main set.

**Metrics.** As in Addendum 5.
- Speedup = full ÷ arm, within the same configuration.
- Every configuration, arm and B is reported, including OOMs and any configuration where an arm is slower than full audio.

**Unchanged.** Sections 1-9 and Addenda 1-5 stand as written.

**Amended 2026-09-24 03:50 CDT, before any run: machine.** The run moves to host E GPU0, so that it runs beside Addendum 7 on host C GPU0 rather than after it.
- The two hosts carry the same GPU (NVIDIA A100 80GB, 330 W, 1410 MHz max SM clock) and the same 44 CPU cores. The CPU count matters because `--fe_dev cpu` computes features on the host.
- GPU0 runs nothing else and is held the same way, through `tput_launch.sh` (the Addendum-5 timing lock and the host's s7gate.sh). A run that yields is discarded and redone.
- Every metric is a ratio within this run (full ÷ arm, same configuration, same host). No absolute time from this run is compared with an Addendum-5 time from host C.
- Data: `data/longnat_ext` on host E, checked against its SHA256SUMS before the run by `tput_ext_launch.sh`. Script: `code/longnat_throughput.py` with the md5 recorded in every `meta_*.json`, and the harness md5 `064e85102ab7c52df5649acbc66206d8`.
- Nothing else in this addendum changes.
