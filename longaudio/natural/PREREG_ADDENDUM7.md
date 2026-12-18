### Addendum 7 (2026-09-24 02:42 CDT): 30B batched throughput with the exact encoder

**When.** Written before any run of this addendum. No result of it exists.
- Addendum 5's results exist and stay as they are.
- This addendum measures time and memory only.
- Every letter it produces is compared with the section-7 batch-1 cold letter. The comparison is an equality check, not a result.

**Why.**
- Addendum 5's T1/T3 used the bulk segment-masked encoder, with GPU features and 48 windows per tower call.
- On the 30B that encoder is not identical to the harness encoder: min per-token cosine .57, max |diff| .12.
- The answer letters of the conservative Stage-2 selector then match the cold letters on only 18 of 23 questions (T1).
- A batched speedup can be paired with the section-7 accuracies only if the timed pipeline answers as the scored one does.
- The t1enc stage measured an encoder path equal to the harness (loop_seg_cpufe: max |diff| 0, cosine 1.00000) at 0.924 s against 0.908 s.

**Change.** Re-run Addendum 5's sanity (for same-run cold letters), T1 and T3 for the 30B with the encoder at one window per tower call and CPU features: `--win_per_call 1 --fe_dev cpu`. Everything else is as in Addendum 5.
- Arms: full (reference), s2prec@cons, s2prec@aggr, s1@aggr, dart@aggr.
- B in {1, 2, 4, 8, 16}.
- Subset: the same 23 stories (`--stride 4`), `time1`.
- Host: host C, one GPU running nothing else, under the gate.

**Gate (decided now).** The run counts as "exact encoder" only if T1 letters equal the cold letters on 23/23 for every arm.
- If they do not, the report says so. The batched numbers are then not paired with accuracy anywhere.

**Metrics.** As in Addendum 5 (questions/s, x reference at the same B, best complete B, OOMs). Every arm and every B is reported, including the arms faster than Stage 2 (Stage 1 alone, dart).

**Unchanged.** Sections 1-9 and Addenda 1-6 stand as written.
