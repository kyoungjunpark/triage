### Addendum 10 (2026-09-24 09:40 CDT): FastV given the part that fits, on the 3B (exploratory, added after results)

**When.** Written before any run of this addendum. No result of it exists.
- **Added after the main-set results were seen, so it is exploratory.** Every existing result stays as it is.
- Motivation, stated as it happened. On the 3B, FastV reads all N audio tokens before it cuts, so section 6 records it as INFEASIBLE_N on the 84 of 90 recordings whose N does not fit the context window. Full audio has a fair stand-in there, truncation (the first MAXPOS - P_max tokens). FastV has none. The author asked that FastV also be given the part that fits, so the 3B comparison with it uses all 90 recordings.

**The arm `fvtrunc`.** FastV run on the truncated input.
- The prefix to layer L = 2 runs over the first M = min(N, MAXPOS - P_max) audio tokens, the same M as `trunc`. FastV's selection (text-row attention, summed) keeps the top K of those M. The forward then replays from layer L, exactly as the harness's `fastv` arm does.
- K is the point's budget from the full N (K = floor(r2 N)), the same K every other arm keeps. Every feasible point has K + P_max <= MAXPOS, so K <= M.
- Where N fits (M = N), `fvtrunc` is the harness's `fastv`. Those 6 recordings are the gate: `fvtrunc`'s letters must match the archived `fastv` letters on them. Any mismatch is reported with the share of letters that differ. It is not fixed.
- `code/q21/fvtrunc/fvtrunc_qa.py` imports the frozen harness (md5 `064e85102ab7c52df5649acbc66206d8`) unmodified. It wraps `run_question_acc`, passes the first M tokens and a copy of the story budget with `full_ok` set, runs only the `fastv` arm, and renames its records to `fvtrunc@<point>` with M, N and a `truncated` flag. It also registers Addendum 9's `xaggr` point, 3B (.29, .20).

**Run.** 3B only, `--q_subset all`, points cons, aggr and xaggr, `--batch_tokens 0` (FastV is single-sequence anyway).
- Output root `results/fvtrunc/longnat/`, tag `fvtrunc`.
- Host E, both A100s after the Addendum 9 3B job, split by the harness's claims.

**Comparison (decided now).** Triage (s2prec) minus `fvtrunc`, per point, on the questions where both are ok. Triage at cons and aggr comes from the existing main-set records, and at xaggr from Addendum 9.
- Each Δ uses the story-clustered paired bootstrap of section 6 (10,000 resamples, seed 0).
- Also reported: `fvtrunc` against `trunc`, and the Addendum-1 coverage of each cell.

**Print rule (decided now).**
- If Triage minus `fvtrunc` at aggr has a point estimate ≥ 0, the body's 3B long-audio sentence may add FastV to what trails Triage given the part that fits.
- If it is < 0, nothing is added. Because FastV then leads Triage on the 3B at aggr under this fair stand-in, the body's claim that Triage is ahead of every same-budget baseline on both Qwen models goes to the author. The printed text stays until the author decides.
- In every case every number is recorded. Whether anything is printed also follows the author's rule: only if it makes the paper better, never the favourable half alone.

**Unchanged.** Sections 1-9 and Addenda 1-9 stand as written.
