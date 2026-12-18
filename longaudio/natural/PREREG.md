# LongNat QA: pre-registration

Written 2026-09-23 01:45 CDT (2026-09-22 23:45 PDT on host A). This was before any full-set run and before any accuracy on the pilot had been read. The only runs before it were selftests on a 75-s clip and a one-question smoke run per model, both plumbing checks. The smoke runs printed their per-arm correctness to the log. At n = 1 that carries no information, and nothing was changed because of it.

This document is frozen. Any change goes in a dated addendum at the end, together with its reason. Nothing below may change after full-set accuracy has been seen.

Harness: `code/longnat_qa.py`. Collector: `code/longnat_table.py`.

## 1. Question

The question is whether Triage keeps multiple-choice accuracy on natural 20-60 min recordings at the paper's operating points, and what it costs end to end on an A100.

- Triage here means the frozen universal prior (Stage 1) plus L=2 observed attention fused with the prior (PREC, Stage 2).
- Accuracy is compared with the uncompressed reference and with every baseline at the same token budget K.
- Accuracy and latency are measured on the same recordings and reported in one table. This answers reviewer W1: speedups came from synthetic audio and accuracy from short clips.

## 2. Data

**Source.** The source is QuALITY questions over LibriVox readings of the same stories. It was built by `code/longnat_build.py`.

**Manifest.** Location: `data/longnat/manifest.json`.
- The evaluated set is whatever the manifest contains when `FULL_READY` appears.
- The builder targets at least 40 stories and at least 600 questions, up to about 80 stories.
- The manifest's sha256 is recorded in every run's `meta_*.json`.

**Pilot.** The 10-story pilot (`PILOT_READY`, 187 questions) is used only to check plumbing and timing. No setting in this document was chosen from pilot accuracy.
- Pilot stories reappear in the full set only if their audio and questions are unchanged.
- The harness checks this with a per-story fingerprint: the audio sha256 plus the full question list. On any change it re-runs the story.

**Questions.** Four options each. The gold label is `answer_idx`. Hard questions are the manifest's `hard` flag, which is QuALITY's hard subset.

**Length bins** (by `duration_s`): 20-30 min, 30-45 min and 45-60 min.

## 3. Models and frozen settings

Nothing here is fit or tuned on this benchmark.

| | Qwen2.5-Omni-3B (`qwen2_5`) | Qwen3-Omni-30B-A3B-Instruct (`qwen3`) |
|---|---|---|
| audio tokens per second | 25 | 13 |
| position budget MAXPOS | 32768 | 65536 |
| universal prior (sha1) | `cb521736b7cbadf8e89b9ac5c913d1eab56d4f19` | `9585f0e8d2722c90ac872fe6c95ef1945beb46f6` |
| conservative point (r1, r2) | (.85, .65) | (.85, .55) |
| aggressive point (r1, r2) | (.50, .35) | (.65, .35) |

**Stage-2 settings.**
- L = 2, attention rows = the prompt's text rows after the audio, fusion = PREC.
- g_last = 8 is used only by the deployed-parity FastV reading (fastv8).
- These are the deployed MC pipeline's settings: `code0818/msweep_ablation.py`, md5 `58667d5164bd649c0e12e980bead7ec5`, arm `stage12`.

**Budget arithmetic.**
- K = max(1, int(N*r2)).
- mK = min(N, max(K, int(N*r1))).
- N is the number of audio tokens.
- Every compressed arm at a given point keeps exactly K audio tokens.

**Prompt.** The deployed `build_seq` prompt: system prompt, audio, question, lettered options A-D, then "Answer with the letter of the correct option."

**Prediction.** The argmax over the four letter scores. A letter's score is the maximum of its "X" and " X" token logits at the last position (deployed `choice_p`).

**Differences from the deployed code.** The harness lists them as D1-D14 in its `DIFFS` block and in every run's meta. The main ones:
- All forwards run under sdpa.
- Attention rows are recomputed exactly inside the sdpa call.
- The audio is encoded in 300-s windows.
- Selectors are GPU ports.

The selftest checks each difference against the deployed functions (section 9).

## 4. Position budget and INFEASIBLE cells

These rules are fixed per story, before any run.

- **P_max** is the longest prompt among the story's questions (text tokens around the audio).
- **INFEASIBLE_K.** If K + P_max > MAXPOS at a point, every arm at that point is INFEASIBLE_K for that story. The table shows the count and never drops it silently.
- **Shortlist clamp.** mK is clamped to MAXPOS - P_max, and never below K. The clamp is recorded per story, together with the effective m = mK/K.
- **INFEASIBLE_N.** The full-length arms (full, fastv, fastv8) are INFEASIBLE_N when N + P_max > MAXPOS.
- **trunc** keeps the first M = MAXPOS - P_max audio tokens. It equals full, and is not re-run, when M >= N.

Predicted from the durations:
- **3B.** full and FastV are infeasible above about 21.7 min, so on essentially every story. The conservative point is infeasible above about 33.5 min. The aggressive point fits to about 62 min, with the shortlist clamped towards m = 1 near 60 min.
- **30B.** Everything fits: 60 min is about 46.8k tokens.

## 5. Arms

Each arm is run at both points where the arm has points.

**References**
- `full`: the whole recording.
- `trunc`: the first M tokens (section 4).
- `vote`: one-minute windows (1500 tokens for 3B, 780 for 30B), each asked the question separately. The window with the largest top-1 minus top-2 letter-score margin gives the answer. Windows under 64 tokens are skipped.
- `noaudio`: the same chat with the audio removed.

**Pre-thinker selectors (N to K)**
- `pool`: uniform average pooling.
- `vad`: top-K by RMS energy.
- `random`: 2 draws per question. The score is the mean of the two draws, so it is fractional.
- `dart`: 8 pivots by L1 norm; keep the lowest pivot similarity.
- `s1`: top-K by the frozen prior.
- `s1cov`: the prior's best token in each of K equal time bins, i.e. the ASR Stage-1 rule.

**FastV** (only where N fits)
- `fastv`: text-row attention over layers < L on the full N, cut to K at layer L, then replay.
- `fastv8`: deployed-parity. It reads the last 8 rows and runs a fresh forward on the top K.

**Ours** (all three from one shared Stage-2 prefix)
- Shortlist the prior's top mK. Run layers 0..L-1 on the shortlist. Score it, cut to K at layer L, replay.
- `s2prec` (**the deployed method**): score = conf*obs + (1-conf)*prior-rank.
- `s2obs`: observed attention only (the deployed `fastv_mk`).
- `s2prior`: prior rank only, i.e. the s1 set carried through the mK prefix.

**Reference used for Δ**
- 30B: `full`.
- 3B: `full` does not fit, so the primary reference is `trunc`. The secondary is `vote`, and every table shows both.

## 6. Accuracy metrics and statistics

**Per cell (model × arm × point).** For each cell we report:
- accuracy on all questions and on hard questions;
- accuracy per length bin;
- n as (stories, questions).

A question enters a paired comparison only if both arms have status `ok`. The table lists OOM, ERR and INFEASIBLE counts per arm.

**Confidence intervals.** Story-clustered paired bootstrap:
- 10,000 resamples, seed 0.
- Each resample draws stories with replacement and keeps all their questions.
- Δ is the question-weighted mean difference.
- The interval is the 95% percentile interval.

**McNemar.** Discordant counts b (arm right, reference wrong) and c (the reverse), with an exact two-sided binomial p. These are descriptive, since they are not clustered. They are not reported for `random`, which is fractional.

**Pre-registered primary comparisons**
1. **30B, s2prec vs full**, at each point, all questions: Δ with 95% CI.
   - Non-inferiority margin: 3 accuracy points.
   - "Near-lossless" is claimed only if the CI's lower bound is at least -0.03.
2. **3B, s2prec vs trunc and vs vote**, at each feasible point: Δ with 95% CI.
3. **Both models, s2prec vs every same-K baseline** (pool, vad, random, dart, s1, s1cov, and fastv where it fits): Δ with 95% CI.
   - The headline is the strongest same-K baseline, chosen by full-set accuracy.
   - This choice favours the baseline.

Everything else is descriptive, with no multiplicity correction: hard, bins, s2obs, s2prior, fastv8 and noaudio.

## 7. Latency protocol

The end-to-end column is defined by this section.

**What is timed.** One cold pipeline run per (question, arm, point), batch 1, on an A100 80GB. The run starts from the recording's 16 kHz waveform already in host memory and ends at the answer letter. It includes:
- tokenising and embedding the prompt;
- the CPU feature extraction and the GPU audio tower for every 300-s window of the audio the arm uses. `trunc` encodes only the windows it keeps;
- selection: the prior, energy, pooling, DART, or the Stage-2 prefix and fusion;
- every thinker forward up to the last-position letter logits. For ours and FastV this is the prefix to layer L plus the replay. For `vote` it is all the windows, batched by the arm itself.

**What is not reused.**
- Nothing is cached across questions or across arms in timing mode.
- The audio encoder runs again for every (question, arm).
- No KV cache of any kind is reused, whether audio or prompt, across the questions of a story or anywhere else.
- Every forward is `use_cache=False` and recomputes [system prompt, audio, question] from scratch.
- Because the question follows the audio, a deployment could reuse the audio KV of a single-pass arm across questions about the same recording. These numbers do not assume that. A separate cold subset is therefore unnecessary: all timing is cold per question.
- Model weights stay resident on the GPU, as in any server.

**Warm-up.** Before the first timed run, every feasible arm runs once on the first timing question. Those runs are discarded.

**Measurement.**
- `torch.cuda.synchronize()` at every stage boundary.
- `reset_peak_memory_stats()` before each run.
- Stage times: prompt_s, fe_s, tower_s (encoder_s = fe_s + tower_s plus concatenation), select_s, prefill_s, total_s.
- Also recorded: prefix_s, fuse_s and replay_s for Stage-2/FastV; peak memory; tokens into the thinker (final pass, plus prefix length where there is one).
- Arm order is shuffled per question with a fixed seed.

**Timing subset.** In each story, the questions at rank 0 and 2 of the qid-sorted list (`time2`). If the projected timing wall time exceeds the budget, this becomes rank 0 only (`time1`), decided from timing alone. All arms and both points are timed.

**Placement.** Timing runs on a GPU that is running nothing else. The other A100 on the same host may be running an accuracy job, so the host CPU is shared: 44 cores, with 16 torch threads per process. fe_s is therefore reported separately.

**Reported.** Medians per arm and point. Speedup = median total_s of the reference divided by that of the arm:
- 30B: versus full;
- 3B: versus trunc and versus vote, and versus full where it fits.

The paper's A100 accounting (App. E, `tex/appendix/E-efficiency.tex`) is shown beside these numbers.

**Accuracy mode is never timed.** It caches the encoder output per story and shares one Stage-2 prefix across its three fusions and one FastV prefix across both points. It also batches same-length sequences. All of this is deterministic and affects throughput only, never the measured latency.

## 8. Subset and compute rules

These are decided from timing and counts only, never from accuracy.

**Order.**
- The 30B full-audio arm runs first: GPU 1, tag `main`, arms full, trunc and noaudio.
- The 3B arms run on GPU 0.
- Until `FULL_READY` appears, GPU 1 runs the other 30B arms on the stories already present and GPU 0 runs 3B timing.
- Once it appears:
  - GPU 1 runs the 30B reference on the new stories, then the other 30B arms, then 30B timing.
  - GPU 0 runs 3B accuracy and 3B timing on the new stories, then joins the other 30B arms through per-story claims.

**Timing basis.** The single-question smoke run on the 30B (story 22579, 40.2 min, N = 31,335) took about 86 s for all arms. Of that, about 10 s was the reference arms. The 3B took about 15 s for its feasible arms. Scaled to the builder's target sizes, all 30B arms on 1,000 questions or more would exceed about 24 h of wall time on the two A100s, once the 3B and timing work is added.

**Rule.** It is applied automatically by the queue the moment `FULL_READY` exists, and logged to `results/longnat/DECISIONS.log`.
- If the full manifest has more than 1,000 questions, every 30B arm is evaluated on the `even` subset: the questions at even rank (0, 2, 4, ...) of each story's qid-sorted list.
  - The full reference follows the same subset.
  - 30B results already computed on odd-rank questions are kept but excluded from the table.
- Otherwise the 30B uses all questions.
- If the full manifest has more than 60 stories, the timing subset is `time1` for both models; otherwise it is `time2`.

**GH200.** Used only if an A100 cannot hold a 30B cell.

## 9. Robustness

**Failure accounting.** OOM and position failures are counted per arm and point. After an OOM:
- the allocator is emptied;
- a health-check forward runs;
- the run aborts after 20 consecutive OOMs.

**Resuming.** Runs resume per story from per-question JSONL. Per-story claims let two GPUs share a run.

**Selftest.** One run per model, against the deployed functions, on a 75-s clip of a pilot recording. Output goes to `results/longnat/<arch>/selftest/`. It checks:
- prompt ids and encoder output;
- tap rows vs `output_attentions`;
- PREC selection vs an eager deployed capture and replay;
- replay-all vs forward;
- last-position head;
- sdpa vs eager;
- every selector vs its numpy original;
- batched vs unbatched.

The windowing effect (D5) is reported rather than tested.

## Addenda

### Addendum 1 (2026-09-23 02:10 CDT): how the headline baseline of comparison 3 is chosen

**When.** FULL_READY does not exist yet, so no full-set accuracy exists.
- The rule was designed before any accuracy was tabulated. It follows from section 4: 3B FastV runs only where full audio fits, i.e. on stories under about 21.7 min.
- It was written down after the collector's plumbing test had printed pilot numbers (3B on 4 stories, 30B on 6).
- The rule does not depend on those numbers. On the pilot, FastV has no paired questions on either model, so the floor changes nothing there.
- The tie clause (item 3) was added after that test showed a five-way tie at 3B cons, on 5 questions. It resolves ties against s2prec.

**Rule.** The rule applies per model and point. "Full-set accuracy" in section 6, comparison 3, is made precise in three ways:
1. **Set.** A baseline's accuracy is measured on the questions it shares with s2prec, where both are `ok`. The Δ is tested on that same set, so the choice and the test use one set of questions.
2. **Coverage floor.** A baseline can be the headline only if it is `ok` on at least 50% of the questions where s2prec is `ok` at that point. This stops a baseline that runs on a small subset from being picked for a different question set. 3B FastV is the expected case: it runs only on stories under about 21.7 min. A baseline below the floor is still reported against s2prec, with its coverage.
3. **Ties.** Ties on accuracy go to the baseline against which s2prec's CI lower bound is lowest, i.e. the comparison hardest for us. Remaining ties are broken by name.

**Effect.** The rule still favours the baseline, as section 6 intends.

### Addendum 2 (2026-09-23 05:03 CDT): the full set as it landed, and one decision made before it

**When.** `FULL_READY` appeared at 03:00:54 PDT (05:00:54 CDT). This addendum was written three minutes later, before either queue started a full-set step: GPU 0 polls every 10 min, and GPU 1 stops at its next story boundary. No full-set accuracy exists.

**Final set.** `manifest.json` sha256 `10f41703b5d179989ed79f4b60fcdd2d0b34843cb463b250b6051e474de30bf6`; all 182 files pass `sha256sum -c` on this box (checked 03:03 PDT).
- 90 stories, 1,590 questions (846 hard), 46.9 h of audio. Duration min / median / max: 20.0 / 31.5 / 43.1 min.
- 20-30 min: 34 stories, 604 questions (320 hard).
- 30-45 min: 56 stories, 986 questions (526 hard).
- 45-60 min: **0 stories**. Each reading is cut at the end of its article, and no article in the set reads longer than 43.1 min. The tables keep this bin and print it as empty.
- These counts were recomputed from the manifest, not copied from the builder's report.

**No cap at about 80 stories (decided 03:20 CDT, before FULL_READY).** Section 2 targets "up to about 80 stories"; the manifest has 90.
- Decision: evaluate all 90. Section 2 defines the evaluated set as the manifest at `FULL_READY`, and the count-based subsets of section 8 already bound the compute. The extra cost was estimated at about 2 h of wall time.
- Inputs: the builder's projected counts (about 90 stories, 1,590 questions) and that estimate. No full-set accuracy existed, and no pilot accuracy was consulted.

**Section 8, applied to these counts.** 1,590 > 1,000 questions, so every 30B arm, the full reference included, runs on the `even` subset: 815 questions. 90 > 60 stories, so timing uses `time1` for both models. The queue makes this decision itself and logs it to `DECISIONS.log`; this paragraph only records what the rule implies.

**Pilot stories that changed.** Questions are identical for all 10 pilot stories, and the audio is byte-identical for 8.
- Builder's report: a second pass re-placed the article-end cuts, and 21 of 41 moved (overshoots of 7-20 s removed, 3 undershoots fixed, one LibriVox closing line removed). Every cut now lies in a pause.
- Pilot story 49897 now ends 2.2 s later (the pilot audio had dropped the article's last line), and 51310 ends 5 ms later. Their audio sha256 changed, so the fingerprint check of section 2 re-runs both; their pilot results are moved aside as `*.stale_*` and never reach the table.
- The builder also corrected `preamble_s` for four pilot stories (23563, 24521, 49897, 51310). The harness never reads `preamble_s` (`code/longnat_qa.py`, md5 064e8510...), so no result depends on it.

**A 45-60 min continuation set is not part of this set.** The builder may later write `data/longnat_ext/` with the flag `EXT_READY`. It is evaluated only if the author decides so, and then as its own labelled row, never merged into the bins above.

**Unchanged.** Sections 1-9 and Addendum 1 stand as written.

### Addendum 3 (2026-09-23 11:14 CDT): the 45-60 min continuation set runs as its own row

**When.** Written before any run on `data/longnat_ext/`. No ext result exists, and the harness has never read that directory. The main-set runs are in progress. The collector's last table (05:07 CDT) predates every full-set step. Partial main-set results sit in the run directories, but none were tabulated or consulted for any choice below. Each choice follows from the author's decision, the counts, or the pairing requirement.

**Decision (the author, 2026-09-23 morning).** Evaluate `data/longnat_ext/` on both models as its own labelled row. It is never merged into the bins of section 2 or Addendum 2, and the main set's 45-60 min bin stays empty. It is compared with the main set only on the same 27 stories and the same questions.

**Set.** `manifest.json` sha256 `e416fda45b6bded59d2b8ce3bed82e2871b0411150da87e42640eb26d9daea70`; every file passes `sha256sum -c SHA256SUMS` on host A (checked 09:13 PDT). Base set: the Addendum 2 manifest (sha256 `10f41703...`).
- 27 recordings, 25.6 h. Duration min / median / max: 45.6 / 59.9 / 60.0 min.
- 482 questions (261 hard), identical to the main set's questions for these stories (same qids).
- Each recording is the main-set recording of that story, sample for sample, followed by the same reader's narration of the rest of the story: 11.9 / 23.8 / 32.1 min of it (min / median / max). No question asks about that continuation. 10 recordings end at the story's end; 17 are trimmed at the last sentence boundary before 60:00.
- So the row measures accuracy on the same questions when the recording runs on past the part they cover.

**Settings.** Sections 3-7 apply unchanged: the same harness (`code/longnat_qa.py`, md5 `064e85102ab7c52df5649acbc66206d8`), the same universal priors (the sha1s of section 3), points, arms, budget arithmetic, statistics and latency protocol. The harness is pointed at the new set with `--data_root data/longnat_ext --out_root results/longnat_ext`. Nothing is fit or tuned on this set.
- By section 4, the 3B's conservative point is INFEASIBLE_K on every ext story (above about 33.5 min), and its aggressive point fits with the shortlist clamped towards m = 1 near 60 min. The table prints these counts.

**Subsets.** The row takes the main set's subsets: every 30B arm on `even`, and timing on `time1`. Section 8's count rule is not re-applied to the ext counts (482 questions, 27 stories), for two reasons. The row serves one comparison, paired with the main set on the same questions, and the main set's 30B results exist only on even-rank questions. Taking the same subsets also keeps the timing basis identical. For these 27 stories the qid-sorted lists are the main set's, so `even` selects the same qids in both rows. This was decided from design and counts, before any ext run.

**Comparisons.** Within the row, section 6's comparisons apply unchanged: 30B s2prec vs full, 3B s2prec vs trunc and vote at each feasible point, and both models vs every same-K baseline. Addendum 1 applies to the headline baseline. Against the main set, each arm's Δ (ext minus main) is taken per point on the questions where both rows are `ok`, with section 6's story-clustered paired bootstrap. It is descriptive, and the table labels it as the same questions on the longer recording.

**Machine.** The row runs on host B: A100 80GB, driver 580.126.09, torch 2.6.0+cu126, transformers 4.57.0. That is the same stack as host A, which runs the main set. The harness md5, the priors and the environment are checked against host A before the first run, and the checks are logged. Latency is compared within the row. Any latency comparison across the two rows names the two hosts. If there is time after the main set, `time1` is repeated on host A as a same-host check.

**Not covered here.** LongAudioSpan (English, 20-60 min) gets its own dated addendum once its manifest and loader exist, before it runs.

**Unchanged.** Sections 1-9, Addendum 1 and Addendum 2 stand as written.

### Addendum 4 (2026-09-23 12:16 CDT): LongAudioSpan (English, 20-60 min) runs as its own row

**When.** Written before any run on `data/longaudiospan/`. No LongAudioSpan result exists, and no model has read the set.
- The manifest is final. Host D decoded all 72 recordings at 12:08 CDT. Every decoded sample count equals the FLAC STREAMINFO, so `manifest.jsonl` reproduced the md5 of the 11:45 draft exactly.
- The has_timestamp rule and the handling of three stale option labels (below) were fixed from the question text alone.
- No LongNat or ext result was consulted for any choice below. Each choice follows from the author's decision, the released fields, the counts, or sections 3-8.

**Decision (the author, 2026-09-23).** Add LongAudioSpan's English 20-60 min subset as a second long-audio benchmark, on both models. The author accepted its licence, CC BY-NC-SA 4.0, for evaluation only. The audio is not redistributed.

**Set.** `holvan/LongAudioSpan` at revision `ee735bae311b4a972727225a32e2d8f857198ca4`: the `accuracy` config (4-way multiple choice) on the native recordings. It is built by `code/longaudiospan_build.py` (md5 `bb685f0f24ed55358001060edc91b136`).
- Selection: `language == "en"` and 1200 <= decoded duration <= 3600 s, inclusive. This is LongNat's range. It was fixed before any audio was decoded.
- 72 recordings, 216 questions, 45.8 h. Duration min / median / max: 20.2 / 36.6 / 59.8 min.
  - 20-30 min: 12 recordings, 36 questions.
  - 30-45 min: 46 recordings, 138 questions.
  - 45-60 min: 14 recordings, 42 questions.
- This matches the data report's 72 / 216. Four candidates lie within 60 s of the range but outside it by decoded duration (3641.4, 3648.5, 1178.9 and 1189.1 s), so they are excluded. No metadata duration differs from STREAMINFO by more than 1%; the largest difference is 1 ms.
- Every recording has 3 questions, one per level (perception, understanding, reasoning). The gold label is the released `correct_option`.
- The dataset has no hard subset, so `hard = false` for every question. Section 6's accuracy on hard questions is therefore empty for this row.
- has_timestamp: 59 questions with, 157 without (by bin: 11, 34 and 14 with). A question is `true` if its text or its four options contain a clock-format time. The rule is the regex `(?<![0-9])[0-9]{1,2}[:：][0-9]{2}(?:[:：][0-9]{2})?(?![0-9])`, and `data/longaudiospan/README.md` records it. In all 59, the times are in the options.
- Three questions (M_EN_005_U, M_EN_012_U, M_EN_058_U) keep a stale inner label in their released option text, e.g. "A. C. Around 38:23 ...". They are kept verbatim, and gold is the position letter, as the official scorer grades it.
- The gold letters are uneven: B is gold on 86 of 216 questions (40%).
- `manifest.jsonl` md5 `5f31f054f0d4e2f6d50adb0cccd4e18d`. The set is final, and the first run may start, only when all of these hold on the run host:
  - `FULL_READY` exists;
  - every file passes `sha256sum -c SHA256SUMS`;
  - `manifest.jsonl` still has this md5 (the build reproduces it exactly when every decoded sample count equals STREAMINFO);
  - `python code/longaudiospan_qa.py --selftest` passes;
  - `manifest.json` has sha256 `43af3094a6b7c3b9b29b4a38132feabdfab292b0d06c063940f4e64a9e99afb5` (md5 `015905dfbeb6c008467f052f1025755a`).
- On host D, all but the selftest held after the build. On host B, all five held after the copy, at 12:16 CDT; the selftest ran with no GPU visible (its log).
- If the md5 differs, the new md5 and the reason go into this addendum before any run.

**Settings.** Sections 3-7 apply unchanged: the same harness (`code/longnat_qa.py`, md5 `064e85102ab7c52df5649acbc66206d8`), the same universal priors (the sha1s of section 3), points, arms, budget arithmetic, statistics and latency protocol.
- `code/longaudiospan_qa.py` (md5 `43147522546316bb0f209fb89e9d6a22`) imports the harness without change. It points it at the set with `--data_root data/longaudiospan --out_root results/longaudiospan`, and adds its own md5, the dataset revision and the `manifest.jsonl` md5 to every `meta_*.json`.
- The collector is `code/longaudiospan_table.py` (md5 `377acff5febc0dbd704c5cd1c15068c6`). It runs `code/longnat_table.py`'s own analysis and adds the has_timestamp cut (Comparisons).
- The recordings are 16 kHz mono FLAC, read without resampling. Nothing is fit or tuned on this set.
- By section 4, predicted from the durations before prompt tokens (the table prints the actual counts):
  - 3B full audio and FastV fit on 4 of 72 recordings, all under 21.4 min.
  - The 3B conservative point is INFEASIBLE_K on about 46-48 of 72, above about 33.5 min.
  - The 3B aggressive point fits on all 72, with the shortlist clamped towards m = 1 near 60 min.
  - 30B: everything fits (the largest N is 46,642 of 65,536), so trunc equals full on every recording.

**Subsets.** Section 8's count rule is applied to this set's counts, as the queue applies it: 216 <= 1,000 questions, so every 30B arm runs on all questions, and 72 > 60 stories, so timing uses `time1` for both models. The 3B runs on all questions.
- The driver's default `--q_subset auto` makes this decision. It writes `results/longaudiospan/{Q30,T30,T3}_SUBSET` and logs it to `results/longaudiospan/DECISIONS.log`.
- Each recording's qids sort as `_P`, `_R`, `_U`, so `time1` times the perception question of every recording. Latency depends on the audio and the prompt length, not on the question's level. This is recorded here, not changed.
- Decided from counts only.

**Comparisons.** Within the row, section 6's comparisons apply unchanged:
- 30B s2prec vs full, with the near-lossless criterion (CI lower bound >= -0.03);
- 3B s2prec vs trunc and vs vote, at each feasible point;
- both models vs every same-K baseline. Addendum 1 applies to the headline baseline.

One descriptive cut is added, declared here before any run: every cell split by has_timestamp.
- It shows accuracy on each side, and Δ vs the primary reference (30B full, 3B trunc) with section 6's story-clustered paired bootstrap (10,000 resamples, seed 0).
- There is no multiplicity correction.
- It describes the questions. It does not test whether a model uses time.

The length bins stay descriptive, as in section 6.

With 216 questions, against 815 for the main set's 30B, the intervals will be wider, so the near-lossless criterion is harder to meet. The margin is not changed.

The row is its own table. It is not pooled with LongNat or the ext row, and no Δ across benchmarks is computed: the recordings and the questions differ.

**Machine.** Accuracy runs may use host B, or host A once its main-set queue has finished. Both have A100 80GB, driver 580.126.09, torch 2.6.0+cu126 and transformers 4.57.0, the stack of Addendum 3. Every run's meta records its host.
- Before the first run on each host, the harness md5, the driver md5, the priors and the environment are checked there, and the checks are logged.
- All of this row's timing runs (`time1`) run on one host, host B, each on a GPU running nothing else (section 7). Latency is compared within the row, on that host.
- On host B the author's own jobs have priority: a run starts only on a GPU with no other process and yields if one of those jobs claims the GPU. A yielded run is discarded and redone; it is not a result.
- The data was built on host D, because huggingface.co answered host B with HTTP 429 at 11:55 CDT, and copied host to host. The checks in **Set** run on every run host.

**Unchanged.** Sections 1-9 and Addenda 1-3 stand as written.

### Addendum 5 (2026-09-23 22:45 CDT): deployment timing on LongNat (throughput, reuse, batching)

**When.** Written before any timed run of this addendum. No result of it exists. The section 7 batch-1 cold results (host A, `results/longnat/{qwen3,qwen2_5}/time_main/`) exist and stay printed as they are; nothing here replaces or re-scores them. No accuracy number changes: this addendum measures time and memory only, and every letter it produces is compared with the letter section 7 produced, as an equality check, not as a result.

**Decision (the author, 2026-09-23 22:40 CDT).** Time the pipeline as a well-engineered deployment would run it: encode in bulk, reuse what does not depend on the question, batch questions. Every configuration applies to every arm alike, the references included.

**Script.** `code/longnat_throughput.py` imports `code/longnat_qa.py` (md5 `064e85102ab7c52df5649acbc66206d8`) without change and uses its prompts, windows, selectors, budget arithmetic, Stage-2 fusion, replay and universal priors (the sha1s of section 3). A plumbing smoke on the first two subset stories may fix bugs in the script before the timed runs; it does not change the design, and its timings are not results. The md5 of the script as run is in every `meta_*.json`.

**Machine.** Host C (A100 80GB), GPU0, running nothing else, checked with `nvidia-smi` before every story and recorded (`foreign_pids`). The other A100 on the host may run an accuracy job (section 7). The GPU is held through the host's gate with a timing lock; a run that yields is discarded and redone. Both models run on this one host, so all comparisons below are within the host.

**Models and arms.**
- 30B: noaudio (floor), full (reference), s2prec@cons, s2prec@aggr, s1@cons, s1@aggr, dart@aggr, fastv@aggr.
- 3B: noaudio (floor), trunc (reference), and the same six.
- Section 4's feasibility applies: INFEASIBLE cells are recorded, not timed (3B cons above about 33.4 min, 3B fastv on recordings where full audio does not fit).

**Questions.** Every 4th story in `story_id` order (ranks 0, 4, ..., 88): 23 stories, 20.7-42.9 min, and each story's `time1` question. The stride was fixed from the time budget, before any timing, and uses no accuracy. For amortisation, each story's question count is its actual count in the manifest (13-20).

**Configurations.**
1. **Sanity (batch-1 cold).** Section 7's protocol, `time_one` unchanged, same arms, same shuffled order, on this host. Compared per (story, question, arm) with the host A medians. If the medians differ by more than 10%, the report says the host differs, and every speedup below is computed within this host.
2. **T1 (bulk encoding).** Same as sanity, except the encoder: all 300-s windows of a recording go through the audio tower in one call, with attention held inside each window (30B) or inside each 2-s chunk (3B) by an exact segment mask, and feature extraction runs batched on the GPU. Also timed alone per story: harness loop, loop with segment attention, batched with CPU features, batched with GPU features. Equality: max and mean |diff| of the audio tokens against the harness encoder, in bf16, and identical answer letters.
3. **T2a (per-recording amortisation).** Composed from T1's measured stage times, no new run: per question = prompt + (encoder + query-independent selection) / n_q + thinker prefill. The same rule for every arm. Stage 2 is query-dependent and stays per question.
4. **T2b (audio-prefix KV reuse).** Per recording, encode once and build the KV cache once; per question, run only what the question needs. Single-pass arms (full, trunc, s1, dart, noaudio): the question rows over the cached [prompt prefix, audio]. Stage-2 arms and FastV: the question rows through layers < L over the cached prefix (the tap reads the same rows), then Stage 2's fusion and the replay of the kept tokens from layer L. Timed per component; per question = prompt + (encoder + selection + build) / n_q + question pass (+ fusion + replay). Cached tokens and KV size are recorded per arm.
5. **T3 (batched throughput).** B questions from B different recordings, sorted by N and cut into consecutive groups of B, right-padded, cold from the waveform (encoder included) to the letter. B in {1, 2, 4, 8, 16, 23}; one discarded warm-up batch per (arm, B). Questions/s = questions / summed wall time. An OOM at some B ends that arm's sweep and is reported. Equality: the letters at B = 1 and B = 2 against `time_one` on the smoke stories.
6. **Max B.** On the longest feasible recording of the subset, the largest B whose thinker pass fits in 80 GB, per arm (doubling to the first OOM, capped at 128, then bisection). Not timed; reported with peak memory.

**Metrics.** Median s/question over the 23 stories (sanity, T1, T2a, T2b), questions/s (T3), max B and peak memory. Speedup = reference ÷ arm within the same configuration: 30B vs full, 3B vs trunc. The configurations are not ranked against each other to pick one: every configuration, every arm and every B is reported, including the ones where an arm is slower than its reference, and including OOMs.

**Where the gap is expected to shrink, stated before the runs.**
- T2b: with the audio KV cached, full's per-question cost falls to about noaudio's, while Stage 2 must still re-read the question and replay K tokens per question. s2prec may be slower per question than full under reuse. If so, it is reported as such; the remaining advantage is memory (K instead of N cached audio tokens at the replay, and mK instead of N at the prefix).
- 30B: its fixed cost (about 2.3 s, noaudio) is weight-bound per call. Batching amortises it for every arm, which may raise or lower the ratio.
- 3B: its time is dominated by the audio tower (section 7: trunc encodes fewer windows than the arms that read the whole recording). T1 and T2a shrink that share for every arm.

**Unchanged.** Sections 1-9 and Addenda 1-4 stand as written.
