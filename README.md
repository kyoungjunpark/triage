<div align="center">

# Triage: Audio Token Attention Is Predictable Before the Language Model Runs

*A closed-form linear map on the encoder output tells you which audio tokens a large audio language model will attend to, before the language model runs. Triage cuts the rest.*

[![ICLR 2027](https://img.shields.io/badge/ICLR-2027-4b44ce.svg)](https://openreview.net/forum?id=1DvvJkCmz2)
[![Project page](https://img.shields.io/badge/Project-page-2b6cb0.svg)](https://audio-triage.github.io)
[![PyTorch 2.6](https://img.shields.io/badge/PyTorch-2.6-ee4c2c.svg)](requirements.txt)
[![Transformers 4.57](https://img.shields.io/badge/%F0%9F%A4%97%20Transformers-4.57-ffcc4d.svg)](requirements.txt)
[![Models](https://img.shields.io/badge/LALMs-Qwen2.5--Omni%20%7C%20Qwen3--Omni%20%7C%20Voxtral%20%7C%20Phi--4-15803d.svg)](#-released-priors)
[![License](https://img.shields.io/badge/License-MIT-6b7280.svg)](LICENSE)

<img src="assets/triage_pipeline.png" width="96%" alt="Triage pipeline: the prior scores every audio token on the encoder output; Stage 1 cuts before the language model runs, and Stage 2 cuts again at layer 2">

</div>

## 🔥 News

- **2026-12**: Triage is accepted to **ICLR 2027**. 🎉
- **2026-12**: We release the code, the fitted prior of each model and the sample IDs behind every table, with
  the long-audio studies and their preregistration.

## 💡 Overview

A large audio language model (LALM) turns a minute of speech into 750 to 1,500 tokens and prefills every one.
Image-token pruning often cuts after the language model's first layers, where image tokens draw little
attention. Audio tokens draw much more attention there, and their ranking is still far from final, so a cut
there is poorly guided. A cut before the language model saves more, but it needs a ranking before the model
runs.

**The finding.** The attention an audio token will receive across the whole language model is already
linearly predictable from its encoder output. A linear map, the **prior**, fitted in closed form on
unlabelled audio, predicts this all-layer attention ranking at ρ ≥ .69 on eleven of thirteen LALMs.

**The method.** Triage cuts in two stages.

- **Stage 1** scores every audio token with the prior and cuts before the language model runs: top-K on
  multiple choice, bin coverage (the best token in each of K equal time bins) on transcription. The language
  model only ever sees the shorter sequence.
- **Stage 2** cuts the shortlist again at layer 2 by *precision fusion* of the prior and the attention
  observed there. This is where the question, which the prior never sees, first affects the cut. The kept
  tokens continue from their layer-2 states.
- A **label-free calibration** sets both cut ratios under a conservative or an aggressive budget on how far
  the output may differ from the model's own full-audio output.

<div align="center">
<img src="assets/finding.png" width="92%" alt="Figure 1 of the paper: the prior predicts language-model attention (panel 1); audio is heavily attended and not yet ranked at layer 2 (panel 2); other signals available before the language model predict attention weakly (panel 3)">
</div>

## ✨ Highlights

Four LALMs (Qwen2.5-Omni-3B, Qwen3-Omni-30B, Voxtral-Mini-3B and Phi-4-multimodal) on complete test sets of
three multiple-choice and three transcription benchmarks:

| | Result |
|---|---|
| **Conservative budget** | accuracy falls by a median of .03, and WER rises by a median of .011 |
| **Aggressive budget, transcription** | WER below DART's in all twelve cases, by a median of .138 |
| **Aggressive budget, multiple choice** | at 2.9 to 10× compression, ahead of DART in all twelve cases, by .07 in mean accuracy; its accuracy loss against full audio is 40% smaller than DART's |
| **Context window** | Qwen2.5-Omni-3B fits about 62 minutes of audio instead of 21.8 |
| **Serving** | one A100 serves 6.9× as many concurrent 5-minute streams of Qwen2.5-Omni-3B at the most compressive point |

DART is, on average, the strongest baseline that cuts before the language model. The paper also compares
against SpeechPrune, FastV, HeadRouter, energy VAD, uniform pooling and random selection.

## 🚀 Quick start

```bash
git clone https://github.com/kyoungjunpark/triage.git && cd triage
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt     # the versions we used, on Python 3.11 (pip may warn that transformers 4.57.0 is yanked)
. core/env.sh                       # sets AA_ROOT, AA_CODE, RESULTS_DIR and the data paths
mkdir -p "$RESULTS_DIR"
bash core/verify.sh                 # CPU only: imports, selectors, the ridge solver and every shipped prior
```

Download the models into `HF_HOME` first (offline mode is on) and point the data variables at the benchmarks
(see [Data](#-data)). Then:

```bash
# 1. Screen a new model: one unlabelled forward pass checks whether a linear prior is likely to work (Tab. C.3)
python core/screen_transfer.py --arch qwen2_5 --model "$AA_M3B"

# 2. Fit a prior in closed form from unlabelled clips of several benchmarks, or use priors/
#    (writes $RESULTS_DIR/universal_prior_qwen2_5_audio.npy)
python analysis/cross_type_universal.py --types race,mmsu,dream,librispeech \
  --model_id "$AA_M3B" --arch qwen2_5 --data_root "$AA_DATA_ROOT"

# 3. Reproduce one cell of Tab. 2: Triage and every baseline on RACE at both operating points, then score it
python triage.py run --model qwen2_5 --bench race
python triage.py merge
```

Every model and benchmark of the paper runs the same way, by changing `--model` and `--bench`. `--dry_run` prints
the runner commands, and `--shard I` runs one shard so that shards can go to different GPUs (see
[Reproducing the paper](#-reproducing-the-paper)).

## 📦 Released priors

Each prior is one linear map on the encoder output (a ridge solution, stored as weights plus bias), fitted
once per model and shared by every task.

| Model | Prior | Fitted on |
|---|---|---|
| Qwen2.5-Omni-3B | `priors/qwen2_5_omni_3b.npy` | RACE, MMSU, DREAM and LibriSpeech clips |
| Qwen3-Omni-30B-A3B-Instruct | `priors/qwen3_omni_30b.npy` | RACE, MMSU, DREAM and LibriSpeech clips |
| Voxtral-Mini-3B-2507 | `priors/voxtral_mini_3b.npy` | RACE, MMSU and DREAM clips |
| Phi-4-multimodal-instruct | `priors/phi4_multimodal.npy` | RACE, MMSU and DREAM clips |

`priors/clips/` lists the clips each prior was fitted on (see its `NOTES.md`). The Qwen2.5-Omni-3B prior is for
research and evaluation use only, under that model's license (see [License](#-license)).

## 📁 Data

`core/env.sh` gives the data paths and the four models: `AA_M3B` (Qwen2.5-Omni-3B), `AA_M30B`
(Qwen3-Omni-30B-A3B-Instruct), `AA_VOXTRAL` (Voxtral-Mini-3B-2507) and `AA_PHI4` (Phi-4-multimodal-instruct at
revision `93f923e1a7727d1c4f446756212d9d3e8fcc5d81`, where `hf download --revision` puts it in `HF_HOME`). Export
your own before sourcing it. All benchmarks are public:

| Benchmark | Location | Source (Hugging Face, revision we checked) |
|---|---|---|
| MMSU | `$AA_DATA_ROOT/mmsu/*.parquet` | `ddwang2000/MMSU` @ `548e2283` (the files under `data/`) |
| DREAM (AudioBench text-to-speech version) | `$AA_DATA_ROOT/audiobench/dream_tts_mcq_test/` | `AudioLLMs/dream_tts_mcq_test` @ `a495d7c2` |
| AudioMarathon-RACE | `$AA_DATA_ROOT/audiomarathon/race_audio/race_benchmark.json` and its audio | `Hezep/AudioMarathon` @ `ef00ea04` |
| MMAU-v05.15.25 test-mini | `$AA_DATA_ROOT/mmau_v05/` (`test_mini.parquet` and the official `mmau-test-mini.json`) | `gamma-lab-umd/MMAU-test-mini` @ `ccd9696c`, the json from MMAU's GitHub |
| MMAR | `$AA_DATA_ROOT/benchmarks/MMAR/` (`MMAR-meta.json` and `audio/`) | `BoJack/MMAR` @ `3bd05112` (extract `mmar-audio.tar.gz` into `audio/`) |
| LibriSpeech test-clean and test-other | `$AA_LS/*.parquet` and `$AA_LS_OTHER/*.parquet` | `openslr/librispeech_asr` @ `71cacbfb` |
| FLEURS (en_us) | `$AA_FLEURS/parquet-data/en_us/test-0000.parquet` | `google/fleurs`, branch `refs/convert/parquet`, file `en_us/test/0000.parquet` (renamed) |
| TEDLIUM (the 11 test talks, whole) | `$AA_TEDLIUM` (default `$AA_DATA_ROOT/benchmarks/tedlium_long/data/test.parquet`) | `distil-whisper/tedlium-long-form` @ `ea3a7847`, its test parquet file (renamed) |
| QuALITY stories read by LibriVox volunteers (App. C.6) | `$AA_DATA_ROOT/longnat` and `longnat_ext`, built by `longaudio/natural/longnat_build.py` | LibriVox and the Internet Archive (see `longaudio/README.md`) |

## 🗂️ Repository layout

| Folder | Contents |
|---|---|
| `core/` | Launchers for fitting a prior, the transcription calibration grids, the fixed-sample runs and the screen; `env.sh` and `verify.sh` |
| `calibration/` | The label-free rule, the operating points it set, its calibration draws and the Qwen transcription grids |
| `priors/` | The prior of each model and the clips it was fitted on |
| `experiments/` | The complete-set runners (Tab. 2 and App. H), merging and scoring, efficiency, the trained resampler, the question-conditioned predictor and the sample IDs |
| `longaudio/` | The long-audio studies of App. C.5 and C.6, with their protocol and preregistration (see its README) |
| `baselines/`, `lib/`, `analysis/` | The fixed-sample runners, the shared modules they import, and prior fitting |
| `assets/` | The figures in this README |

## 🧪 Reproducing the paper

<details>
<summary><b>Where each result comes from</b></summary>

| Result | Code |
|---|---|
| Tab. 2; Tabs. H.3–H.5 and H.8 (complete test sets) | `triage.py run` and `triage.py merge`, which call the runners in `experiments/overlay/` (Qwen; Voxtral and Phi-4 on TEDLIUM) and `experiments/overlay_xarch/` (Voxtral and Phi-4 on LibriSpeech, FLEURS and multiple choice) |
| Tab. H.7 (MMAU-v05, MMAR) | `triage.py run --bench mmau05` or `mmar`, which also writes the free-text answers that each benchmark's official evaluator scores |
| Tab. G.2 (restarted against continued baselines) | the restart arms `fastvN`, `headrouter` and `fastv` of the same runs |
| Tabs. D.5 and D.6 (waveform speed-up) | the `speed` and `speed_tri` arms; `experiments/analysis/spdmcq.py`, `spdsplit.py` and `spdtri_check.py` |
| Tab. C.5 (one prior over six benchmarks) | `experiments/overlay/cross_type_universal_rb.py` |
| Tab. E.4 (the first layer's readout) | `experiments/analysis/keyproj.py` |
| Tab. E.5 (question-conditioned predictor) | `experiments/qcond/` (see its README) |
| App. E.2 (trained resampler) | `experiments/resampler/`: `perceiver_resampler_mmau05.py` runs it, `perceiver_resampler.py` is the Perceiver module it imports (md5-pinned) and `mmau05_split.py` defines the MMAU-v05 speech split and writes its manifest |
| App. G.4 (Segmentwise pruning with its published settings) | `experiments/overlay/asr_full_matrix_rb_seg.py` (`asr_full_matrix_rb.py` plus the published-settings arms) |
| Tab. H.1 and Fig. 5 (iso-quality) | the multiple-choice runner at five ratios; `experiments/analysis/iso.py` |
| Tab. I.1 (the pipeline timed end to end) | `experiments/efficiency/e2e_bench.py` and `batch_real.py` |
| Tab. C.2 (prefill against audio length, three models) | `experiments/efficiency/qwen_prefill_scaling.py`, `voxtral_prefill_scaling.py` and `phi4_prefill_scaling.py` |
| Tab. I.2 (ASR → text cascade) | `experiments/overlay/cascade_text_rb.py`; `experiments/analysis/gen_cascade.py` |
| Tab. I.3 (time to first token against the cascade) | `experiments/efficiency/early_cut_efficiency.py --time_encoder` (ours) and `latency_cascade.py` (the cascade) |
| App. F.1 (operating points) | `triage.py calibrate` and `triage.py rule`; all 48 points are in `calibration/operating_points.json` (`triage.py points`) |
| Paired tests and tallies | `experiments/analysis/pairs_asr.py`, `pairs_x.py`, `sp_pairs.py` and `tally.py` |
| The prior; the screen of Tab. C.3 | `core/train_prior.py` and `analysis/cross_type_universal.py`; `core/screen_transfer.py`, a thin runner for `analysis/integration_probefree.py` (encoder-integration measures from the weights and a few unlabelled clips, nothing fitted) |
| Fixed-sample ablations and design studies | `core/run_mcq.py`, `core/run_asr.py` and `baselines/` |
| Tabs. C.6 and C.7 and the 80-minute paragraph (needle in a haystack) | `longaudio/needle/` |
| Tabs. C.8 to C.10 and the batched serving of App. C.6 (natural recordings) | `longaudio/natural/` |

</details>

<details>
<summary><b>Complete-test-set runs</b></summary>

`triage.py` runs every cell of Tab. 2 and App. H from three parameters: the model, the benchmark and the budget. It
reads the operating point from `calibration/operating_points.json` and calls the runners with the arms, shards
and settings we used.

```bash
python triage.py points --model voxtral                       # the operating points (r1, r2) of each budget
python triage.py run --model qwen2_5 --bench mmsu --dry_run    # print the commands of one cell
python triage.py run --model qwen2_5 --bench mmsu              # both budgets, every shard in turn
python triage.py run --model qwen3 --bench ls_clean --budget aggressive --shard 3   # one shard, e.g. one per GPU
python triage.py merge                                        # merge and score every complete cell
```

The models are `qwen2_5`, `qwen3`, `voxtral` and `phi4`. The benchmarks are `mmsu`, `dream`, `race`, `mmau05` and
`mmar` (multiple choice), and `ls_clean`, `ls_other`, `fleurs` and `tedlium` (transcription). MMAU-v05 and MMAR use
the MMSU points, and test-other uses the test-clean points. On MMSU, DREAM and RACE a cell also runs SpeechPrune,
and on MMAU-v05 and MMAR the Qwen models also write free-text answers. Both use four shards, so they run with
shards 0 to 3. On TEDLIUM a shard is a group of talks. On a shared GPU, `AA_MEMCAP=0.3` holds every job to that
fraction of the GPU's memory. Every arm is computed item by item, except that the
multiple-choice random baseline draws from one seeded stream per process, so it matches our numbers only with
our shard counts.

**Arms.** Triage is `s12_cont` on transcription and `stage12` on multiple choice. Stage 1 alone is `s1_cov` (bin
coverage) or `stage1` (top-K), and `fastvS_cont` is the observed-only cut. Baselines are `pool`, `vad`, `random`,
`dart` and `sp` (SpeechPrune), the continued mid-prefill `fastvN_cont` and `headrouter_cont` on transcription and
`fastv_cont`, `fastv_all_cont`, `headrouter_cont` and `headrouter_uni_cont` on multiple choice, and the speed-up
`speed` (alone) and `speed_tri` (then Triage). The restart arms of Tab. G.2 are `fastvN`, `headrouter` and `fastv`.
`AA_RB_MOE_FAST=1` gives Qwen 30B's expert layers a bit-identical faster forward; the efficiency scripts time the
stock forward.

</details>

<details>
<summary><b>Label-free calibration</b></summary>

The rule is described in App. F.1. `triage.py calibrate` runs the deployed method (both stages, continued from
layer 2, the released prior) over the rule's grid of `r1` and `r2`, on the draws in `calibration/ids/`. `triage.py
rule` then reads every calibration run and writes the points.

```bash
python triage.py calibrate --model voxtral --bench ls_clean   # any model with mmsu, dream, race, ls_clean, fleurs or tedlium
python triage.py rule               # writes $RESULTS_DIR/calib/grids/operating_points.json
python triage.py points --verify    # re-derives the twelve Qwen transcription points from our grids (CPU, seconds)
```

The Qwen transcription grids score each candidate with a prior fitted on that benchmark's own unlabelled clips
(App. F.1). `triage.py calibrate` runs them on LibriSpeech and FLEURS, and our TEDLIUM grids are in
`calibration/grids_qwen_asr/`.

</details>

<details>
<summary><b>Other runs</b></summary>

These scripts run directly. Set `PYTHONPATH="$AA_ROOT/experiments/overlay:$AA_CODE"` for `experiments/overlay/`
and `experiments/resampler/`, and `PYTHONPATH="$AA_CODE"` for `experiments/efficiency/`.

```bash
# ASR -> text cascade: Whisper-small.en transcribes once, then each model answers from the transcript as text
mkdir -p "$RESULTS_DIR/gen"
python experiments/overlay/cascade_text_rb.py --stage whisper --bench mmau05 --data_root "$AA_DATA_ROOT" \
  --transcripts "$RESULTS_DIR/gen/whisper_small_en_mmau05.json"
python experiments/overlay/cascade_text_rb.py --stage answer --bench mmau05 --model_id "$AA_M3B" --arch qwen2_5 \
  --data_root "$AA_DATA_ROOT" --transcripts "$RESULTS_DIR/gen/whisper_small_en_mmau05.json" \
  --out "$RESULTS_DIR/gen/cascade_qwen2_5_mmau05.json"
# one prior over six benchmarks (refits per type; leave AA_FULLSET unset)
python experiments/overlay/cross_type_universal_rb.py --types race,mmsu,dream,librispeech,mmar,mmau05 \
  --model_id "$AA_M3B" --arch qwen2_5 --data_root "$AA_DATA_ROOT" --n_train 150 --n_test 200 --max_sec 45
# efficiency: the audio is the first TEDLIUM talk ($AA_TEDLIUM), tiled to --sec (Qwen 30B: --arch qwen3,
# --model_id "$AA_M30B", its prior and --sec 2400)
python experiments/efficiency/e2e_bench.py --arch qwen2_5 --model_id "$AA_M3B" --prior_npy priors/qwen2_5_omni_3b.npy \
  --sec 300 --task asr --r1 0.85 --r2 0.65 --T 64 --iters 3 --arms full,bincov,triage2,fastv,speed --selfcheck \
  --out "$RESULTS_DIR/e2e_qwen2_5_300s_asr.json"
python experiments/efficiency/batch_real.py --arch qwen2_5 --model_id "$AA_M3B" --sec 300 \
  --prior_npy priors/qwen2_5_omni_3b.npy --points mcq:0.85:0.20,mcq:0.50:0.10,asr:0.85:0.65,asr:0.80:0.50 \
  --T 64 --out "$RESULTS_DIR/batch_real_3b_300s.json"
python experiments/efficiency/qwen_prefill_scaling.py --model 3b --secs 30,120,300,600   # Tab. C.2; voxtral_ and phi4_ alike
# Tab. I.3: our time to first token (encoder and prefill with the cut at layer 2; Qwen 30B: --frac 0.20 --r1 0.65)
python experiments/efficiency/early_cut_efficiency.py --arch qwen2_5 --model_id "$AA_M3B" --sec 300 --frac 0.10 --r1 0.50 \
  --L_cuts 2 --time_encoder --out "$RESULTS_DIR/ttft_qwen2_5_300s.json"
python experiments/efficiency/latency_cascade.py --arch qwen2_5 --model_id "$AA_M3B" --secs 30,60,300   # the cascade
# Segmentwise pruning: our setting and the published one
AA_RB_SKIP_MK=1 python experiments/overlay/asr_full_matrix_rb_seg.py --bench librispeech --arch qwen2_5 \
  --tag ls_clean_3b_seg --all_clips --min_tok 2 --prior_npy priors/qwen2_5_omni_3b.npy --asr_prompt cookbook \
  --deploy_max_new_tokens 256 --selection_context prompt_only_selfdistill --r1 0.80 --keeps 0.65,0.50 \
  --only segwise,segwise_orig,segwise_origK --outdir "$RESULTS_DIR"
# trained resampler on the MMAU-v05 speech items (seeds 0, 1 and 2)
python -u experiments/resampler/perceiver_resampler_mmau05.py --split_seed 0 --init_seed 0 \
  --manifest experiments/resampler/mmau05_speech_split.tsv \
  --expect_split_sha1 2b576f85db4692143a0dbb861f18f00c47133b08 --n_train 120 --n_test 150 --g_last audio \
  --fracs 0.10,0.25,0.50 --steps 4000 --prior_npy priors/qwen2_5_omni_3b.npy --mem_frac 0.30 \
  --out "$RESULTS_DIR/perceiver_mmau05_s0.json"
# question-conditioned predictor and the first layer's readout: experiments/qcond/README.md
# long audio (App. C.5 and C.6): longaudio/README.md
```

</details>

<details>
<summary><b>Merging and scoring</b> (CPU only)</summary>

```bash
python triage.py merge [--in DIR] [--out DIR]                   # every complete cell: accuracy or corpus WER per arm
python experiments/analysis/tally.py "$RESULTS_DIR/merged"      # ours against every baseline; AA_TALLY_EXCLUDE=speed
export AA_MERGED="$RESULTS_DIR/merged"                          # read by the next three
python experiments/analysis/pairs_asr.py <merged_name> ...      # paired bootstraps
python experiments/analysis/pairs_x.py <arch> <bench,...>
python experiments/analysis/sp_pairs.py <arch> <bench,...>      # Triage and top-K against SpeechPrune
python experiments/analysis/gen_cascade.py "$RESULTS_DIR/merged" experiments/   # Tab. I.2: free-text answers and the cascade
```

`triage.py merge` reads what `triage.py run` wrote to `$RESULTS_DIR/{mcq,sp,asr,ted,gen}/` (or `--in`) and writes
one file per cell to `$RESULTS_DIR/merged/` (or `--out`): `mcq_<bench>_<arch>.json`, `asr_<set>_<3b|30b|voxtral|phi4>.json`
and `ted_<3b|30b|voxtral|phi4>.json`, each with a `.log`. It merges a cell only when both budgets have every shard,
and `merge_score.py` refuses a missing or repeated item. A multiple-choice shard smaller than the fixed-sample
evaluation reserve carries an `INVALID ... eval reserve` note, which does not apply to complete-set shards; `merge`
accepts it, and any other `INVALID` stops the merge. For TEDLIUM, set `AA_TED_GOLD` to a JSON file that maps
each talk index to `{"text": <reference>}`. The official MMAU and MMAR `evaluation.py` files are not included. Take
them from each benchmark's GitHub repository (MMAR's is github.com/ddlBoJack/MMAR; the copy inside the Hugging Face
dataset reads a different answer key), and put them at `experiments/mmau/evaluation.py` and `experiments/mmar_eval/evaluation.py`, and `merge` scores the free-text
answers with them. It also copies the free-text answers and the cascade outputs (*Other runs*) next to the merged
files, where `gen_cascade.py` reads them.

</details>

<details>
<summary><b>Fixed-sample studies</b></summary>

The fixed-sample studies (the design sweeps and ablations on the ablation samples), the prior fit and the
Qwen transcription calibration grids run through the launchers in `core/`.

```bash
# fit a prior on several benchmarks at once; the released priors used race,mmsu,dream,librispeech (the default)
# on Qwen 3B and 30B, and race,mmsu,dream on Voxtral and Phi-4 (priors/clips/NOTES.md); --types also takes mmar
python analysis/cross_type_universal.py --types race,mmsu,dream,librispeech --model_id "$AA_M3B" --arch qwen2_5 \
  --data_root "$AA_DATA_ROOT"
# a Qwen transcription calibration grid (50 and 50 clips; 25 and 25 on Qwen 30B); calibration/grids_qwen_asr/
# holds ours, each with its settings
CUDA_VISIBLE_DEVICES=0 python core/calibrate_asr.py --arch qwen2_5 --bench librispeech --tag ls_3b \
  --n_cal 50 --n_test 50 --outdir "$RESULTS_DIR"
python core/pick_ops_asr.py "$RESULTS_DIR/asr_calib_wer_ls_3b.json"     # the two points
# run multiple choice and transcription on the fixed samples
AA_SKIP_LOCAL_FIT=1 python core/run_mcq.py --bench mmsu --model_id "$AA_M3B" --arch qwen2_5 \
  --data_root "$AA_DATA_ROOT" --n_train 400 --n_test 400 --L 2 --prior_npy priors/qwen2_5_omni_3b.npy \
  --ops "conservative:<r1>,<r2>;aggressive:<r1>,<r2>"
CUDA_VISIBLE_DEVICES=0 python core/run_asr.py --bench librispeech --arch qwen2_5 --tag ls_3b --n_test 300 \
  --keeps 0.65,0.50 --selection_context prompt_only_selfdistill --only s1_cov,random,dart --outdir "$RESULTS_DIR"
python analysis/corpus_wer.py "$RESULTS_DIR"/asr_full_matrix_ls_3b.json --arms full,s1_cov_0.65
# screen a new model before fitting its prior (Tab. C.3)
python core/screen_transfer.py --arch qwen2_5 --model "$AA_M3B"
```

`run_mcq.py` needs the standard split (400 and 400 for MMSU and DREAM, 100 and 400 for RACE), always takes `--ops`,
and skips its local fit only with `AA_SKIP_LOCAL_FIT=1`. The transcription runners select tokens without the
reference transcript (`--selection_context prompt_only_selfdistill`, the default). Two optional
transcription baselines need weights in `$AA_WEIGHTS_DIR`: `vadnn` (Silero VAD, `silero_vad.jit`) and `wordonset`
(wav2vec2-base-960h in `w2v/`). WER uses Whisper's English normaliser, which is included in `lib/`.

</details>

<details>
<summary><b>Implementation notes</b></summary>

- **Continuation from the cut layer.** Every complete-set run cuts at layer 2 inside the same forward pass. From the
  cut layer on, forward pre-hooks pass on only the kept positions of the hidden states, attention mask, position
  ids and cache positions, and the cache drops the removed tokens, so the kept tokens keep their layer-2 states
  and position ids. Triage's Stage 2 and the continued baselines share this code. `AA_RB_VALCONT=<n>` checks on
  `n` clips that keeping every token reproduces the full-audio decode. The restart arms re-run the language
  model on the kept encoder outputs and appear only in Tab. G.2.
- **Stage 2's query rows.** On transcription, Stage 2 sums the attention a shortlist token receives from every
  prompt row (`--obs_rows all`, the default of every transcription runner). On multiple choice it uses the
  prompt-suffix rows (`--obs_rows text`). FastV_N always reads the last min(8, suffix) rows.
- **Priors.** Every complete-set run loads the released prior (`--prior_npy`, or `--use_prior` on long form) and
  fits nothing; the Qwen transcription outputs record its SHA-1. On transcription, `--selection_context
  prompt_only_selfdistill` keeps selection on the prefill prompt alone and the decoding cap fixed; its
  self-distillation part only sets the target of a local fit, which `--prior_npy` skips. Every calibration run uses it too, except the Qwen
  transcription grids, which score their candidates with a prior fitted on that benchmark's own unlabelled clips
  (App. F.1). App. G.3 lists the other studies that fit their own prior by design.
- **Operating points** (App. F.1). The label-free rule sets all 48 (`calibration/operating_points.json`: `r1`, `r2`,
  the worse-split drop and the rule's flags); MMAU and MMAR reuse each model's MMSU points, and test-other the
  test-clean points. The calibration runs use the deployed method (both stages, continued from layer 2, the
  released prior) on the draws in `calibration/ids/`, and `label_free_rule.py` reads their outputs, applies the rule
  and writes the points. The drop is the fall in the probability of the model's own full-audio answer on multiple
  choice, and the WER against its own full-audio transcript on transcription. The Qwen transcription points come
  from the grids in `calibration/grids_qwen_asr/` (`pick_ops_asr.py`, or `label_free_rule.paper_rule`, on them
  returns all twelve). Four conservative points have no candidate within the budget and take the smallest drop
  (Qwen 3B FLEURS and TEDLIUM, Voxtral MMSU and TEDLIUM). On Qwen 3B FLEURS the two-points clause puts the
  aggressive point at a drop of .204. `pick_ops.py --check` prints the drop of any given point on the worse split
  and PASS or FAIL against its budget.
- **Voxtral's padding.** Voxtral encodes audio in 30-second windows, so a short clip ends in padding tokens. With
  `AA_RB_REALTOK=1`, set on every Voxtral run, every selector picks only from the real-audio tokens, `K = r2 * N_real`,
  and compression counts real tokens.
- **Efficiency.** `e2e_bench.py` times the deployed pipeline: the encoder, the prior's scores and Stage-1
  selection, the prefill with the layer-2 cut inside the same forward pass, and decoding of 64 tokens from the
  cache the cut leaves. Stage 2 computes only the attention rows it needs, inside the SDPA call, and `--selfcheck`
  compares those rows with eager attention. Its `bincov` arm is Stage 1 alone (bin coverage); `triage2` is a
  top-K shortlist, the prompt suffix's attention and precision fusion, and at the transcription operating points
  it keeps the same K1 and K as transcription Triage. `batch_real.py` serves batches from these caches; it checks
  its decoding against `generate()` token for token and prints a warning when they differ. Tab. I.3 times our side with `early_cut_efficiency.py --time_encoder`, a
  loop over the language-model layers with the cut at layer 2, as its caption says. Tab. C.2 times
  whole language-model forwards on synthetic audio, full against the first K audio tokens (`*_prefill_scaling.py`).
- **Baseline settings.** HeadRouter's released head profiles (`hr_cfg/`) cover Qwen 3B only; on the other models
  the runners weight the heads uniformly, and `headrouter_uni_cont` runs the uniform version on Qwen 3B (App. G.4).
  `segwise` is our Segmentwise setting (the encoder's self-attention summed over all layers and heads, one token in
  each of K equal segments). `segwise_orig` uses the published one (the last encoder layer, 10 segments), and
  `segwise_origK` also fills the leftover slots, so it keeps exactly K tokens.
- **Test sets and sample IDs.** The main tables score every item of each test split: MMSU 5,000, DREAM 1,913,
  AudioMarathon-RACE 820, MMAU-v05 1,000, MMAR 1,000 (997 scoreable), LibriSpeech test-clean 2,620 and test-other 2,939,
  FLEURS 647 and TEDLIUM 11 talks. `experiments/sample_ids/` lists the items of every prior fit, ablation sample,
  calibration draw and evaluation set, and the items no choice saw (see its README). The fixed-sample studies draw
  RACE items from the 483 questions on the 137 articles not set aside for the prior's fit.

</details>

<details>
<summary><b>Hardware</b></summary>

Every case of Qwen 3B, Voxtral and Phi-4, and Qwen 30B's multiple-choice, LibriSpeech and long-audio cases, ran on
A100-80GB GPUs (x86; PyTorch 2.6, Transformers 4.57, bf16). Qwen 30B's FLEURS and TEDLIUM cases ran on GH200s
(96 GB, aarch64; PyTorch 2.7.1 with CUDA 12.8, Transformers 4.57, bf16). Each case ran on one platform, and
every speedup is a ratio taken within one platform. The end-to-end timings and batched serving ran on one A100.
Fitting a prior needs attention from every layer, which for Qwen 30B does not fit in 80 GB.

`bash core/verify.sh` checks the setup on the CPU: it imports every module, runs `--help` on each entry point,
tests the selectors and the ridge solver on synthetic data and loads every shipped prior; the data-loader step
needs MMSU and LibriSpeech on disk. `CUDA_VISIBLE_DEVICES=0 bash core/verify.sh --gpu` also runs short
multiple-choice, transcription and screening runs.

</details>

## 📝 Citation

If you find Triage useful, please cite:

```bibtex
@inproceedings{triage2027,
  title     = {Audio Token Attention Is Predictable Before the Language Model Runs},
  author    = {Park, Kyoungjun and Li, Yunzhe and Qiu, Lili},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027},
  url       = {https://openreview.net/forum?id=1DvvJkCmz2}
}
```

## 📄 License

The code is released under the [MIT License](LICENSE). [NOTICE](NOTICE) lists the files under other terms.
The Qwen2.5-Omni-3B prior follows that model's Qwen Research License, which allows research and evaluation use
only (Built with Qwen). The manifests of the natural recordings keep QuALITY's CC BY 4.0, and HeadRouter's head
profiles (`hr_cfg/`) and Whisper's English normaliser in `lib/` keep their Apache 2.0 license. The models and
benchmarks keep their own licenses.
