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

`triage.py merge` writes each arm's accuracy at both budgets to `$RESULTS_DIR/merged/mcq_race_qwen2_5.json`,
to compare with Qwen2.5-Omni-3B's RACE results in Tab. 2 and App. H. Every model and benchmark of the paper
runs the same way, by changing `--model` and `--bench`. `--dry_run` prints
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

Stage 1 with a released prior takes a few lines of NumPy. Here `enc` is the (N, D) array of audio tokens that
your model's encoder passes to the language model:

```python
import numpy as np

w = np.load("priors/qwen2_5_omni_3b.npy")          # D weights and a bias
score = enc @ w[:-1] + w[-1]                        # one score per audio token
K = max(1, int(len(score) * 0.35))                  # keep 35% of the tokens

keep = np.sort(np.argsort(score)[-K:])              # multiple choice: top-K
edges = np.linspace(0, len(score), K + 1).astype(int)
keep = np.array([a + score[a:b].argmax() for a, b in zip(edges[:-1], edges[1:])])   # transcription: bin coverage
```

The language model then reads `enc[keep]` in place of `enc`. This is Stage 1 alone. Stage 2 cuts again inside the
language model, at layer 2 (`triage.py run`).

## 📁 Data

`core/env.sh` sets the data paths and the four models (`AA_M3B`, `AA_M30B`, `AA_VOXTRAL` and `AA_PHI4`). Export
your own before sourcing it. All benchmarks are public: MMSU, DREAM (AudioBench's text-to-speech version),
AudioMarathon-RACE, MMAU-v05.15.25 test-mini, MMAR, LibriSpeech test-clean and test-other, FLEURS (en_us) and
TEDLIUM (the 11 test talks, whole). [REPRODUCE.md](REPRODUCE.md#data) gives the location each script expects and
the version we used. The long-audio studies build their own recordings (see `longaudio/README.md`).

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

`triage.py` runs every cell of Tab. 2 and App. H from three parameters: the model, the benchmark and the budget.
It reads the operating points from `calibration/operating_points.json`.

```bash
python triage.py points --model voxtral        # the operating points (r1, r2) of each budget
python triage.py run --model qwen3 --bench ls_clean --budget aggressive --shard 3   # one shard, e.g. one per GPU
python triage.py merge                         # merge and score every complete cell
```

The models are `qwen2_5`, `qwen3`, `voxtral` and `phi4`. The benchmarks are `mmsu`, `dream`, `race`, `mmau05`,
`mmar`, `ls_clean`, `ls_other`, `fleurs` and `tedlium`. We ran on A100 80GB GPUs, except Qwen 30B's FLEURS and
TEDLIUM cases (GH200). Fitting a prior for Qwen 30B needs more than 80 GB.

**[REPRODUCE.md](REPRODUCE.md)** maps every table and figure to its script. It also covers prior fitting, the
label-free calibration, merging and scoring (accuracy and WER), the other runs and the implementation details.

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
