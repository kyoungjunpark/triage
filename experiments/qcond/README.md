# Question-conditioned Stage-1 predictor

Does an audio-only predictor lose much by not seeing the question? This directory compares the release prior
with a predictor that also reads the question, through a frozen small text encoder and a light audio–question
interaction head. It runs on Qwen2.5-Omni-3B, multiple choice (MMSU, DREAM, RACE).

| File | Where | What |
|---|---|---|
| `extract_qcond.py` | GPU | per item: encoder output per audio token, attention targets, question text |
| `train_qcond.py` | GPU or CPU | fits the predictors, scores held-out items (per-clip Spearman ρ, 95% CI) |
| `dump_scores.py` | GPU or CPU | per-token scores of the question-conditioned head, keyed by `rb_key` |

## What is compared

**Features.** The encoder output `enc` [N, 2048] of `msweep_mcq.build_seq` on the full clip
(`thinker.get_audio_features`). It is what the release prior reads and what Stage 1 scores.

**Targets.** One full-audio forward pass with the item's own prompt (`build_seq`: system prompt, audio, then
question, lettered options and "Answer with the letter of the correct option."). Attention onto each audio token,
summed over all 36 layers and 16 heads, from these query rows:

| Name | Query rows |
|---|---|
| `audio` | the audio rows: the release prior's target (Eq. 1), question-agnostic by causality |
| **`text`** | every row after the audio span: **the question-dependent target** |
| `text_rn` | as `text`, but each (layer, head, row) first normalised to sum 1 over the audio |
| `text_L2` | `text` over layers 0–1 only, on all N tokens: what Stage 2 observes at its cut |
| `last8` | the last 8 rows (`g_last=8`) |
| `last1` | the last row (its logits give the answer letter) |

The extraction stores raw sums. `train_qcond.py` z-scores every target per clip with one function,
`(v - mean) / (std + 1e-6)`, the standardisation of the release prior's fitter.

**Items.** `AA_FULLSET=1`, so every item of the complete set carries its `rb_key` (`mmsu:<row>`, `dream:<row>`,
`race:<question index>:<audio_path>`).

- *Training* = the multiple-choice items the release prior was fit on: MMSU 400 (checked against the IDs in
  `priors/clips/qwen2_5_omni_3b.json`), DREAM 400 (the first 400 rows) and RACE 100 *questions* (see Assumption 3).
- *Evaluation* = every item whose audio the training never saw. For RACE, by default, only questions outside the
  100 reserved articles; `--race_eval audio` keeps every unseen clip instead.
- *Validation*: 15% of the training clips (whole clips, per benchmark) choose the head's rank and epoch count.
  The head is then refit on all training items.

**Predictors** (all scored against the same target on the same held-out items):

| Name | Definition |
|---|---|
| `release_prior` | frozen `priors/qwen2_5_omni_3b.npy` (sha1 `cb521736`), `ridge_pred` as deployed |
| `ridge` | the prior's recipe refit to the target: `ridge_fit` (λ = 10) on the training items' encoder output and z-scored target. Saved as `ridge_<target>.npy`, a drop-in `--prior_npy` |
| `qcond` | `ridge(h_i) + (U q + c)·(V z_i)`: q = frozen all-MiniLM-L6-v2 embedding (384-d, mean-pooled, L2-normalised) of the text after the audio; z_i = standardised h_i; rank r ∈ {16, 32, 64} picked on validation (2,433·r trained weights). U and c start at 0, so training starts exactly at `ridge`, which stays frozen (`--train_w` frees it). Loss: per clip, 1 − Pearson(score, rank-z target), a smooth Spearman (`--loss listnet` is the alternative). AdamW, lr 1e-3, weight decay .05, early stopping, seed 0 |
| `qcond_meanq` | `qcond` with the mean training question for every item: the same head, blind to the question |
| `qcond_swapq` | `qcond` with the question of another item of the benchmark, on other audio |
| `audio_target` | reference: the prior's own target on the same item (how far a perfect question-blind predictor gets) |
| `obs_L2` | reference: `text_L2`, which costs two layers of prefill over all N tokens |

Reported per benchmark: mean per-clip ρ with a 95% bootstrap interval that resamples audio clips (questions on one
clip are not independent), and the paired differences `qcond − ridge`, `qcond − release_prior`,
`ridge − release_prior`, `qcond − qcond_meanq` and `qcond − qcond_swapq`. The last two separate a gain from the
question from a gain from the head's extra capacity or loss. For DREAM and RACE clips with at least 2 held-out
questions, it also prints how much the target changes between questions on the same clip, and whether `qcond`
scores the clip's own question above a sibling's.

## Run

From the repository root, after `. core/env.sh`, with the text encoder `sentence-transformers/all-MiniLM-L6-v2`
in the Hugging Face cache:

```bash
export PYTHONPATH="$AA_ROOT/experiments/overlay:$AA_CODE"
MINILM=$(ls -d $HF_HOME/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/*/ | head -1)
python experiments/qcond/extract_qcond.py --bench dream --selfcheck 3   # hook self-check; exits 1 on any FAIL
python experiments/qcond/extract_qcond.py --bench mmsu                  # likewise dream and race
python experiments/qcond/train_qcond.py --text_model "$MINILM"
python experiments/qcond/dump_scores.py --ckpt "$RESULTS_DIR/qcond/qcond_head_text.pt" --with_ridge
python experiments/analysis/keyproj.py --benches mmsu,dream,race --out "$RESULTS_DIR/qcond/keyproj.json"
```

`--shard i/k` splits one benchmark over k processes (parts i, i+k, ...; a clip and all its questions stay in one
part), and a re-run skips finished parts. We split RACE in two. On A100s the extraction took 24 min for MMSU,
14 min for DREAM and 28 min for each half of RACE. `train_qcond.py` variants: `--target text_rn | last1 | last8`,
`--race_fit articles`, `--race_eval audio`, `--extra_train_frac 0.5`; `--tag _x` keeps their outputs apart.

## Output formats

- `<out_dir>/<bench>/manifest.json`: item and part counts, the fit keys and how they were checked, L, max_sec, model.
- `<bench>/partJJJJofPPPP.pt`: `{'meta', 'items', 'failed'}`. Each item has `rb_key, aid` (audio hash),
  `bench, q, opts, qtext, gold, task, in_prior_fit, rb_in_fit, rb_fit_audio, rb_fit_article, N, s, T, sec,
  mass_err, rn_err` and `targets` {name: float32 [N], raw sums}. `failed` lists every item that could not be
  extracted (OOM or error), with the reason. Nothing is dropped silently.
- `<bench>/partJJJJofPPPP.feats.pt`: {aid: bf16 [N, 2048]}. Load both with `torch.load(..., weights_only=True)`.
- `qcond_results_<target>.json`: config, split counts, rank selection curves, per-benchmark results,
  differences and checks, and the per-item ρ of every predictor (for paired tests).
- `qcond_head_<target>.pt`, `ridge_<target>.npy` (float32 [2049], usable as `--prior_npy`).
- `qcond_scores_<target>.npz` (`dump_scores.py`): `keys` (rb_key), `bench`, `N`, `offsets`, `scores`
  (concatenated float32, token order of `build_seq`'s `enc` on the full clip, higher = keep), `in_train`,
  `train_audio` and `meta`; the layout is in that file's docstring. The optional `scores_ridge` tests a
  Stage-1 arm's plumbing: with it, the arm must reproduce the stock `stage1` arm run with
  `--prior_npy ridge_text.npy`.

## Assumptions

1. **Attention through hooks.** Each decoder layer's `self_attn` forward returns post-softmax weights as `out[1]`
   under eager attention, even with `output_attentions=False`, with `output_attentions=True` as the fallback.
   `--selfcheck` compares the hook targets with the harness's own target functions and with `output_attentions`
   maps, and every item checks that the text rows' attention sums to 1 per row (`mass_err`, warning above 1%).
2. **Which rows are "text".** All positions after the audio span: `<|audio_eos|>`, the question, options and
   instruction, and the chat-template tail. The target sums over all layers, like Eq. 1, not over the first L
   layers as Stage 2 does (that variant is `text_L2`).
3. **RACE fit set.** The release prior was fit on 100 RACE *questions*: the first 100 questions whose article is
   among the first 100 sorted articles. They cover 32 articles (the extraction logs the count).
   `--race_fit articles` trains on all questions of the 100 articles instead.
4. **Same features at fit and eval.** Features and targets use the full clip (`--max_sec 0`, as the 3B
   multiple-choice runs). The release prior itself was fit on clips cut to 45 s with a generic prompt. For the
   audio rows the prompt does not matter, because the question comes after the audio (causal); `--selfcheck`
   checks this by swapping the question.
5. **Standardisation.** eps 1e-6, as the prior's fitter; the multiple-choice harness uses 1e-9. This is
   immaterial at these target scales.
6. **MiniLM recipe.** Mean pooling then L2 normalisation, done with plain `transformers`, so that
   `sentence-transformers` need not be installed. Check the snapshot's `modules.json` (Transformer, Pooling,
   Normalize).
7. **DREAM clips.** Questions on one dialogue are grouped only if AudioBench stores the same audio bytes for each;
   the manifest's `n_aids` shows how many distinct clips there are.
