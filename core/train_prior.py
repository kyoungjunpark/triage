#!/usr/bin/env python3
"""(A) Train the Stage-1 prior and save it.

The prior is a closed-form ridge, one weight per frozen-audio-encoder dimension plus a bias, fit
on UNLABELLED clips against the model's own summed attention. No gold answer, no transcript, no
gradient step: for each clip we run one eager forward, read the attention target g, z-score it
within the clip, and solve a single ridge system over the pooled (encoder-state, target) pairs.

The attention target and the solver are IMPORTED from the release tree, so this file cannot
drift from them:

    _audio_rows_g  <- cross_type_universal   (target 'audio': audio->audio attention, all layers)
    build_seq      <- msweep_mcq             (chat template, encoder features, audio span)
    ridge_fit      <- probe_learnability     (the closed form, lam=10)
    standard_split <- msweep_mcq             (THE fit/eval split every MCQ table shares)

What IS restated here is the five-line glue between them (truncate, wrap the clip in a generic
prompt, call the target, z-score). It matches `cross_type_universal.encg` line for line; it is
restated because encg is a closure inside that script's main(), not a module-level function.

The released priors (priors/) pool several benchmarks, four types on the Qwen models and three on
Voxtral and Phi-4 (priors/clips/ and experiments/sample_ids/README.md list the clips); they were fitted
with analysis/cross_type_universal.py. This script fits one benchmark with the same target and solver.

The generic prompt matters and is not a placeholder: the deployed prior is fit under
"Describe what you hear in the audio." with dummy options, NOT under each benchmark's real
question, so that one prior serves every task. Keep it.

Output: <out_dir>/universal_prior_<arch>_audio.npy, a float32 vector of length D+1
(D encoder dims + bias). That name and shape are what the downstream scripts already accept:
    msweep_ablation.py --prior_npy <file>        (any path; the array must be a 1-D float [w; b])
    experiments/overlay/asr_full_matrix_rb.py --prior_npy <file>

Run:
    python train_prior.py --bench mmsu --model_id Qwen/Qwen2.5-Omni-3B --arch qwen2_5 \
        --data_root "$AA_DATA_ROOT" --out_dir "$RESULTS_DIR"
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

import aa_core

aa_core.on_path()

from model_loader import load_thinker                                    # noqa: E402
from probe_learnability import ridge_fit, ridge_pred, spearman           # noqa: E402
from msweep_mcq import (load_race, load_mmsu, load_dream,  # noqa: E402
                        build_seq, standard_split, FIT_N)
from cross_type_universal import _audio_rows_g                           # noqa: E402

LOADERS = {'race': load_race, 'mmsu': load_mmsu, 'dream': load_dream}

# The generic shell the deployed prior is fit under (cross_type_universal.py).
GQ = 'Describe what you hear in the audio.'
GO = ['one', 'two', 'three', 'four']


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--bench', default='mmsu', choices=list(LOADERS))
    p.add_argument('--model_id', required=True)
    p.add_argument('--arch', default='qwen2_5')
    p.add_argument('--device', default='cuda')
    p.add_argument('--data_root', default=os.environ.get('AA_DATA_ROOT', ''),
                   help='MCQ benchmark root; defaults to $AA_DATA_ROOT (see env.sh)')
    p.add_argument('--max_sec', type=float, default=45,
                   help='truncate each clip to this many seconds (0=off); 45 is the fitter default')
    p.add_argument('--split', default='standard', choices=('standard', 'first_n'),
                   help="'standard' = msweep_mcq.standard_split, i.e. the FIT_N[bench] clips every "
                        "downstream MCQ table excludes from its eval set (the released priors pool "
                        "several benchmarks; see analysis/cross_type_universal.py). 'first_n' = the first --n_train clips the loader returns, which "
                        "is for smoke runs only; the result "
                        "is NOT comparable to a paper float.")
    p.add_argument('--n_train', type=int, default=0,
                   help='number of fit clips for --split first_n (ignored by --split standard, '
                        'which takes FIT_N[bench])')
    p.add_argument('--n_holdout', type=int, default=0,
                   help='extra clips, disjoint from the fit set, used only to print a held-out '
                        'Spearman rho(prediction, target) as a did-it-train check. 0 = skip.')
    p.add_argument('--out_dir', default=os.environ.get('RESULTS_DIR', ''))
    p.add_argument('--out', default='', help='full output path; overrides --out_dir naming')
    a = p.parse_args()

    if not a.data_root:
        sys.exit('[train_prior] set --data_root or $AA_DATA_ROOT (see env.sh)')
    if not a.out and not a.out_dir:
        sys.exit('[train_prior] set --out, --out_dir, or RESULTS_DIR')
    if a.split == 'first_n' and a.n_train <= 0:
        sys.exit('[train_prior] --split first_n needs --n_train > 0')

    dev = a.device
    proc, thinker, audio_tok = load_thinker(a.model_id, a.arch, dev, attn='eager')

    # --- fit clips -----------------------------------------------------------------------
    if a.split == 'standard':
        fit, rest = standard_split(a.bench, a.data_root, LOADERS)
        n_fit_expected = FIT_N[a.bench]
    else:
        fit, rest = LOADERS[a.bench](a.data_root, a.n_train, max(4, a.n_holdout))
        fit = fit[:a.n_train]
        n_fit_expected = a.n_train
    hold = rest[:a.n_holdout] if a.n_holdout else []
    print('[train_prior] bench=%s split=%s fit=%d (expected %d) holdout=%d'
          % (a.bench, a.split, len(fit), n_fit_expected, len(hold)), flush=True)

    # --- verbatim from cross_type_universal.encg ------------------------------------------
    def encg(wav):
        if a.max_sec > 0 and len(wav) > int(a.max_sec * 16000):
            wav = wav[:int(a.max_sec * 16000)]
        it = {'wav': wav, 'q': GQ, 'opts': GO, 'gold': 'A'}
        pf, enc, tr, s, _ = build_seq(proc, thinker, audio_tok, it, dev, a.arch)
        g = _audio_rows_g(thinker, pf, enc, tr, s, dev)
        return enc.float().cpu().numpy(), ((g - g.mean()) / (g.std() + 1e-6))
    # --------------------------------------------------------------------------------------

    def collect(items, name):
        out = []
        for i, it in enumerate(items):
            try:
                out.append(encg(it['wav']))
            except Exception as ex:                       # same policy as the fitter: skip, report
                torch.cuda.empty_cache()
                print('  %s skip %d: %s' % (name, i, str(ex)[:90]), flush=True)
            if (i + 1) % 25 == 0:
                print('  %s %d/%d' % (name, i + 1, len(items)), flush=True)
        return out

    TR = collect(fit, 'fit')
    if len(TR) < 5:
        sys.exit('[train_prior] only %d usable fit clips; refusing to save a prior' % len(TR))

    w = ridge_fit(np.concatenate([x for x, _ in TR]),
                  np.concatenate([y for _, y in TR]))
    w = np.asarray(w, dtype=np.float32)
    print('[train_prior] ridge fit on %d clips, %d encoder rows, D+1=%d'
          % (len(TR), sum(len(x) for x, _ in TR), w.shape[0]), flush=True)

    if hold:
        TE = collect(hold, 'holdout')
        rho = [spearman(ridge_pred(w, enc), g) for enc, g in TE]
        if rho:
            print('[train_prior] held-out rho(pred, target) = %+.3f over %d clips'
                  % (float(np.mean(rho)), len(rho)), flush=True)

    out = a.out or os.path.join(a.out_dir,
                                'universal_prior_%s_audio.npy' % a.arch)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    tmp = out + '.tmp.npy'
    np.save(tmp, w)
    os.replace(tmp, out)
    print('[train_prior] saved %s  (dtype %s, shape %s)' % (out, w.dtype, tuple(w.shape)),
          flush=True)


if __name__ == '__main__':
    main()
