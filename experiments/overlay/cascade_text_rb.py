#!/usr/bin/env python3
"""ASR->text cascade on the complete MCQ sets, keyed by rb_key (replaces cascade_mcq.py's column).

Two steps, so the Whisper pass is shared by every model:
  --stage whisper  transcribe every item of --bench with Whisper-small.en -> <transcripts>.json {rb_key: text}
  --stage answer   the same Qwen thinker answers from the transcript as TEXT, no audio, with cascade_mcq.py's
                   prompt verbatim -> per-item correctness keyed by rb_key
The audio columns (full audio, our two cuts) come from msweep_ablation_rb.py on the same items and keys,
so the cascade is one more column on the same rows, not a separate sample.
"""
from __future__ import annotations
import os, sys, json, time, argparse, hashlib
import numpy as np
import torch

# the overlay's msweep_mcq (complete-set loaders) before any release module imports its own copy
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location('msweep_mcq', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'msweep_mcq.py'))
_mm = _ilu.module_from_spec(_spec); sys.modules['msweep_mcq'] = _mm; _spec.loader.exec_module(_mm)
from msweep_mcq import standard_split, LETTERS, SYS, load_race, load_mmsu, load_dream, load_mmau05, load_mmar

LOADERS = {'race': load_race, 'mmsu': load_mmsu, 'dream': load_dream, 'mmau05': load_mmau05, 'mmar': load_mmar}


def items_of(bench, data_root):
    os.environ['AA_FULLSET'] = '1'
    _, test = standard_split(bench, data_root, LOADERS)
    return test


def stage_whisper(a):
    from transformers import pipeline
    asr = pipeline("automatic-speech-recognition", model=a.whisper_id, device=0, chunk_length_s=30)
    test = items_of(a.bench, a.data_root)
    out = json.load(open(a.transcripts)) if os.path.exists(a.transcripts) else {}
    t0 = time.time()
    for i, it in enumerate(test):
        k = it['rb_key']
        if k in out:
            continue
        out[k] = asr(it['wav'].copy())['text'].strip()
        if (i + 1) % 100 == 0:
            json.dump(out, open(a.transcripts + '.tmp', 'w')); os.replace(a.transcripts + '.tmp', a.transcripts)
            print(f'  {i+1}/{len(test)} {(time.time()-t0)/60:.1f} min', flush=True)
    json.dump(out, open(a.transcripts + '.tmp', 'w')); os.replace(a.transcripts + '.tmp', a.transcripts)
    print(f'[whisper] {a.bench}: {len(out)} transcripts -> {a.transcripts}', flush=True)


def stage_answer(a):
    from model_loader import load_thinker
    from msweep_ablation import choice_p
    tr = json.load(open(a.transcripts))
    test = items_of(a.bench, a.data_root)
    missing = [it['rb_key'] for it in test if it['rb_key'] not in tr]
    if missing:
        raise SystemExit(f'[cascade] {len(missing)} items have no transcript, e.g. {missing[:3]}')
    proc, thinker, audio_tok = load_thinker(a.model_id, a.arch, 'cuda', attn='eager')
    tok = proc.tokenizer
    recs = []
    for it in test:
        text = tr[it['rb_key']]
        optstr = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(it['opts']))
        q = (f"You are given a transcript of an audio clip.\nTranscript: \"{text}\"\n\n"
             f"{it['q']}\n{optstr}\nAnswer with the letter of the correct option.")
        conv = [{"role": "system", "content": [{"type": "text", "text": SYS}]},
                {"role": "user", "content": [{"type": "text", "text": q}]}]
        prompt = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
        ids = tok(prompt, return_tensors='pt').input_ids.to('cuda')
        cids = {}   # msweep_mcq.build_seq's rule: the single-token ids of "A" and " A"
        for L in LETTERS[:len(it['opts'])]:
            cand = [tok.encode(x, add_special_tokens=False) for x in (L, " " + L)]
            cids[L] = [c[0] for c in cand if len(c) == 1]
        with torch.no_grad():
            p = choice_p(thinker(input_ids=ids, use_cache=False, return_dict=True).logits[0, -1], cids)
        pred = list(cids.keys())[int(np.argmax(p))]
        recs.append({'rb_key': it['rb_key'], 'task': it.get('task'), 'subcat': it.get('subcat'),
                     'pred': pred, 'gold': it['gold'], 'cascade': 1.0 if pred == it['gold'] else 0.0})
    acc = float(np.mean([r['cascade'] for r in recs]))
    out = {'bench': a.bench, 'arch': a.arch, 'model_id': a.model_id, 'whisper_id': a.whisper_id,
           'transcripts_sha1': hashlib.sha1(open(a.transcripts, 'rb').read()).hexdigest(),
           'n': len(recs), 'acc': acc, 'recs': recs}
    json.dump(out, open(a.out, 'w'))
    print(f'[cascade] {a.bench} {a.arch}: n={len(recs)} acc={acc:.4f} -> {a.out}', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--stage', required=True, choices=('whisper', 'answer'))
    p.add_argument('--bench', required=True, choices=list(LOADERS))
    p.add_argument('--data_root', default=os.environ.get('AA_DATA_ROOT', ''))
    p.add_argument('--transcripts', required=True)
    p.add_argument('--whisper_id', default='openai/whisper-small.en')
    p.add_argument('--model_id', default='')
    p.add_argument('--arch', default='qwen2_5')
    p.add_argument('--out', default='')
    a = p.parse_args()
    if a.stage == 'answer' and not (a.model_id and a.out):
        p.error('--stage answer needs --model_id and --out')
    stage_whisper(a) if a.stage == 'whisper' else stage_answer(a)
