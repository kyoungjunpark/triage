#!/usr/bin/env python3
"""Full-audio MMAU-v05.15.25 / MMAR answers in free text, for the benchmarks' official evaluators.

The grid scores every multiple-choice item by choice likelihood (the letter with the highest logit). This
is the check that the full-audio numbers are standard: the model answers in free text and the official
evaluation.py of each benchmark scores the output (its string_match: every word of the gold choice and no
word unique to another choice). Prompt: "{question} Please choose the answer from the following options:
{choices}." (the template R1-AQA and later MMAU entries use), greedy, 64 new tokens, the Qwen default system
prompt as in the grid. Writes the evaluator's own input format: the benchmark's json rows plus
'model_output' (MMAU) / 'answer_prediction' (MMAR), keyed and ordered by rb_key.
"""
from __future__ import annotations
import os, sys, json, time, argparse
import numpy as np
import torch

import importlib.util as _ilu
_spec = _ilu.spec_from_file_location('msweep_mcq', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'msweep_mcq.py'))
_mm = _ilu.module_from_spec(_spec); sys.modules['msweep_mcq'] = _mm; _spec.loader.exec_module(_mm)
from msweep_mcq import standard_split, SYS, load_mmau05, load_mmar
from model_loader import load_thinker

LOADERS = {'mmau05': load_mmau05, 'mmar': load_mmar}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--bench', required=True, choices=list(LOADERS))
    p.add_argument('--data_root', default=os.environ.get('AA_DATA_ROOT', ''))
    p.add_argument('--model_id', required=True)
    p.add_argument('--arch', default='qwen2_5')
    p.add_argument('--max_new', type=int, default=64)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    os.environ['AA_FULLSET'] = '1'
    _, test = standard_split(a.bench, a.data_root, LOADERS)
    if a.bench == 'mmau05':
        meta = {f"mmau05:{x['id']}": x for x in json.load(open(os.path.join(a.data_root, 'mmau_v05', 'mmau-test-mini.json')))}
        okey = 'model_output'
    else:
        meta = {f"mmar:{x['id']}": x for x in json.load(open(os.path.join(a.data_root, 'benchmarks', 'MMAR', 'MMAR-meta.json')))}
        okey = 'answer_prediction'
    proc, thinker, audio_tok = load_thinker(a.model_id, a.arch, 'cuda', attn='sdpa')
    tok = proc.tokenizer
    eos = [i for i in (tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id) if i is not None]
    done = {r['rb_key']: r for r in json.load(open(a.out))} if os.path.exists(a.out) else {}
    rows, t0 = [], time.time()
    for i, it in enumerate(test):
        k = it['rb_key']
        if k in done:
            rows.append(done[k]); continue
        m = dict(meta[k])
        text_q = f"{m['question']} Please choose the answer from the following options: {m['choices']}."
        conv = [{"role": "system", "content": [{"type": "text", "text": SYS}]},
                {"role": "user", "content": [{"type": "audio", "audio": it['wav']}, {"type": "text", "text": text_q}]}]
        text = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
        if a.arch == 'qwen3':
            inp = proc(text=text, audio=[it['wav']], sampling_rate=16000, return_tensors='pt', truncation=False,
                       max_length=max(len(it['wav']), 16000), return_attention_mask=True)
        else:
            inp = proc(text=text, audio=[it['wav']], sampling_rate=16000, return_tensors='pt')
        inp = {kk: (v.to('cuda') if torch.is_tensor(v) else v) for kk, v in inp.items()}
        if a.arch == 'qwen3' and 'input_features' in inp:
            inp['input_features'] = inp['input_features'].to(torch.bfloat16)
        with torch.no_grad():
            out = thinker.generate(**inp, max_new_tokens=a.max_new, do_sample=False, num_beams=1, eos_token_id=eos)
        m[okey] = tok.decode(out[0, inp['input_ids'].shape[1]:], skip_special_tokens=True).strip()
        m['rb_key'] = k
        rows.append(m)
        if (i + 1) % 50 == 0 or i + 1 == len(test):
            json.dump(rows, open(a.out + '.tmp', 'w'), indent=0); os.replace(a.out + '.tmp', a.out)
            print(f'  {i+1}/{len(test)} {(time.time()-t0)/60:.1f} min', flush=True)
    json.dump(rows, open(a.out + '.tmp', 'w'), indent=0); os.replace(a.out + '.tmp', a.out)
    print(f'[generate] {a.bench} {a.arch}: {len(rows)} answers -> {a.out}; score with the official evaluation.py', flush=True)


if __name__ == '__main__':
    main()
