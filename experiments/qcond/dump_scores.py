"""Question-conditioned Stage-1 predictor, step 3 of 3: per-token scores.

Writes the trained head's score for every audio token of every extracted item, keyed by rb_key,
for a Stage-1 arm in the MCQ harness (the arm itself is not part of this directory).

npz layout, all per-item arrays aligned (np.load works without allow_pickle):
  keys          [n] str      rb_key as msweep_mcq.py builds it: mmsu:<row>, dream:<row>,
                             race:<question index>:<audio_path>
  bench         [n] str
  N             [n] int32    audio tokens of the item
  offsets       [n+1] int64  item k's scores are scores[offsets[k]:offsets[k+1]]
  scores        [sum N] float32  head score per audio token, in the order of build_seq's enc for
                             the full clip (no --max_sec); higher = keep, used like ridge_pred(w, enc)
  scores_ridge  (--with_ridge) the same for ridge_<target>.npy: an arm reading these must
                             reproduce the stock stage1 arm run with --prior_npy ridge_<target>.npy
  in_train      [n] bool     the item was used to fit the head and ridge; leave it out of any score
  train_audio   [n] bool     the item's audio was used in training (in_train, plus DREAM/RACE
                             questions that share a training clip)
  meta          0-d str      JSON: checkpoint and its sha1, target, rank, text model, data_dir
Reader:
  z = np.load(path); o = z['offsets']
  S = {k: z['scores'][o[i]:o[i + 1]] for i, k in enumerate(z['keys'])}
  sc = S[it['rb_key']]; assert len(sc) == N      # in place of ridge_pred(w, enc) in the arm
Items whose extraction failed (each part's 'failed' list) have no entry.

Run:  python dump_scores.py --ckpt $RESULTS_DIR/qcond/qcond_head_text.pt --with_ridge
"""
from __future__ import annotations
import os, sys, json, time, hashlib, argparse
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_qcond import (load_bench, question_embeddings, QHead, head_scores, ridge_pred,
                         pick_device)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description='Per-token question-conditioned scores keyed by rb_key.')
    ap.add_argument('--ckpt', required=True, help='qcond_head_<target>.pt from train_qcond.py')
    ap.add_argument('--data_dir', default='', help="default: the checkpoint's data_dir")
    ap.add_argument('--benches', default='', help="default: the checkpoint's")
    ap.add_argument('--out', default='', help='default: <data_dir>/qcond_scores_<target>.npz')
    ap.add_argument('--which', default='all', choices=['all', 'heldout'],
                    help='heldout = drop every item on a training clip')
    ap.add_argument('--text_model', default='', help="override the checkpoint's (same model, other path)")
    ap.add_argument('--with_ridge', action='store_true')
    ap.add_argument('--device', default='auto')
    a = ap.parse_args()
    dev = pick_device(a.device)
    ck = torch.load(a.ckpt, map_location='cpu', weights_only=True)
    data_dir = a.data_dir or ck['data_dir']
    text_model = a.text_model or ck['text_model']
    head = QHead(torch.zeros(ck['D'] + 1), torch.zeros(ck['D']), torch.ones(ck['D']),
                 ck['dq'], ck['rank'], ck['train_w'])
    head.load_state_dict(ck['state']); head.to(dev).eval()
    w_r = ck['ridge'].float()
    train = set(ck['train_keys'])

    items, feats = [], {}
    for b in (a.benches or ck['benches']).split(','):
        it_b, f_b, _, _ = load_bench(data_dir, b)
        items += it_b; feats.update(f_b)
    train_aids = {it['aid'] for it in items if it['rb_key'] in train}
    if a.which == 'heldout':
        items = [it for it in items if it['aid'] not in train_aids]
    Q = question_embeddings(items, text_model, ck['qtext'], data_dir, dev)
    if next(iter(Q.values())).numel() != ck['dq']:
        raise SystemExit(f'{text_model} gives {next(iter(Q.values())).numel()}-d embeddings, the head expects {ck["dq"]}')

    keys, bench, N, tra, sc, scr = [], [], [], [], [], []
    for it in items:
        h = feats[it['aid']].float()
        s = head_scores(head, h.to(dev), Q[it['rb_key']].to(dev)).astype(np.float32)
        assert len(s) == it['N']
        keys.append(it['rb_key']); bench.append(it['bench']); N.append(it['N']); sc.append(s)
        tra.append(it['aid'] in train_aids)
        if a.with_ridge:
            scr.append(ridge_pred(w_r, h.numpy()).astype(np.float32))
    off = np.concatenate([[0], np.cumsum(N)]).astype(np.int64)
    meta = {'ckpt': os.path.abspath(a.ckpt), 'ckpt_sha1': hashlib.sha1(open(a.ckpt, 'rb').read()).hexdigest(),
            'target': ck['target'], 'rank': ck['rank'], 'text_model': text_model, 'qtext': ck['qtext'],
            'data_dir': os.path.abspath(data_dir), 'which': a.which,
            'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    arr = {'keys': np.array(keys), 'bench': np.array(bench), 'N': np.array(N, np.int32), 'offsets': off,
           'scores': np.concatenate(sc), 'in_train': np.array([k in train for k in keys]),
           'train_audio': np.array(tra, bool), 'meta': np.array(json.dumps(meta))}
    if a.with_ridge:
        arr['scores_ridge'] = np.concatenate(scr)
    out = a.out or os.path.join(data_dir, f'qcond_scores_{ck["target"]}.npz')
    np.savez(out, **arr)
    print(f'saved {out}: {len(keys)} items ({int(arr["in_train"].sum())} used in training), '
          f'{int(off[-1])} token scores', flush=True)


if __name__ == '__main__':
    main()
