"""Capability, not cost: answering questions about audio the model cannot otherwise take.

Every other experiment in this paper reports the same answer for less compute. This one reports an
answer where the alternatives have none. Two hard walls sit in the way of long audio, and they are
different in kind:

  5 min   WhisperFeatureExtractor's chunk_length=300 silently discards everything past the first
          five minutes. A single processor call on a 30-minute recording returns 7,500 tokens and
          the model never hears minute 6. This is not a memory limit; it is silent truncation.
  21.8 min  Encode in 5-minute chunks and the tokens do accumulate (1,500/min), but the thinker's
          32,768-position budget then caps usable audio at ~21.8 minutes.

Compressing BEFORE the thinker moves the second wall in proportion to the budget: at 4x it sits at
~87 minutes. No post-prefill method can do this -- KV-eviction and FastV must admit all N tokens
before they can rank them, so the sequence they need to see is the one that does not fit.

The task is a controlled needle-in-a-haystack: concatenate RACE articles into a long stream, ask a
question about exactly one of them, and record accuracy against stream length for each strategy a
practitioner could actually use.
"""
from __future__ import annotations
import os, sys, json, argparse, time
import numpy as np
import torch
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_loader import load_thinker
from probe_learnability import ridge_fit, ridge_pred

RESULTS_DIR = os.environ.get("RESULTS_DIR", "results")
CHUNK_S = 300.0          # placeholder; replaced below by the extractor's own window, which
                         # differs per model (3B 300 s, 30B 30 s) and silently truncates past it


def load_race(data_root, want):
    AM = os.path.join(data_root, 'audiomarathon', 'race_audio')
    b = json.load(open(os.path.join(AM, 'race_benchmark.json')))
    seen, items = set(), []
    for it in b:
        ap = it['audio_path']
        if ap in seen or not os.path.exists(os.path.join(AM, ap)):
            continue
        seen.add(ap)
        items.append(it)
        if len(items) >= want:
            break
    return AM, items


def read_wav(AM, ap):
    w, sr = sf.read(os.path.join(AM, ap))
    w = np.asarray(w, np.float32)
    if w.ndim > 1:
        w = w.mean(1)
    if sr != 16000:
        idx = (np.arange(int(len(w) * 16000 / sr)) * sr / 16000).astype(int)
        w = w[np.clip(idx, 0, len(w) - 1)]
    return w


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model_id', required=True)
    p.add_argument('--arch', default='qwen2_5')
    p.add_argument('--data_root', default=os.environ.get('AA_DATA_ROOT', 'data'))
    p.add_argument('--durations', default='300,600,1200,1800,2700', help='seconds')
    p.add_argument('--n_items', type=int, default=40, help='questions per duration')
    p.add_argument('--keep', type=float, default=0.25)
    p.add_argument('--n_train', type=int, default=40)
    p.add_argument('--n_needles', type=int, default=1,
                   help='answer-bearing articles per stream, evenly spaced; the item counts as correct only if every one of their questions is answered correctly')
    p.add_argument('--needle_pos', type=float, default=0.5,
                   help='where in the stream the answer-bearing article sits (0=start, 1=end); a fixed midpoint would invite the objection that we placed it where our selector looks')
    p.add_argument('--out', default=None)
    a = p.parse_args()
    dev = 'cuda'
    # Load eager: the Stage-1 target needs real attention weights, and SDPA returns None for
    # output_attentions. We switch to SDPA before the long-audio forwards, where materialising
    # a 30k x 30k attention matrix would be impossible.
    proc, thinker, audio_tok = load_thinker(a.model_id, a.arch, dev, attn='eager')
    _fe = getattr(proc, 'feature_extractor', None)
    _ns = getattr(_fe, 'n_samples', None)
    if _ns:
        globals()['CHUNK_S'] = float(_ns) / 16000.0
    print(f'extractor window = {CHUNK_S:.0f} s', flush=True)
    tcfg = getattr(thinker.config, 'text_config', thinker.config)
    MAXPOS = getattr(tcfg, 'max_position_embeddings', 32768)
    emb = thinker.get_input_embeddings()
    dtype = next(thinker.parameters()).dtype
    print(f'max_position_embeddings={MAXPOS}', flush=True)

    AM, items = load_race(a.data_root, a.n_train + a.n_items + 200)
    train, pool = items[:a.n_train], items[a.n_train:]

    @torch.no_grad()
    def encode(wav):
        """Chunked encoding: the extractor truncates past CHUNK_S, so feed it one window at a time
        and concatenate. This is what makes >5 min audible at all."""
        out = []
        step = int(CHUNK_S * 16000)
        for s0 in range(0, len(wav), step):
            seg = wav[s0:s0 + step]
            if len(seg) < 16000:
                break
            f = proc(text='x', audio=[seg], sampling_rate=16000, return_tensors='pt')
            infe = f['input_features'].to(dev)
            if a.arch == 'qwen3':
                infe = infe.to(torch.bfloat16)
            e = thinker.get_audio_features(infe, feature_attention_mask=f.get('feature_attention_mask'))
            if e.dim() == 3:
                e = e.reshape(-1, e.shape[-1])
            out.append(e)
        return torch.cat(out, 0) if out else None

    @torch.no_grad()
    def g_of(e):
        """Audio->audio attention on a short window: the Stage-1 training target."""
        seq = e.unsqueeze(0).to(dtype)
        o = thinker.model(inputs_embeds=seq, use_cache=False, output_attentions=True, return_dict=True)
        n = e.shape[0]
        g = torch.zeros(n, device=dev)
        for att in o.attentions:
            g += att[0, :, :n, :n].sum(dim=(0, 1)).float()
        del o; torch.cuda.empty_cache()
        return g.cpu().numpy()

    # Stage-1 prior, fit on short single-chunk clips (the deployable recipe: it never sees long audio)
    Xtr, ytr = [], []
    for it in train:
        try:
            w = read_wav(AM, it['audio_path'])[:int(CHUNK_S * 16000)]
            e = encode(w)
            if e is None or e.shape[0] < 64:
                continue
            gv = g_of(e[:1500])
            Xtr.append(e[:1500].float().cpu().numpy()); ytr.append((gv - gv.mean()) / (gv.std() + 1e-6))
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
        except Exception as ex:
            print('  train err', str(ex)[:70], flush=True)
    w_prior = ridge_fit(np.concatenate(Xtr), np.concatenate(ytr))
    print(f'prior fit on {len(Xtr)} clips', flush=True)
    # target is fit; from here on the sequences are long and we never need attention weights
    def _set_sdpa(m):
        if hasattr(m, 'config'):
            try: m.config._attn_implementation = 'sdpa'
            except Exception: pass
        for c in m.children(): _set_sdpa(c)
    _set_sdpa(thinker)
    print('switched to sdpa for long-audio forwards', flush=True)

    LET = ['A', 'B', 'C', 'D']

    @torch.no_grad()
    def ask(e_audio, it):
        """Splice the (possibly compressed) audio tokens into the chat template and read the answer."""
        q = it['question']; opts = it['options']
        txt = ('<|im_start|>user\n' + '<|AUDIO|>' + f"\n{q}\n"
               + '\n'.join(f'{L}. {o}' for L, o in zip(LET, opts))
               + '\nAnswer with the letter only.<|im_end|>\n<|im_start|>assistant\n')
        ids = proc.tokenizer(txt, return_tensors='pt')['input_ids'][0].to(dev)
        pos = (ids == audio_tok).nonzero(as_tuple=True)[0]
        cut = int(pos[0]) if len(pos) else len(ids) // 2
        ev = emb(ids)
        seq = torch.cat([ev[:cut], e_audio.to(dtype), ev[cut + (1 if len(pos) else 0):]], 0).unsqueeze(0)
        if seq.shape[1] > MAXPOS:
            return None, 'context'
        o = thinker(inputs_embeds=seq, use_cache=False, return_dict=True)
        lg = o.logits[0, -1]
        cand = [proc.tokenizer(f' {L}', add_special_tokens=False)['input_ids'][-1] for L in LET]
        pred = LET[int(np.argmax([float(lg[c]) for c in cand]))]
        del o; torch.cuda.empty_cache()
        return pred, None

    @torch.no_grad()
    def ask_conf(e_audio, it):
        """Same as ask(), but also returns the top-1 margin so windows can be compared."""
        q = it['question']; opts = it['options']
        txt = ('<|im_start|>user\n' + '<|AUDIO|>' + f"\n{q}\n"
               + '\n'.join(f'{L}. {o}' for L, o in zip(LET, opts))
               + '\nAnswer with the letter only.<|im_end|>\n<|im_start|>assistant\n')
        ids = proc.tokenizer(txt, return_tensors='pt')['input_ids'][0].to(dev)
        pos = (ids == audio_tok).nonzero(as_tuple=True)[0]
        cut = int(pos[0]) if len(pos) else len(ids) // 2
        ev = emb(ids)
        seq = torch.cat([ev[:cut], e_audio.to(dtype), ev[cut + (1 if len(pos) else 0):]], 0).unsqueeze(0)
        if seq.shape[1] > MAXPOS:
            return None, -1e9
        o = thinker(inputs_embeds=seq, use_cache=False, return_dict=True)
        lg = o.logits[0, -1]
        cand = [proc.tokenizer(f' {L}', add_special_tokens=False)['input_ids'][-1] for L in LET]
        v = np.array([float(lg[c]) for c in cand])
        del o; torch.cuda.empty_cache()
        order = np.argsort(-v)
        return LET[int(order[0])], float(v[order[0]] - v[order[1]])

    rows = []
    for dur in [float(x) for x in a.durations.split(',')]:
        _ntok = None            # measured full-audio token count for this duration
        need = int(np.ceil(dur / 150.0)) + 1        # RACE clips average ~2.5 min
        stats = {k: {'ok': 0, 'n': 0, 'fail': {}} for k in
                 ('single_full', 'chunk_full', 'chunk_trunc', 'chunk_pool', 'chunk_triage', 'oracle_span')}
        for qi in range(a.n_items):
            K_ND = max(1, a.n_needles)
            bases = [pool[(qi * 7 + 13 * m) % max(1, len(pool) - need)] for m in range(K_ND)]
            base = bases[0]
            fillers = [pool[(qi * 7 + 1 + j) % len(pool)] for j in range(need)]
            targets = [read_wav(AM, b['audio_path']) for b in bases]
            target = targets[0]
            # k answer-bearing articles at evenly spaced positions; with k=1 this is the old
            # single-needle stream at --needle_pos exactly.
            if K_ND == 1:
                want_at = [a.needle_pos]
            else:
                want_at = [(m + 1) / (K_ND + 1) for m in range(K_ND)]
            stream, tgt_idx = [], None
            placed_n = 0
            for j, f in enumerate(fillers):
                while (placed_n < K_ND
                       and sum(len(x) for x in stream) >= want_at[placed_n] * dur * 16000):
                    if placed_n == 0:
                        tgt_idx = len(stream)
                    stream.append(targets[placed_n]); placed_n += 1
                stream.append(read_wav(AM, f['audio_path']))
                if sum(len(x) for x in stream) >= dur * 16000:
                    break
            while placed_n < K_ND:                    # stream ran out before every needle landed
                pos = len(stream) // 2 + placed_n
                if placed_n == 0:
                    tgt_idx = pos
                stream.insert(pos, targets[placed_n]); placed_n += 1
            # token span of the answer-bearing article, for the oracle condition (1500 tok/min)
            pre = sum(len(x) for x in stream[:tgt_idx]) if tgt_idx is not None else 0
            wav = np.concatenate(stream)[:int(dur * 16000)]
            gold = base['answer'].strip()[0]
            tgt_span = None      # set once the encoding gives the true token rate

            try:
                # (a) what happens today: one processor call, everything past 5 min discarded
                f1 = proc(text='x', audio=[wav], sampling_rate=16000, return_tensors='pt')
                _if1 = f1['input_features'].to(dev)
                if a.arch == 'qwen3':
                    _if1 = _if1.to(torch.bfloat16)
                e1 = thinker.get_audio_features(_if1,
                                                feature_attention_mask=f1.get('feature_attention_mask'))
                if e1.dim() == 3: e1 = e1.reshape(-1, e1.shape[-1])
                cands = {'single_full': e1}
                # chunked encoding: the tokens now exist, the question is whether they fit
                eN = encode(wav)
                TPS = eN.shape[0] / dur          # measured tokens/s for THIS model
                if _ntok is None:
                    _ntok = int(eN.shape[0])
                    print(f"   measured {_ntok} tokens for {dur/60:.0f} min "
                          f"({TPS*60:.0f}/min, cap {MAXPOS})", flush=True)
                lo_t = int(pre / 16000 * TPS)
                hi_t = int((pre + len(target)) / 16000 * TPS)
                tgt_span = (lo_t, hi_t) if hi_t > lo_t else None
                K = max(1, int(eN.shape[0] * a.keep))
                sc = ridge_pred(w_prior, eN.float().cpu().numpy())
                cands['chunk_full']   = eN
                cands['chunk_trunc']  = eN[:K]
                grp = np.array_split(np.arange(eN.shape[0]), K)
                cands['chunk_pool']   = torch.stack([eN[gi].mean(0) for gi in grp if len(gi)])
                cands['chunk_triage'] = eN[np.sort(np.argsort(sc)[-K:])]
                # Upper bound: hand the model exactly the article the question is about. Without
                # this the curve has no ceiling and the numbers cannot be read.
                if tgt_span is not None:
                    lo_t, hi_t = tgt_span
                    cands['oracle_span'] = eN[lo_t:hi_t]
                # The standard workaround: answer each window on its own and keep the most
                # confident vote. It needs no compression at all, so beating it is the bar for
                # claiming long audio needs this pipeline.
                # Voting variants. W is a ONE-MINUTE window (1500 tok/min), so the baseline pays
                # one prefill per minute of audio -- cost grows linearly with length. The point of
                # compressing first is not to beat it on accuracy but to need far fewer forwards:
                #   chunk_vote        uncompressed windows                  -> ceil(N/W) forwards
                #   vote_triage       each window compressed to keep*W      -> same count, cheaper each
                #   vote_triage_merge compress the stream, then window it   -> keep*ceil(N/W) forwards
                W = max(1, int(round(TPS * 60)))   # a ONE-MINUTE window at this model's rate
                def _vote(tokens_list):
                    bp, bc, nf, ntok = None, -1e9, 0, 0
                    for seg in tokens_list:
                        if seg.shape[0] < 64:
                            continue
                        pv, cv = ask_conf(seg, base)
                        nf += 1; ntok += int(seg.shape[0])
                        if pv is not None and cv > bc:
                            bp, bc = pv, cv
                    return bp, nf, ntok
                try:
                    wins = [eN[w0:w0 + W] for w0 in range(0, eN.shape[0], W)]
                    for nm, lst in (
                        ('chunk_vote', wins),
                        ('vote_triage', [w[np.sort(np.argsort(ridge_pred(w_prior, w.float().cpu().numpy()))
                                                  [-max(1, int(w.shape[0] * a.keep)):])] for w in wins]),
                        ('vote_triage_merge', None)):
                        if nm == 'vote_triage_merge':
                            comp = eN[np.sort(np.argsort(sc)[-K:])]
                            lst = [comp[w0:w0 + W] for w0 in range(0, comp.shape[0], W)]
                        st = stats.setdefault(nm, {'ok': 0, 'n': 0, 'fail': {}, 'fwd': 0, 'tok': 0})
                        bp, nf, ntok = _vote(lst)
                        st['n'] += 1; st['fwd'] += nf; st['tok'] += ntok
                        if bp == gold:      # voting scores needle 1 only
                            st['ok'] += 1
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()

                for name, ea in cands.items():
                    st = stats[name]; st['n'] += 1
                    err, all_ok = None, True
                    for _b in bases:
                        try:
                            pred, err = ask(ea, _b)
                        except torch.cuda.OutOfMemoryError:
                            torch.cuda.empty_cache(); pred, err = None, 'oom'
                        if err:
                            break
                        if pred != _b['answer'].strip()[0]:
                            all_ok = False
                            break
                    if err:
                        st['fail'][err] = st['fail'].get(err, 0) + 1
                    elif all_ok:
                        st['ok'] += 1
                del cands, eN, e1; torch.cuda.empty_cache()
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); continue
            except Exception as ex:
                torch.cuda.empty_cache(); print('  item err', str(ex)[:80], flush=True); continue

        rec = {'dur_s': dur, 'tokens_full': _ntok}   # measured, not assumed
        print(f'\n== {dur/60:.0f} min  (full would need ~{rec["tokens_full"]} tokens, cap {MAXPOS})', flush=True)
        for k, st in stats.items():
            acc = st['ok'] / st['n'] if st['n'] else float('nan')
            rec[k] = {'acc': acc, 'n': st['n'], 'fail': st['fail']}
            extra = ''
            if st.get('fwd'):
                rec[k]['fwd_per_item'] = st['fwd'] / max(st['n'], 1)
                rec[k]['tok_per_item'] = st['tok'] / max(st['n'], 1)
                extra = f"  [{st['fwd']/max(st['n'],1):.1f} forwards, {st['tok']/max(st['n'],1):.0f} tok]"
            print(f"   {k:17s} acc {acc:.3f}  (n={st['n']}, fail={st['fail']}){extra}", flush=True)
        rows.append(rec)
        json.dump({'arch': a.arch, 'keep': a.keep, 'max_position_embeddings': MAXPOS,
                   'needle_pos': a.needle_pos, 'n_items': a.n_items, 'rows': rows},
                  open(a.out or f'{RESULTS_DIR}/longaudio_qa_{a.arch}.json', 'w'), indent=2)
    print('saved', a.out or f'{RESULTS_DIR}/longaudio_qa_{a.arch}.json')


if __name__ == '__main__':
    main()
