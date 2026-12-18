"""Multiple-choice benchmarks and the helpers every MCQ runner imports (this module is not run).

  load_race, load_mmsu, load_dream   RACE-audio (AudioMarathon), MMSU, DREAM (AudioBench)
  load_mmau05, load_mmar             MMAU-v05.15.25 test-mini and MMAR
  standard_split                     the fit/eval split every MCQ table shares (FIT_N, EVAL_N); with
                                     AA_FULLSET=1, every item of the benchmark, keyed by rb_key
  build_seq                          chat-template input, encoder states and the audio span
  observed_g                         the text-to-audio attention that Stage 2 observes
  run_meta                           provenance stamped into every result file

Items are dicts with 'wav' (16 kHz), 'q', 'opts' and 'gold'.
"""
from __future__ import annotations
import os, sys, json, glob, io
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_loader import load_thinker   # first import: later ones reuse this directory's copy
from probe_learnability import SYS
from evict_common import span
import soundfile as sf
from data_mmsu import _resample

LETTERS = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H']   # MMAU/MMAR have up to 8 options


# ----------------------------------------------------------------- loaders
# ---------------------------------------------------------------------------
# Evaluation standard for every MCQ number in the paper.
# FIT_N[bench] clips are reserved for fitting the Stage-1 prior; evaluation starts after them.
# The two numbers MUST agree between the prior fitter and every downstream script, or the
# downstream run scores clips the prior was fit on. They are defined here, once.
# Sizes follow the prior's held-out rho learning curve, which still rises between 150 and 400
# fit clips. RACE is capped by data: its 820 questions share only 237 audio articles and the
# split is by ARTICLE (otherwise two questions on the same audio straddle fit/eval), so each
# reserved article costs ~3.5 eval questions. 100 articles leaves 483 questions, above EVAL_N.
FIT_N = {'mmsu': 400, 'dream': 400, 'race': 100, 'librispeech': 400, 'mmau05': 0, 'mmar': 0}
EVAL_N_DEFAULT = 400

# Escape hatch for studies that deliberately vary the fit budget, e.g.
#   AA_FIT_N="dream=800"
# The eval offset follows FIT_N, so raising it keeps eval disjoint from the larger fit set
# instead of silently scoring clips the prior was fit on.
import os as _os
import sys
if _os.environ.get('AA_FIT_N'):
    for _kv in _os.environ['AA_FIT_N'].split(','):
        _k, _v = _kv.split('=')
        FIT_N[_k.strip()] = int(_v)
    print(f'[split] FIT_N overridden -> {FIT_N}', flush=True)
EVAL_N = 400


def _anon_argv(argv):
    """argv as one string, absolute paths reduced to their basename (results stay anonymous)."""
    def _one(t):
        k, eq, v = t.partition('=') if t.startswith('--') else ('', '', t)
        if v.startswith(('/', '~')):
            v = os.path.basename(v.rstrip('/')) or v
        return k + eq + v
    return ' '.join(_one(t) for t in argv)


def check_split(bench, n_train, n_test):
    """Fail loudly on a non-standard split instead of silently scoring different clips."""
    if os.environ.get('AA_FULLSET') == '1':
        return
    want = FIT_N.get(bench)
    if want is None:
        return
    if n_train != want or n_test != EVAL_N:
        raise SystemExit(
            f"[split] {bench}: got --n_train {n_train} --n_test {n_test}, standard is "
            f"--n_train {want} --n_test {EVAL_N}. Every paper float must share one sample; "
            f"n_train also shifts the eval slice, so a mismatch here is not cosmetic. "
            f"Pass the standard values, or set AA_ALLOW_NONSTANDARD_SPLIT=1 for a scratch run.")


if _os.environ.get('AA_ALLOW_NONSTANDARD_SPLIT'):
    def check_split(bench, n_train, n_test):  # noqa: F811
        print(f"[split] WARNING: non-standard split allowed for {bench} "
              f"(n_train={n_train}, n_test={n_test}); result is NOT comparable to paper floats",
              flush=True)


def _clip_id(it):
    """Content hash of a clip's audio, used to keep the prior's fit clips out of the eval set.
    DREAM and RACE both reuse one recording for several questions, so an index-based split does
    not guarantee audio-level disjointness."""
    import hashlib
    w = np.asarray(it['wav'], np.float32)
    return hashlib.sha1(np.ascontiguousarray(w[::79]).tobytes() +
                        len(w).to_bytes(8, 'little')).hexdigest()[:20]


_RB_UNSCORED = []   # (key, answer, choices) of items that cannot be scored as single choice


def _rb_mc_item(wav, sr, q, choices, answer, key, task, subcat):
    ch0 = [str(c).strip() for c in choices]
    # MMAU-v05.15.25 lists one choice twice in 27 items: keep the first copy, so either copy is one answer
    ch, seen = [], set()
    for c in ch0:
        if c.lower() not in seen:
            seen.add(c.lower()); ch.append(c)
    low = [c.lower() for c in ch]
    a_ = str(answer).strip().lower()
    rule = 'exact'
    if a_ in low:
        gi = low.index(a_)
    else:
        # MMAR: 5 answers are not one of their choices. Map when exactly one choice contains the
        # answer or is contained in it (2 items); several or none (3 items) cannot be one choice.
        hits = [i for i, c in enumerate(low) if a_ in c or c in a_]
        if len(hits) != 1:
            _RB_UNSCORED.append((key, str(answer), ch0))
            return None
        gi, rule = hits[0], 'contained'
    wav = np.asarray(wav, np.float32)
    if wav.ndim > 1: wav = wav.mean(1)
    return {'wav': _resample(wav, sr), 'q': q, 'opts': ch, 'gold': LETTERS[gi],
            'rb_key': key, 'task': task, 'subcat': subcat, 'rb_gold_rule': rule,
            'rb_n_dedup': len(ch0) - len(ch)}


def load_mmau05(root, n_train, n_test):
    """MMAU-v05.15.25 test-mini: audio from gamma-lab-umd/MMAU-test-mini, questions,
    choices and answers from the official mmau-test-mini.json (v05.15.25), joined on the id."""
    import pyarrow.parquet as pq
    D = os.path.join(root, 'mmau_v05')
    meta = {x['id']: x for x in json.load(open(os.path.join(D, 'mmau-test-mini.json')))}
    pf = pq.ParquetFile(os.path.join(D, 'test_mini.parquet'))
    names = pf.schema_arrow.names
    items, miss = [], 0
    for batch in pf.iter_batches(batch_size=16):
        d = batch.to_pydict()
        for i in range(len(d[names[0]])):
            row = {k: d[k][i] for k in names}
            au = next((v for v in row.values() if isinstance(v, dict) and v.get('bytes')), None)
            oa = row.get('other_attributes')   # the HF parquet keeps the MMAU id here, as a JSON string
            oa = json.loads(oa) if isinstance(oa, str) else (oa or {})
            rid = row.get('id') or oa.get('id') or os.path.splitext(os.path.basename(str((au or {}).get('path') or row.get('audio_id') or '')))[0]
            mt = meta.get(rid)
            if mt is None or au is None:
                miss += 1; continue
            wav, sr = sf.read(io.BytesIO(au['bytes']))
            x = _rb_mc_item(wav, sr, mt['question'], mt['choices'], mt['answer'], f'mmau05:{rid}',
                            mt['task'], mt.get('sub-category'))
            if x is None:
                miss += 1; continue
            items.append(x)
    items.sort(key=lambda x: x['rb_key'])
    print(f'mmau05: {len(items)} items joined, {miss} unmatched, json has {len(meta)}', flush=True)
    return items[:n_train], items[n_train:n_train + n_test]


def load_mmar(root, n_train, n_test):
    """MMAR (BoJack/MMAR): MMAR-meta.json plus the extracted audio/ directory."""
    D = os.path.join(root, 'benchmarks', 'MMAR')
    items, miss = [], 0
    for mt in json.load(open(os.path.join(D, 'MMAR-meta.json'))):
        fp = os.path.join(D, mt['audio_path'])
        try:
            wav, sr = sf.read(fp)
        except Exception:
            miss += 1; continue
        x = _rb_mc_item(wav, sr, mt['question'], mt['choices'], mt['answer'], f"mmar:{mt['id']}",
                        mt.get('modality'), mt.get('sub-category'))
        if x is None:
            miss += 1; continue
        items.append(x)
    print(f'mmar: {len(items)} items, {miss} unreadable or not single-choice: '
          f'{[u[0] for u in _RB_UNSCORED if u[0].startswith("mmar:")]}', flush=True)
    return items[:n_train], items[n_train:n_train + n_test]


def _rb_full(bench, data_root, loaders):
    """Every item of the benchmark, tagged with how it relates to the prior's fit set."""
    ntr = FIT_N[bench]
    if bench == 'race':
        AM = os.path.join(data_root, 'audiomarathon', 'race_audio')
        b = json.load(open(os.path.join(AM, 'race_benchmark.json')))
        arts = sorted({it['audio_path'] for it in b if os.path.exists(os.path.join(AM, it['audio_path']))})
        fit_arts = set(arts[:ntr])
        fit, _ = loaders[bench](data_root, ntr, 1)
        fit_ids = {_clip_id(x) for x in fit}
        cache, items = {}, []
        for qi, it in enumerate(b):
            ap = it['audio_path']
            if ap not in cache:
                try:
                    wav, sr = sf.read(os.path.join(AM, ap)); wav = np.asarray(wav, np.float32)
                    if wav.ndim > 1: wav = wav.mean(1)
                    cache[ap] = _resample(wav, sr)
                except Exception:
                    cache[ap] = None
            if cache[ap] is None:
                print(f'race: missing audio {ap}', flush=True); continue
            x = {'wav': cache[ap], 'q': it['question'], 'opts': it['options'],
                 'gold': it['answer'].strip()[0], 'rb_key': f'race:{qi}:{ap}'}
            x['rb_fit_article'] = ap in fit_arts
            x['rb_fit_audio'] = _clip_id(x) in fit_ids
            items.append(x)
    else:
        fit, rest = loaders[bench](data_root, ntr, 10 ** 6)
        fit_ids = {_clip_id(x) for x in fit}
        items = list(fit) + list(rest)
        for j, x in enumerate(items):
            x['rb_fit_article'] = None
            x['rb_fit_audio'] = _clip_id(x) in fit_ids
    fit_keys = {x.get('rb_key') for x in fit}
    for x in items:
        x['rb_in_fit'] = x.get('rb_key') in fit_keys
    print(f'{bench}: complete set {len(items)} items; fit {len(fit)}; '
          f'sharing fit audio {sum(bool(x["rb_fit_audio"]) for x in items)}', flush=True)
    # AA_RB_SHARD=i/k keeps items i, i+k, i+2k, ...; AA_SHARD=i/k is read the same way (AA_SHARD=1,
    # without a slash, is model_loader's switch that spreads the model over all visible GPUs)
    if os.environ.get('AA_RB_IDS'):   # calibration draws: only the listed rb_keys, in the listed order
        _want = json.load(open(os.environ['AA_RB_IDS']))
        _by = {x['rb_key']: x for x in items}
        _miss = [k_ for k_ in _want if k_ not in _by]
        items = [_by[k_] for k_ in _want if k_ in _by]
        print(f'AA_RB_IDS: {len(items)} of {len(_want)} listed items found; missing {_miss[:3]}', flush=True)
    sh = os.environ.get('AA_RB_SHARD') or (os.environ.get('AA_SHARD', '') if '/' in os.environ.get('AA_SHARD', '') else '')
    if sh:
        i, k = map(int, sh.split('/')); items = items[i::k]
    return fit, items


def standard_split(bench, data_root, loaders):
    """THE split for every MCQ number: FIT_N[bench] clips to fit Stage-1, EVAL_N to evaluate.

    Single entry point on purpose, so every script scores the same clips. Eval is drawn
    seed-0 from the remainder and then filtered so no audio used to fit the prior can be scored.
    """
    if os.environ.get('AA_FULLSET') == '1':
        return _rb_full(bench, data_root, loaders)
    ntr = FIT_N[bench]
    fit, rest = loaders[bench](data_root, ntr, EVAL_N * 3)
    fit_ids = {_clip_id(x) for x in fit}
    rest = [x for x in rest if _clip_id(x) not in fit_ids]
    # Hand back a RESERVE, not exactly EVAL_N: long-audio benchmarks (RACE, ~2.5 min) OOM on a few
    # clips and the eval loop skips them. The caller walks this list and stops once EVAL_N items
    # are actually scored; the order is one seed-0 permutation, so the first EVAL_N are fixed.
    order = np.random.default_rng(0).permutation(len(rest))[:EVAL_N * 2]
    ev = [rest[i] for i in order]
    if len(ev) < EVAL_N:
        raise SystemExit(f"[split] {bench}: only {len(ev)} eval clips after removing the "
                         f"{len(fit)} fit clips; lower FIT_N['{bench}']")
    return fit, ev


def run_meta(a, train, test, extra=None):
    """Run metadata stamped into every result JSON (split sizes, prior, code hashes), so a
    short or mismatched sample can be caught when tables are built."""
    import hashlib, time, os as _o
    def _h(p):
        try:
            with open(p, 'rb') as f:
                return hashlib.sha1(f.read()).hexdigest()[:12]
        except Exception:
            return None
    code = _o.path.dirname(_o.path.abspath(__file__))
    m = {
        'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'bench': getattr(a, 'bench', None), 'arch': getattr(a, 'arch', None),
        'n_fit': len(train), 'n_eval': len(test),
        'fit_n_expected': FIT_N.get(getattr(a, 'bench', ''), None),
        'eval_n_expected': EVAL_N,
        'n_eval_reserve': len(test),
        # `test` is the RESERVE (standard_split hands back up to 2x EVAL_N so the loop can skip
        # unscorable clips and still reach EVAL_N), so check for at least EVAL_N.
        'split_ok': (len(test) >= EVAL_N and
                     len(train) == FIT_N.get(getattr(a, 'bench', ''), len(train))),
        'split_half_ok': (len(test) >= 2 * EVAL_N),
        'prior_npy': (os.path.basename(getattr(a, 'prior_npy', '')) or None),
        'prior_sha1': _h(a.prior_npy) if getattr(a, 'prior_npy', '') else None,
        'prior_target': getattr(a, 'prior_target', None),
        'obs_rows': getattr(a, 'obs_rows', None),
        'L': getattr(a, 'L', None),
        'code_sha1': {'msweep_mcq.py': _h(_o.path.join(code, 'msweep_mcq.py')),
                      _o.path.basename(sys.argv[0]): _h(_o.path.abspath(sys.argv[0]))},   # the running script
        'argv': _anon_argv(sys.argv[1:]),
    }
    if extra:
        m.update(extra)
    return m


def load_race(root, n_train_art, n_test):
    AM = os.path.join(root, "audiomarathon", "race_audio")
    b = json.load(open(os.path.join(AM, "race_benchmark.json")))
    # only keep items whose audio file actually exists + reads (download may be partial)
    b = [it for it in b if os.path.exists(os.path.join(AM, it["audio_path"]))]
    arts = sorted({it["audio_path"] for it in b})
    train_set = set(arts[:n_train_art])
    _wcache = {}
    def _readwav(ap):
        # cache decoded audio per article (820 items share ~237 files) and
        # guard every read/decode so a single bad/oversized clip cannot NaN the run
        if ap in _wcache:
            return _wcache[ap]
        try:
            wav, sr = sf.read(os.path.join(AM, ap))
            wav = np.asarray(wav, np.float32)
            if wav.ndim > 1:
                wav = wav.mean(1)
            w = _resample(wav, sr)
        except Exception:
            w = None
        _wcache[ap] = w
        return w
    def mk(it):
        w = _readwav(it["audio_path"])
        if w is None:
            return None
        return {"wav": w, "q": it["question"], "opts": it["options"],
                "gold": it["answer"].strip()[0]}
    def _take(items, cap):
        # lazily decode only until cap items collected (avoid materializing all 820)
        out = []
        for it in items:
            x = mk(it)
            if x:
                out.append(x)
                if len(out) >= cap:
                    break
        return out
    train = _take((it for it in b if it["audio_path"] in train_set), max(40, n_train_art))
    test = _take((it for it in b if it["audio_path"] not in train_set), n_test)
    return train, test


def load_mmsu(root, n_train, n_test):
    """MMSU: 5000 rows over 47 tasks, stored GROUPED BY task_name.

    `DM.load_mmsu(max_samples=M)` does `ds.select(range(M))`, i.e. it keeps the FIRST M rows, so
    sizing M by n_train+n_test would restrict the sample to the first few tasks. We therefore
    permute the FULL index list with seed 0 and decode only the rows we selected -- audio is stored
    undecoded, so holding all 5000 row handles is cheap and only the chosen clips pay decode cost.

    `root` is honoured as in the sibling loaders: MMSU parquet is looked for under <root>/mmsu
    first, so --data_root reaches MMSU too; config.MMSU_LOCAL_DIR (and the durable mirror)
    remain the fallback.
    """
    import data_mmsu as DM
    ds = DM.load_mmsu(local_dir=(os.path.join(root, "mmsu") if root else None))  # all rows, audio undecoded
    order = np.random.default_rng(0).permutation(len(ds))
    items = []
    want = n_train + n_test
    err = None
    for i in order[:want]:
        try:
            rec = DM.row_to_record(ds[int(i)], int(i))
            w = np.asarray(rec.audio, np.float32)
            if w.ndim > 1: w = w.mean(1)
            items.append({"rb_key": f"mmsu:{int(i)}", "wav": w, "q": rec.question, "opts": rec.options, "gold": rec.answer_letter(),
                           "task": getattr(rec, "task", None)})  # kept so results can be split by sub-task
        except Exception as ex:
            err = ex
            continue
    # A setup that cannot decode the audio fails on EVERY row; warn instead of silently returning
    # an empty set.
    if len(items) < 0.9 * min(want, len(ds)):
        print(f"WARNING: MMSU decoded only {len(items)}/{min(want, len(ds))} rows; "
              f"last error: {str(err)[:120]}", flush=True)
    return items[:n_train], items[n_train:n_train + n_test]


def load_dream(root, n_train, n_test):
    """DREAM dialogue-comprehension MCQ (AudioBench TTS version): medium-length conversational
    audio (~6-90 s). Choices are newline-separated."""
    import pyarrow.parquet as pq, re
    AB = os.path.join(root, "audiobench", "dream_tts_mcq_test")
    rows = []
    for f in sorted(glob.glob(os.path.join(AB, "**", "*.parquet"), recursive=True)):
        t = pq.ParquetFile(f)
        for batch in t.iter_batches(batch_size=64):
            d = batch.to_pydict()
            for i in range(len(d["instruction"])):
                rows.append({k: d[k][i] for k in d})
    def mk(r):
        au = r["context"]; wav, sr = sf.read(io.BytesIO(au["bytes"]))
        wav = np.asarray(wav, np.float32)
        if wav.ndim > 1: wav = wav.mean(1)
        # choices "(A) x\n(B) y\n(C) z" -> split on the (A)/(B)/.. markers
        opts = [p.strip().rstrip(";").strip() for p in re.split(r"\([A-E]\)", r["choices"]) if p.strip()]
        gold = r["answer"].strip().lstrip("(")[0]
        return {"wav": _resample(wav, sr), "q": r["instruction"], "opts": opts, "gold": gold}
    items = [mk(r) for r in rows]
    for _j, _it in enumerate(items): _it['rb_key'] = f'dream:{_j}'
    return items[:n_train], items[n_train:n_train + n_test]


# ----------------------------------------------------------------- model io
def build_seq(proc, thinker, audio_tok, item, device, arch='qwen2_5'):
    """Return (prefix_emb, enc[N,d], trailing_emb, s, choice_token_ids). Full-audio input.

    arch-aware: for qwen3 (Qwen3-Omni-30B MoE) the processor's default 30-s audio
    truncation would clip long clips, and the audio tower runs in bf16 while the
    processor emits float32 input_features -- so we disable truncation and cast
    input_features to bf16 (mirrors mmsu_qwen3.py / qwen3_quality.py). The qwen2_5
    path is UNCHANGED."""
    if arch == 'phi4':
        # Phi-4 exposes no standalone audio-embedding call: the speech encoder is fused into the
        # embedding path behind the speech LoRA. The layer-0 hidden states ARE those embeddings, so
        # one forward gives prefix/enc/trailing at once -- at the cost of an extra forward per item.
        # The audio placeholder is <|audio_1|>, and the processor takes (wav, sr) tuples.
        optstr = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(item["opts"]))
        msg = ("<|audio_1|>\nListen to the audio and answer the question.\n"
               f"{item['q']}\n{optstr}\nAnswer with the letter of the correct option only.")
        text = proc.tokenizer.apply_chat_template([{"role": "user", "content": msg}],
                                                  tokenize=False, add_generation_prompt=True)
        inp = proc(text=text, audios=[(item["wav"], 16000)], return_tensors="pt")
        inp = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in inp.items()}
        ids = inp["input_ids"][0]
        s, e = span(ids, audio_tok)
        with torch.no_grad():
            h0 = thinker(**inp, output_hidden_states=True, use_cache=False,
                         return_dict=True).hidden_states[0][0]
        tok = proc.tokenizer
        cids = {}
        for L in LETTERS[:len(item["opts"])]:
            got = []
            for x in (L, " " + L, L + ".", L + ")"):
                t = tok(x, add_special_tokens=False)["input_ids"]
                if t:
                    got.append(t[0])
            cids[L] = sorted(set(got))
        return h0[:s], h0[s:e], h0[e:], s, cids
    if arch == 'voxtral':
        # Voxtral's processor takes a conversation with an audio *path*, not an array, and emits no
        # feature_attention_mask. Everything downstream is unchanged: the audio span is still the
        # run of config.audio_token_id, and the caller still gets (prefix, enc, trailing, s, cids).
        import tempfile, shutil, soundfile as _sf
        optstr = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(item["opts"]))
        qtext = (f"Listen to the audio and answer the question.\n{item['q']}\n{optstr}\n"
                 "Answer with the letter of the correct option only.")
        _d = tempfile.mkdtemp()
        _fn = os.path.join(_d, "a.wav")
        _sf.write(_fn, item["wav"], 16000)
        conv = [{"role": "user", "content": [{"type": "audio", "path": _fn},
                                             {"type": "text", "text": qtext}]}]
        inp = proc.apply_chat_template(conv, return_tensors="pt")
        shutil.rmtree(_d, ignore_errors=True)   # the processor has read the file
        inp = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in inp.items()}
        ids = inp["input_ids"][0]
        s, e = span(ids, audio_tok)
        enc = thinker.get_audio_features(inp["input_features"])
        emb = thinker.get_input_embeddings()(ids)
        tok = proc.tokenizer
        cids = {}
        for L in LETTERS[:len(item["opts"])]:
            got = []
            for x in (L, " " + L, L + ".", L + ")"):
                t = tok(x, add_special_tokens=False)["input_ids"]
                if t:
                    got.append(t[0])
            cids[L] = sorted(set(got))
        return emb[:s], enc, emb[e:], s, cids
    optstr = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(item["opts"]))
    qtext = f"{item['q']}\n{optstr}\nAnswer with the letter of the correct option."
    conv = [{"role": "system", "content": [{"type": "text", "text": SYS}]},
            {"role": "user", "content": [{"type": "audio", "audio": item["wav"]},
                                         {"type": "text", "text": qtext}]}]
    text = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
    if arch == 'qwen3':
        wav = item["wav"]
        inp = proc(text=text, audio=[wav], sampling_rate=16000, return_tensors='pt',
                   truncation=False, max_length=max(len(wav), 16000), return_attention_mask=True)
        tmp = {}
        for k, v in inp.items():
            if torch.is_tensor(v):
                v = v.to(device)
                if k == 'input_features':        # audio tower runs bf16; processor emits float32
                    v = v.to(torch.bfloat16)
            tmp[k] = v
        inp = tmp
    else:
        inp = proc(text=text, audio=[item["wav"]], sampling_rate=16000, return_tensors='pt')
        inp = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in inp.items()}
    ids = inp['input_ids'][0]; s, e = span(ids, audio_tok)
    enc = thinker.get_audio_features(inp['input_features'], feature_attention_mask=inp.get('feature_attention_mask'))
    emb = thinker.get_input_embeddings()(ids)
    tok = proc.tokenizer
    cids = {}
    for L in LETTERS[:len(item["opts"])]:
        cand = [tok.encode(x, add_special_tokens=False) for x in (L, " " + L)]
        cids[L] = [c[0] for c in cand if len(c) == 1]
    return emb[:s], enc, emb[e:], s, cids


@torch.no_grad()
def observed_g(thinker, prefix, enc_sub, trailing, s, g_last, device):
    """Forward shortlist with attentions; return cumulative text->audio attention over enc_sub."""
    seq = torch.cat([prefix, enc_sub, trailing], 0).unsqueeze(0)
    am = torch.ones(seq.shape[:2], dtype=torch.long, device=device)
    out = thinker(inputs_embeds=seq, attention_mask=am, use_cache=False, output_attentions=True, return_dict=True)
    m = enc_sub.shape[0]; g = np.zeros(m)
    for att in out.attentions:
        g += att[0, :, -g_last:, s:s + m].sum(dim=(0, 1)).float().cpu().numpy()
    return g
