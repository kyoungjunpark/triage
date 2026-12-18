"""Long-form ASR test: chunk TED talks (tedlium_long, 14-25 min) into ~60s windows that CONTAIN
natural pauses/silence/applause.
Whisper gives a per-chunk reference (full-vs-compressed WER delta is fair regardless). Reports WER for
full / Stage-1-alone / Stage-1+2 across keep rates, plus the low-energy fraction of what Stage-1 drops.
Run on GPU: python asr_longform.py --chunk_sec 60 --n_train 25 --n_test 40 --keeps 0.85,0.65,0.5,0.35,0.25
"""
import os, sys, json, argparse, io, math
import numpy as np, torch, soundfile as sf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_loader import load_thinker
from asr_nll import build_asr
from probe_learnability import ridge_fit, ridge_pred
from asr_full_matrix import _dart, _diversity, _stratified, pr
from asr_full_matrix import _seg_install, _enc_recv_score
import early_cut_validate as ECV
from asr_full_matrix_rb import _rb_cont_hooks, _rb_tsm   # one definition of the continued and speed-up arms
from whisper.normalizers import EnglishTextNormalizer
pr = ECV.pct_rank; nz = EnglishTextNormalizer()
# long-form (>30s) needs the model whose processor does NOT truncate audio at 30s -> use 30B (qwen3).
M30B = os.environ.get("AA_M30B", "Qwen/Qwen3-Omni-30B-A3B-Instruct")
M3B  = os.environ.get("AA_M3B", "Qwen/Qwen2.5-Omni-3B")
TED_ENV = os.environ.get("AA_TEDLIUM", "")
HRCFG = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'hr_cfg')
_HR = {}
def _softmax_rows(A): A=A-A.max(axis=1,keepdims=True); e=np.exp(A); return e/(e.sum(axis=1,keepdims=True)+1e-12)
def _hr_score(N, s):
    cap=_HR['cap']; Q=cap['q'][0].float().cpu().numpy(); K=cap['k'][0].float().cpu().numpy()
    T=Q.shape[0]; e=s+N; Hq=_HR['Hq']; hd=_HR['hd']; grp=_HR['grp']
    Qh=Q.reshape(T,Hq,hd); Kh=K.reshape(T,_HR['Hkv'],hd); Qt=Qh[e:]; ph=np.zeros((Hq,N))
    for h in range(Hq):
        A=(Qt[:,h,:]@Kh[s:e,h//grp,:].T)/math.sqrt(hd); ph[h]=_softmax_rows(A).mean(axis=0)
    sel=1.0-(-(ph*np.log(ph+1e-12)).sum(1))/math.log(max(N,2)); spread=float(sel.std())
    cen=_HR['centers']; sig=_HR['sigma']; pn=_HR['pnames']
    lo=np.array([-(spread-float(cen[n]))**2/(2*sig**2) for n in pn]); al=np.exp(lo-lo.max()); al/=al.sum()
    wv=sum(al[i]*_HR['prof'][pn[i]] for i in range(len(pn))); wv=wv/(wv.sum()+1e-12)
    return (wv[:,None]*ph).sum(0)
TED = TED_ENV or "./audio_attn/data/benchmarks/tedlium_long/data/test.parquet"
_FIRST_LINE = True   # False under --asr_prompt cookbook: keep the whole output


def _rb_windows(chunk_sec, talks):
    """Every second of every requested talk, as (wav, talk, window) in talk order.
    Windows are chunk_sec long; a tail shorter than 1 s joins the window before it, so no audio
    is dropped (the release stride skips the last 15 s of each talk and all of talk 3)."""
    import pyarrow.parquet as pq
    out = []; ti = -1
    for b_ in pq.ParquetFile(TED).iter_batches(batch_size=1, columns=['audio']):
        for au in b_.to_pydict()['audio']:
            ti += 1
            if talks and ti not in talks:
                continue
            w, sr = sf.read(io.BytesIO(au['bytes'])); w = np.asarray(w, np.float32)
            if w.ndim > 1: w = w.mean(1)
            assert sr == 16000, sr
            L = int(chunk_sec * sr); st = list(range(0, len(w), L))
            if len(st) > 1 and len(w) - st[-1] < sr: st.pop()
            for j, s0 in enumerate(st):
                e0 = st[j + 1] if j + 1 < len(st) else len(w)
                out.append((w[s0:e0], ti, j))
    return out

def clean(h):
    h = h or ''
    if not _FIRST_LINE:   # cookbook: whole output, whitespace-normalised
        return ' '.join(h.replace('<|im_end|>', ' ').split())
    for m in ['\nHuman','Human:','\nHum','\n\n','<|im_end|>','Assistant:']:
        i=h.find(m)
        if i>=0: h=h[:i]
    return h.split('\n')[0].strip()
def wer(ref, hyp):
    r,h=nz(ref).split(),nz(clean(hyp)).split()
    if not r: return 0.0
    d=np.zeros((len(r)+1,len(h)+1),int); d[:,0]=np.arange(len(r)+1); d[0,:]=np.arange(len(h)+1)
    for i in range(1,len(r)+1):
        for j in range(1,len(h)+1): d[i,j]=min(d[i-1,j]+1,d[i,j-1]+1,d[i-1,j-1]+(r[i-1]!=h[j-1]))
    return d[len(r),len(h)]/len(r)

def load_chunks(chunk_sec, max_chunks):
    # Returns the per-window talk index as well: the long-form bootstrap resamples talks, so a run
    # whose records cannot be grouped by talk is unusable no matter how good the WER is.
    import pyarrow.parquet as pq
    t=pq.ParquetFile(TED); chunks=[]; talks=[]; _ti=-1
    for b in t.iter_batches(batch_size=2, columns=['audio']):
        for au in b.to_pydict()['audio']:
            _ti+=1
            w,sr=sf.read(io.BytesIO(au['bytes'])); w=np.asarray(w,np.float32)
            if w.ndim>1: w=w.mean(1)
            L=int(chunk_sec*sr)
            for st in range(0,len(w)-int(15*sr),L):
                chunks.append(w[st:st+L]); talks.append(_ti)
                if len(chunks)>=max_chunks: return chunks,sr,talks
    return chunks,sr,talks

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--chunk_sec',type=float,default=60); p.add_argument('--n_train',type=int,default=25)
    p.add_argument('--n_test',type=int,default=40); p.add_argument('--r1',type=float,default=0.85)
    p.add_argument('--keeps',default='0.85,0.65,0.5,0.35,0.25'); p.add_argument('--g_last',type=int,default=8)
    p.add_argument('--whisper_id',default='openai/whisper-small.en')
    p.add_argument('--selection_context',choices=('teacher_forced_gold','prompt_only_selfdistill'),
                   default='prompt_only_selfdistill',
                   help='prompt_only_selfdistill is DEPLOYABLE: selection reads attention over the '
                        'prompt only, and Stage-1 is trained on the model own full-audio transcript. '
                        'The Whisper pseudo-reference is then used ONLY to score the final hypothesis.')
    p.add_argument('--deploy_max_new_tokens',type=int,default=512,
                   help='fixed generation cap (must not depend on the reference length)')
    p.add_argument('--model',choices=('3b','30b'),default='30b')
    p.add_argument('--prior_npy', default='', help='fixed Stage-1 prior ([w;b] float32); no local fit')
    p.add_argument('--asr_prompt', default='harness', choices=('harness', 'cookbook'))
    p.add_argument('--all_windows', action='store_true', help='every window of --talks, no filter, gold-scored later')
    p.add_argument('--talks', default='', help='comma list of talk indices (default: all)')
    p.add_argument('--first_keep_methods', default='', help='at the FIRST keep, run only these arms')
    p.add_argument('--test_offset',type=int,default=0,help='skip this many test windows (for sharding across GPUs)')
    # Same shortlist rules as the short-form path.
    p.add_argument('--s1_rule',default='none',choices=('none','div','cov','covdiv'))
    p.add_argument('--methods',default='s1,s12',help='comma list of per-keep arms: s1,s12,stage12hr,s12_hrprec')
    # Stage-2's query rows: 'all' sums the attention a shortlist token receives from every row, as
    # asr_full_matrix_rb.py does; 'last8' reads the last min(g_last, suffix) rows
    p.add_argument('--obs_rows', default='all', choices=('all', 'last8'))
    p.add_argument('--outdir', default=os.environ.get('RESULTS_DIR', './audio_attn/results'))
    p.add_argument('--prior_cache',default='./audio_attn/results/prior_cache',
                   help='deterministic ridge weights, shared across shards')
    a=p.parse_args(); dev='cuda'; keeps=[float(x) for x in a.keeps.split(',')]
    global _FIRST_LINE
    if a.asr_prompt == 'cookbook': _FIRST_LINE = False
    _talk_list = [int(x) for x in a.talks.split(',') if x.strip()]
    print(f'prompt={a.asr_prompt} prior_npy={a.prior_npy or "local fit"} all_windows={a.all_windows} '
          f'talks={_talk_list or "all"} max_new={a.deploy_max_new_tokens} keeps={keeps} obs_rows={a.obs_rows}', flush=True)
    ARCH='qwen3' if a.model=='30b' else 'qwen2_5'
    MODEL=M30B if a.model=='30b' else M3B
    proc,thinker,audio_tok=load_thinker(MODEL,ARCH,dev,attn='eager'); emb=thinker.get_input_embeddings()
    METH=[m.strip() for m in a.methods.split(',') if m.strip()]
    if 'segwise' in METH: _seg_install()   # the encoder hook re-runs the tower; only when asked
    # headrouter_cont needs the same scorer; without it in this list the arm would be skipped silently
    _HRM = ('stage12hr','s12_hrprec','headrouter','headrouter_cont')
    if any(m in METH for m in _HRM) and not os.path.isdir(HRCFG):
        raise SystemExit('headrouter requested but hr_cfg/ is missing at ' + HRCFG)
    if any(m in METH for m in _HRM) and os.path.isdir(HRCFG):
        _core,_layers,_n,_l = ECV.get_core(thinker)
        _R=json.load(open(os.path.join(HRCFG,'routing.json')))
        HLi=min(1,len(_layers)-1); qpj=_layers[HLi].self_attn.q_proj; kpj=_layers[HLi].self_attn.k_proj   # HeadRouter probe on LM layer 1 (below the layer-2 cut)
        Dq=qpj.out_features; Dk=kpj.out_features; hd=getattr(thinker.config,'head_dim',None)
        if not hd:
            for c in [thinker.config]+[getattr(thinker.config,x) for x in dir(thinker.config) if x.endswith('config')]:
                nh=getattr(c,'num_attention_heads',None)
                if nh and Dq%nh==0: hd=Dq//nh; break
        hd=hd or 128   # 128 if the config gives no head size
        _HR.update(cap={},Hq=Dq//hd,Hkv=Dk//hd,hd=hd,grp=max(1,(Dq//hd)//max(1,Dk//hd)),
                   centers=_R['centers'],sigma=float(_R['sigma']),pnames=['semantic','uniform','acoustic'],
                   prof={n:np.array(json.load(open(os.path.join(HRCFG,f'{n}.json')))['weights'],float) for n in ['semantic','uniform','acoustic']})
        if any(len(v)!=_HR['Hq'] for v in _HR['prof'].values()):
            print(f"WARN: HR profile dim != Hq={_HR['Hq']}; UNIFORM head weights (no-RoPE probe only)",flush=True)
            _HR['prof']={n:np.ones(_HR['Hq'])/_HR['Hq'] for n in _HR['pnames']}
        qpj.register_forward_hook(lambda m,i,o:_HR['cap'].__setitem__('q',o.detach()))
        kpj.register_forward_hook(lambda m,i,o:_HR['cap'].__setitem__('k',o.detach()))
        print(f'HeadRouter enabled: HL={HLi} Hq={_HR["Hq"]} hd={hd}',flush=True)
    if a.all_windows:   # gold-scored per talk afterwards; no Whisper pseudo-reference, no filter
        _W = _rb_windows(a.chunk_sec, set(_talk_list)); sr = 16000
        if os.environ.get('AA_RB_WINS'):   # calibration windows: only the listed [talk, window] pairs
            _keepw = {tuple(x) for x in __import__('json').load(open(os.environ['AA_RB_WINS']))}
            _W = [x for x in _W if (x[1], x[2]) in _keepw]
            print(f'AA_RB_WINS: {len(_W)} of {len(_keepw)} listed windows found', flush=True)
        chunks = [x[0] for x in _W]; _talks = [x[1] for x in _W]; _wins = [x[2] for x in _W]
        need = len(chunks); refs = [''] * need; a.n_train = 0; a.test_offset = 0; a.n_test = need
        print(f'all_windows: {need} windows, {sum(len(c) for c in chunks)/16000/60:.1f} min, talks {sorted(set(_talks))}', flush=True)
    else:
        chunks,sr,_talks=load_chunks(a.chunk_sec, a.n_train+a.test_offset+a.n_test+10); print("chunks",len(chunks),flush=True)
        _wins = [None] * len(chunks)
        from transformers import pipeline
        asr=pipeline("automatic-speech-recognition",model=a.whisper_id,device=0,chunk_length_s=30)
        # reference transcripts (Whisper) for all chunks we'll use
        need=a.n_train+a.test_offset+a.n_test
        refs=[asr(c.copy())['text'].strip() for c in chunks[:need]]
    train=list(zip(chunks[:a.n_train],refs[:a.n_train]))
    t0=a.n_train+a.test_offset; t1=t0+a.n_test
    test=list(zip(chunks[t0:t1],refs[t0:t1])); _test_talks=_talks[t0:t1]; _test_wins=_wins[t0:t1]
    print('talks in this shard:',sorted(set(_test_talks)),flush=True)
    print('train',len(train),'test',len(test),'offset',a.test_offset,flush=True)

    def enc_of(inp):
        ids=inp['input_ids'][0]; ap=(ids==audio_tok).nonzero(as_tuple=True)[0]; s,e=int(ap[0]),int(ap[-1])+1
        enc=thinker.get_audio_features(inp['input_features'],feature_attention_mask=inp.get('feature_attention_mask'))
        return ids,s,e,enc
    SYS=("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of "
         "perceiving auditory and visual inputs, as well as generating text and speech.")
    INSTR="Transcribe the audio verbatim. Output only the exact words spoken, no commentary."
    if a.asr_prompt == 'cookbook':   # Qwen's ASR cookbook prompt
        SYS = 'You are a speech recognition model.'
        INSTR = 'Transcribe the English audio into text without any punctuation marks.'
    @torch.no_grad()
    def build_prompt(wav):
        conv=[{"role":"system","content":[{"type":"text","text":SYS}]},
              {"role":"user","content":[{"type":"audio","audio":wav},{"type":"text","text":INSTR}]}]
        text=proc.apply_chat_template(conv,add_generation_prompt=True,tokenize=False)
        inp=proc(text=text,audio=[wav],sampling_rate=16000,return_tensors='pt',
                 truncation=False,max_length=max(len(wav),16000),return_attention_mask=True)
        tmp={}
        for k,v in inp.items():
            if torch.is_tensor(v):
                v=v.to(dev)
                if k=='input_features': v=v.to(torch.bfloat16)
            tmp[k]=v
        return tmp
    def gpass(wav,tx,force_teacher=False):
        """Deployable default: read attention over the PROMPT only (no transcript in context).
        force_teacher=True is used only to build a self-distilled Stage-1 target from the model's
        own full-audio transcript."""
        if a.selection_context=='prompt_only_selfdistill' and not force_teacher:
            inp=build_prompt(wav); ids,s,e,enc=enc_of(inp)
            Lgt=min(a.g_last, max(1, ids.shape[0]-e))
        else:
            inp,Lgt=build_asr(proc,wav,tx,dev,arch=ARCH); ids,s,e,enc=enc_of(inp)
        out=thinker(**inp,output_attentions=True,use_cache=False,return_dict=True)
        g=torch.zeros(e-s,device=dev); obs2=torch.zeros(e-s,device=dev)
        for l,att in enumerate(out.attentions):
            v=att[0,:,-Lgt:,s:e].sum(dim=(0,1)).float(); g+=v
            if l<2: obs2+=v
        hrN=_hr_score(e-s,s) if _HR else None      # full-N no-RoPE HeadRouter score
        return g.cpu().numpy(),enc,ids,s,e,Lgt,obs2.cpu().numpy(),hrN
    @torch.no_grad()
    def gen(wav,sel_fn,mx):
        # the outer SYS/INSTR, which --asr_prompt sets
        conv=[{"role":"system","content":[{"type":"text","text":SYS}]},
              {"role":"user","content":[{"type":"audio","audio":wav},
               {"type":"text","text":INSTR}]}]
        text=proc.apply_chat_template(conv,add_generation_prompt=True,tokenize=False)
        inp=proc(text=text,audio=[wav],sampling_rate=16000,return_tensors='pt',
                 truncation=False,max_length=max(len(wav),16000),return_attention_mask=True)
        tmp={}
        for k,v in inp.items():
            if torch.is_tensor(v):
                v=v.to(dev)
                if k=='input_features': v=v.to(torch.bfloat16)
            tmp[k]=v
        inp=tmp
        ids,s,e,enc=enc_of(inp); sel=sel_fn(enc.shape[0]); e0=emb(ids)
        if torch.is_tensor(sel) and sel.dim()==2:
            chosen=sel.to(enc.dtype)                      # pre-pooled embeddings, not a selection
        else:
            it=torch.tensor(np.sort(sel),device=dev,dtype=torch.long)
            chosen=enc.index_select(0,it)
        seq=torch.cat([e0[:s],chosen,e0[e:]],0).unsqueeze(0)
        am=torch.ones(seq.shape[:2],dtype=torch.long,device=dev)
        _eos=[i for i in (proc.tokenizer.convert_tokens_to_ids('<|im_end|>'), proc.tokenizer.eos_token_id) if i is not None]
        out=thinker.generate(inputs_embeds=seq,attention_mask=am,max_new_tokens=mx,do_sample=False,num_beams=1,
                             eos_token_id=_eos)
        return clean(proc.tokenizer.decode(out[0],skip_special_tokens=True))
    _rb_layers = ECV.get_core(thinker)[1]
    def gen_cont(wav, ids, s, e, sel, keep_rel, mx):
        """gen() with the cut at layer 2, continued: layers 0-1 see enc[sel], and from
        layer 2 on only the prompt and enc[sel][keep_rel] go on (position ids and lower-layer cache kept)."""
        sel = np.sort(np.asarray(sel)); S_ = s + len(sel) + (ids.shape[0] - e)
        kp_ = list(range(s)) + [s + int(j) for j in np.sort(np.asarray(keep_rel))] + list(range(s + len(sel), S_))
        hs_ = _rb_cont_hooks(_rb_layers, 2, S_, torch.tensor(kp_, device=dev, dtype=torch.long))
        try:
            return gen(wav, lambda n, z=sel: z, mx)
        finally:
            for h_ in hs_: h_.remove()

    # The ridge is deterministic in its training rows, so it is cached and shared across shards.
    # Key on everything the fit depends on -- not r1/keeps/test_offset,
    # which affect only what happens after it.
    import hashlib as _hl
    _PRIOR_CACHE=os.path.expanduser(a.prior_cache)
    _key=_hl.sha1(repr((a.model,a.chunk_sec,a.n_train,a.selection_context,
                        a.deploy_max_new_tokens,a.g_last,a.whisper_id,TED)).encode()).hexdigest()[:16]
    _pf=os.path.join(_PRIOR_CACHE,f'prior_{_key}.npy')
    w=None
    _prior_sha1=None
    if a.prior_npy:   # one fixed prior per model
        w=torch.tensor(np.load(a.prior_npy), dtype=torch.float32)
        _prior_sha1=_hl.sha1(open(a.prior_npy,'rb').read()).hexdigest()
        print('fixed prior', a.prior_npy, 'dim', tuple(w.shape), 'sha1', _prior_sha1[:12], flush=True)
    elif os.path.exists(_pf):
        w=np.load(_pf); print(f'prior: cache HIT {_pf} (n_train={a.n_train})',flush=True)
    Xtr,ytr=[],[]
    for wav,tx in (() if w is not None else train):
        try:
            if a.selection_context=='prompt_only_selfdistill':
                tgt=gen(wav,lambda n:np.arange(n),a.deploy_max_new_tokens)   # model's OWN transcript
                g,enc,_,_,_,_,_,_=gpass(wav,tgt,force_teacher=True)
            else:
                g,enc,_,_,_,_,_,_=gpass(wav,tx)
            Xtr.append(enc.float().cpu().numpy()); ytr.append((g-g.mean())/(g.std()+1e-6))
        except Exception as ex: torch.cuda.empty_cache(); print("train err",str(ex)[:50],flush=True)
    if w is None:
        w=ridge_fit(np.concatenate(Xtr),np.concatenate(ytr)); print("prior on",len(Xtr),flush=True)
        os.makedirs(_PRIOR_CACHE,exist_ok=True)
        _tmp=_pf+'.tmp.npy'; np.save(_tmp,w); os.replace(_tmp,_pf)   # np.save appends .npy
        print('prior: cached ->',_pf,flush=True)

    STAGES=['full']+[f'{m}_{k}' for m in METH for k in keeps]
    acc={st:[] for st in STAGES}; sil_drop=[]; sil_keep=[]; recs=[]
    # Checkpoint every window into the SAME path the final dump uses (tmp + atomic replace), and
    # print every window.
    import time as _time
    _suffix=(("_"+a.s1_rule) if a.s1_rule!='none' else "")+("" if a.selection_context=="teacher_forced_gold" else "_deploy")+(f"_off{a.test_offset}" if a.test_offset else "")+("_hr" if "s12_hrprec" in METH else "")+("_base" if "fastvN" in METH else "")
    os.makedirs(a.outdir, exist_ok=True)
    if a.all_windows: _suffix += '_rb_' + a.asr_prompt + ('_t' + '-'.join(map(str, _talk_list)) if _talk_list else '_all')
    _suffix += os.environ.get('AA_RB_TAG', '')   # extra passes: one file per operating point
    _out_path=f"{a.outdir}/asr_longform_tedlium_{a.model}{_suffix}.json"
    _t0=_time.time()
    def _ckpt(done):
        _m=lambda v: float(np.mean(v)) if v else float('nan')
        _o={'tag':'tedlium_longform','methods':METH,'s1_rule':a.s1_rule,'test_offset':a.test_offset,
            'selection_context':a.selection_context,'model':a.model,
            'deploy_max_new_tokens':a.deploy_max_new_tokens,'chunk_sec':a.chunk_sec,'r1':a.r1,
            'keeps':keeps,'n':len(recs),'partial':(not done),
            'rb':{'prior_npy':a.prior_npy,'prior_sha1':_prior_sha1,'asr_prompt':a.asr_prompt,'all_windows':a.all_windows,
                  'talks':_talk_list,'n_windows':len(test),'first_keep_methods':a.first_keep_methods,'TED':TED,
                  'obs_rows':a.obs_rows},
            'wer':{st:_m(acc[st]) for st in STAGES},'sil_drop':_m(sil_drop),'sil_keep':_m(sil_keep),
            'hyps':recs}
        _tmp=_out_path+'.tmp'
        json.dump(_o,open(_tmp,'w')); os.replace(_tmp,_out_path)
    _rb_prev = {}
    if os.path.exists(_out_path):
        try:
            _pj = json.load(open(_out_path))
            _prb = _pj.get('rb', {})
            if (_pj.get('methods') == METH and _pj.get('keeps') == keeps and _pj.get('r1') == a.r1
                    and _prb.get('obs_rows', 'last8') == a.obs_rows   # files before obs_rows: last8
                    and _prb.get('prior_sha1') == _prior_sha1
                    and _pj.get('deploy_max_new_tokens') == a.deploy_max_new_tokens
                    and _prb.get('first_keep_methods') == a.first_keep_methods
                    and _prb.get('asr_prompt') == a.asr_prompt):
                _rb_prev = {r_['gwin']: r_ for r_ in _pj.get('hyps', []) if 'gwin' in r_}
                print(f'[resume] {len(_rb_prev)} windows from {_out_path}', flush=True)
            else:
                print(f'[resume] WARNING: settings differ from {_out_path}; old file IGNORED and will be OVERWRITTEN', flush=True)
        except Exception as _pe: print('[resume] checkpoint unreadable', str(_pe)[:60], flush=True)
    for ti,(wav,tx) in enumerate(test):
        if (t0 + ti) in _rb_prev:   # resumed window
            _r = _rb_prev[t0 + ti]; recs.append(_r)
            for _kk, _hh in _r['hyps'].items():
                if _kk in acc: acc[_kk].append(wer(_r['ref'], _hh))
            continue
        try:
            if a.selection_context=='prompt_only_selfdistill':
                inp=build_prompt(wav); ids,s,e,enc=enc_of(inp); Lgt=min(a.g_last,max(1,ids.shape[0]-e))
            else:
                inp,Lgt=build_asr(proc,wav,tx,dev,arch=ARCH); ids,s,e,enc=enc_of(inp)
            N=e-s
            if (not a.all_windows) and (N<16 or len(nz(tx).split())<5): continue
            mx=a.deploy_max_new_tokens if a.selection_context=='prompt_only_selfdistill' else min(400,max(60,int(1.5*len(nz(tx).split())+20)))
            _encnp = enc.float().cpu().numpy()   # once per window; DART and diversity reuse it
            sc=ridge_pred(w,_encnp)
            _segsc=_enc_recv_score(thinker, inp, N) if 'segwise' in METH else None
            rec={'ref':tx,'hyps':{},'talk':_test_talks[ti],'gwin':t0+ti,'win':_test_wins[ti],'N':int(N),'sec':round(len(wav)/16000,2)}
            fh=gen(wav,lambda n:np.arange(n),mx); rec['hyps']['full']=fh; acc['full'].append(wer(tx,fh))
            if os.environ.get('AA_RB_VALCONT'):   # keeping every token must reproduce gen()
                print(f'[valcont] window N={N} keep-all==gen {gen_cont(wav, ids, s, e, np.arange(N), np.arange(N), mx) == fh}', flush=True)
            mK=min(N,max(2,int(N*a.r1)))
            _divN=_diversity(_encnp)
            if a.s1_rule=='div':      _i1=np.argsort(pr(sc)+_divN)[-mK:]
            elif a.s1_rule=='cov':    _i1=_stratified(np.arange(N), sc, mK)
            elif a.s1_rule=='covdiv': _i1=_stratified(np.arange(N), pr(sc)+_divN, mK)
            else:                     _i1=np.argsort(sc)[-mK:]
            idx1=np.array(sorted(np.asarray(_i1).tolist())); rp=pr(sc[idx1])
            _need_mk = any(m in METH for m in ('s12','fastvS','stage12hr','s12_hrprec','mK','fastvS_cont','s12_cont'))
            embeds=emb(ids); seqm=torch.cat([embeds[:s],enc[idx1],embeds[e:]],0).unsqueeze(0)
            amm=torch.ones(seqm.shape[:2],dtype=torch.long,device=dev)
            if _need_mk:
                with torch.no_grad():
                    outm=thinker(inputs_embeds=seqm,attention_mask=amm,use_cache=False,output_attentions=True,return_dict=True)
                _qr = slice(None, None) if a.obs_rows == 'all' else slice(-Lgt, None)
                cum=np.sum([outm.attentions[l][0,:,_qr,s:s+mK].sum(dim=1).float().cpu().numpy() for l in range(2)],axis=0)
                obs=pr(cum.sum(0)); conf=pr(cum.mean(0)/(cum.std(0)+1e-8)); del outm
            else:
                obs=conf=None
            # silence stat
            bt=(np.arange(N)*len(wav)/N).astype(int); bt2=((np.arange(N)+1)*len(wav)/N).astype(int)
            rms=np.array([float(np.sqrt(np.mean(wav[x:y]**2)+1e-12)) for x,y in zip(bt,bt2)])
            thr=np.quantile(rms,0.25); s1d=np.setdiff1d(np.arange(N),idx1)
            sil_drop.append(float(np.mean(rms[s1d]<thr)) if len(s1d) else 0); sil_keep.append(float(np.mean(rms[idx1]<thr)))
            hr_short = _hr_score(mK, s) if (_HR and _need_mk) else None      # no-RoPE debiased obs on the shortlist
            obsN=hrN=None
            if any(m in METH for m in ('fastvN','headrouter','trueg','fastvN_cont','headrouter_cont')):
                _g2,_enc2,_i2,_s2,_e2,_L2,obsN,hrN = gpass(wav,tx)   # prompt-only full-N pass
                g=_g2                                                # converged attention for the oracle arm
                if hr_short is None and _HR and _need_mk: hr_short=_hr_score(mK,s)
            if 'mK' in METH:
                _hmk=gen(wav, lambda n,z=idx1: z, mx)
                rec['hyps']['mK']=_hmk; acc.setdefault('mK',[]).append(wer(tx,_hmk))
            for k in keeps:
                K=max(1,int(N*k))
                sels={}
                _fk = set(a.first_keep_methods.split(',')) if (a.first_keep_methods and k == keeps[0]) else None
                _M = METH if _fk is None else [m for m in METH if m in _fk]
                if 's1' in _M: sels['s1']=np.argsort(sc)[-K:]
                if 's12' in _M: sels['s12']=idx1[np.argsort(conf*obs+(1-conf)*rp)[-K:]]
                if 'stage12hr' in _M and hr_short is not None: sels['stage12hr']=idx1[np.argsort(hr_short)[-K:]]
                if 's12_hrprec' in _M and hr_short is not None: sels['s12_hrprec']=idx1[np.argsort(conf*pr(hr_short)+(1-conf)*rp)[-K:]]
                if 'fastvN' in _M and obsN is not None: sels['fastvN']=np.argsort(obsN)[-K:]
                if 'trueg' in _M: sels['trueg']=np.argsort(g)[-K:]
                if 'vad' in _M: sels['vad']=np.argsort(rms)[-K:]
                # DART: same cost class as S1 (encoder states only).
                if 'dart' in _M: sels['dart']=_dart(_encnp, K)
                if 's1_div' in _M: sels['s1_div']=np.argsort(pr(sc) + _divN)[-K:]
                if 's1_covdiv' in _M: sels['s1_covdiv']=_stratified(np.arange(N), pr(sc)+_divN, K)
                if 's1_cov' in _M: sels['s1_cov']=_stratified(np.arange(N), sc, K)
                if 'segwise' in _M: sels['segwise']=_stratified(np.arange(N), _segsc, K)
                if 'random' in _M: sels['random']=np.random.default_rng(1234+t0+ti).permutation(N)[:K]
                if 'headrouter' in _M and hrN is not None: sels['headrouter']=np.argsort(hrN)[-K:]
                if 'fastvS' in _M: sels['fastvS']=idx1[np.argsort(obs)[-K:]]
                if 'pool' in _M:
                    _b=np.array_split(np.arange(N), K)
                    _pe=torch.stack([enc[torch.tensor(b,device=dev,dtype=torch.long)].mean(0)
                                     for b in _b if len(b)])
                    _hp=gen(wav, lambda n,z=_pe: z, mx)
                    rec['hyps'][f'pool_{k}']=_hp; acc[f'pool_{k}'].append(wer(tx,_hp))
                for mname,ss in sels.items():
                    hh=gen(wav,lambda n,z=ss:z,mx); rec['hyps'][f'{mname}_{k}']=hh; acc[f'{mname}_{k}'].append(wer(tx,hh))
                    rec.setdefault('K',{})[f'{mname}_{k}']=int(len(ss))
                # the same scores, cut at layer 2 and continued; the two-stage cut likewise
                _cont={}
                if 'fastvN_cont' in _M and obsN is not None: _cont['fastvN_cont']=(np.arange(N), np.argsort(obsN)[-K:])
                if 'headrouter_cont' in _M and hrN is not None: _cont['headrouter_cont']=(np.arange(N), np.argsort(hrN)[-K:])
                if 'fastvS_cont' in _M and obs is not None: _cont['fastvS_cont']=(idx1, np.argsort(obs)[-K:])
                if 's12_cont' in _M and obs is not None: _cont['s12_cont']=(idx1, np.argsort(conf*obs+(1-conf)*rp)[-K:])
                for mname,(sel_,rel_) in _cont.items():
                    hh=gen_cont(wav,ids,s,e,sel_,rel_,mx); rec['hyps'][f'{mname}_{k}']=hh; acc.setdefault(f'{mname}_{k}',[]).append(wer(tx,hh))
                    rec.setdefault('K',{})[f'{mname}_{k}']=int(len(rel_))
                if 'speed' in _M:   # the waveform sped up (pitch kept) to at most K tokens
                    _tgt=K; _f=max(1.0, N/K)
                    for _try in range(3):
                        _w2=_rb_tsm(wav,_f) if _f>1.0 else wav
                        _n2=int(enc_of(build_prompt(_w2))[3].shape[0])
                        if _tgt-max(1,round(0.03*_tgt)) <= _n2 <= _tgt or _f==1.0: break   # within 3% below the target token count
                        _b=min(max((N/_f-_n2)/(1.0-1.0/_f), -0.5*_tgt), 0.5*N); _f=max(1.0,(N+_b)/(_tgt+_b))
                    _n2=min(_n2,_tgt)
                    hh=gen(_w2, lambda n,z=_n2: np.arange(min(n,z)), mx); rec['hyps'][f'speed_{k}']=hh; acc.setdefault(f'speed_{k}',[]).append(wer(tx,hh))
                    rec.setdefault('rb_speed',{})[str(k)]=[int(N),int(K),int(N),int(_n2),round(float(_f),4)]
            recs.append(rec)
            _el=_time.time()-_t0
            print(f"  {ti+1}/{len(test)} N={N} elapsed={_el/60:.1f}m "
                  f"eta={_el/(ti+1)*(len(test)-ti-1)/60:.0f}m",flush=True)
            _ckpt(False)
        except torch.cuda.OutOfMemoryError: torch.cuda.empty_cache(); print("OOM",ti,flush=True)
        except Exception as ex: torch.cuda.empty_cache(); print("err",str(ex)[:80],flush=True)
    m=lambda v: float(np.mean(v)) if v else float('nan')
    _ckpt(True)   # final dump: same keys as the checkpoint (incl. rb.obs_rows), atomic replace
    print(f"\n==== TEDLIUM long-form {a.chunk_sec:.0f}s chunks (n={len(recs)}) ====")
    print(f"  full WER: {m(acc['full']):.3f}   |  Stage-1 drops low-energy: {m(sil_drop):.0%} vs keep {m(sil_keep):.0%}")
    print(f"  {'keep':>6} {'Stage-1 only':>13} {'Stage-1+2':>11}")
    for k in keeps: print(f"  {k:>6} {m(acc.get(f's1_{k}',[])):>13.3f} {m(acc.get(f's12_{k}',[])):>11.3f}  ({1/k:.1f}x)")
    print("saved")

if __name__=='__main__': main()
