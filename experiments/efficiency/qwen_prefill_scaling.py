"""Qwen-Omni prefill latency vs audio length, measured identically to phi4_prefill_scaling.py and the
Voxtral sweep, so the three architectures land on one axis (audio tokens N, not model family)."""
import os, sys, time, json, argparse, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_loader import load_thinker

p = argparse.ArgumentParser()
p.add_argument('--model', default='3b', choices=('3b', '30b'))
p.add_argument('--secs', default='30,60,120,300,600')
p.add_argument('--keeps', default='0.65,0.5,0.35')
p.add_argument('--rep', type=int, default=5)
p.add_argument('--out', default=os.path.join(os.environ.get('RESULTS_DIR', '.'), 'qwen_prefill_scaling.json'))
a = p.parse_args()
dev = 'cuda'
MID = (os.environ.get('AA_M3B', 'Qwen/Qwen2.5-Omni-3B') if a.model == '3b'
       else os.environ.get('AA_M30B', 'Qwen/Qwen3-Omni-30B-A3B-Instruct'))
proc, thinker, audio_tok = load_thinker(MID, 'qwen2_5' if a.model == '3b' else 'qwen3', dev, attn='sdpa')
SYS = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of "
       "perceiving auditory and visual inputs, as well as generating text and speech.")
LM = thinker.model if hasattr(thinker, 'model') else thinker

@torch.no_grad()
def timeit(embeds, rep):
    T = embeds.shape[1]; am = torch.ones(1, T, device=dev, dtype=torch.long)
    for _ in range(2): LM(inputs_embeds=embeds, attention_mask=am, use_cache=False)
    torch.cuda.synchronize(); t = time.time()
    for _ in range(rep): LM(inputs_embeds=embeds, attention_mask=am, use_cache=False)
    torch.cuda.synchronize()
    return (time.time() - t) / rep * 1000

out = {}
for sec in [int(x) for x in a.secs.split(',')]:
    wav = (np.random.randn(sec * 16000) * 0.01).astype(np.float32)
    try:
        conv = [{"role": "system", "content": [{"type": "text", "text": SYS}]},
                {"role": "user", "content": [{"type": "audio", "audio": wav},
                                             {"type": "text", "text": "Transcribe the audio into text."}]}]
        text = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
        inp = proc(text=text, audio=[wav], sampling_rate=16000, return_tensors='pt',
                   truncation=False, max_length=max(len(wav), 16000), return_attention_mask=True)
        inp = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in inp.items()}
        ids = inp['input_ids'][0]
        ap = (ids == audio_tok).nonzero(as_tuple=True)[0]
        N, T = len(ap), int(ids.shape[0])
        enc = thinker.get_audio_features(inp['input_features'], feature_attention_mask=inp.get('feature_attention_mask'))
        if enc.dim() == 3: enc = enc.reshape(-1, enc.shape[-1])
        emb = thinker.get_input_embeddings()(ids).clone()
        n = min(N, enc.shape[0]); emb[ap[:n]] = enc[:n].to(emb.dtype)
        emb = emb.unsqueeze(0)
        row = {'N': N, 'T': T, 'tok_per_s': N / sec}
        row['full'] = timeit(emb, a.rep)
        s, e = int(ap[0]), int(ap[-1]) + 1
        for keep in [float(x) for x in a.keeps.split(',')]:
            k = int(N * keep)
            sel = torch.cat([torch.arange(0, s, device=dev), ap[:k], torch.arange(e, T, device=dev)])
            row['k%.2f' % keep] = timeit(emb[:, sel, :], a.rep)
        out[sec] = row
        print('%4ds N=%5d (%.1f tok/s) T=%5d full=%8.1fms ' % (sec, N, N / sec, T, row['full'])
              + ' '.join('%s=%7.1f (%.2fx)' % (kk, vv, row['full'] / vv)
                         for kk, vv in row.items() if kk.startswith('k0')), flush=True)
    except Exception as ex:
        print('%4ds ERROR %s' % (sec, str(ex)[:140]), flush=True)
        out[sec] = {'error': str(ex)[:300]}
    json.dump(out, open(a.out, 'w'), indent=1)
print('SAVED', a.out)
