"""Voxtral prefill latency vs audio length, with the attention kernel pinned so the numbers are
comparable to qwen_prefill_scaling.py / phi4_prefill_scaling.py."""
import os, sys, time, json, argparse, tempfile, numpy as np, torch, soundfile as sf
from transformers import AutoProcessor, VoxtralForConditionalGeneration

p = argparse.ArgumentParser()
p.add_argument('--secs', default='30,60,120,300,600')
p.add_argument('--keeps', default='0.65,0.5,0.35')
p.add_argument('--rep', type=int, default=5)
p.add_argument('--attn', default='sdpa')
p.add_argument('--out', default=os.path.join(os.environ.get('RESULTS_DIR', '.'), 'voxtral_prefill_scaling.json'))
a = p.parse_args()
dev = 'cuda'
V = os.environ.get('AA_VOXTRAL', 'mistralai/Voxtral-Mini-3B-2507')
proc = AutoProcessor.from_pretrained(V)
model = VoxtralForConditionalGeneration.from_pretrained(V, dtype=torch.bfloat16, attn_implementation=a.attn)
model.requires_grad_(False); model.to(dev).eval()
ATOK = model.config.audio_token_id
print('attn=%s (config=%s) audio_tok=%s' % (a.attn, getattr(model.config.text_config, '_attn_implementation', '?'), ATOK), flush=True)
tmpd = tempfile.mkdtemp()

@torch.no_grad()
def timeit(embeds, rep):
    T = embeds.shape[1]; am = torch.ones(1, T, device=dev, dtype=torch.long)
    for _ in range(2): model.language_model(inputs_embeds=embeds, attention_mask=am, use_cache=False)
    torch.cuda.synchronize(); t = time.time()
    for _ in range(rep): model.language_model(inputs_embeds=embeds, attention_mask=am, use_cache=False)
    torch.cuda.synchronize()
    return (time.time() - t) / rep * 1000

out = {}
for sec in [int(x) for x in a.secs.split(',')]:
    wav = (np.random.randn(sec * 16000) * 0.01).astype(np.float32)
    try:
        fn = os.path.join(tmpd, 'a.wav'); sf.write(fn, wav, 16000)
        conv = [{'role': 'user', 'content': [{'type': 'audio', 'path': fn},
                                             {'type': 'text', 'text': 'Transcribe the audio.'}]}]
        inp = proc.apply_chat_template(conv, return_tensors='pt')
        inp = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in inp.items()}
        ids = inp['input_ids']; amask = (ids[0] == ATOK)
        with torch.no_grad():
            emb = model.get_input_embeddings()(ids).clone()
            af = model.get_audio_embeds(inp['input_features'].to(torch.bfloat16))
            emb[0, amask] = af.reshape(-1, af.shape[-1]).to(emb.dtype)
        N = int(amask.sum()); T = int(ids.shape[1]); pos = torch.where(amask)[0]
        row = {'N': N, 'T': T, 'tok_per_s': N / sec}
        row['full'] = timeit(emb, a.rep)
        s, e = int(pos[0]), int(pos[-1]) + 1
        for keep in [float(x) for x in a.keeps.split(',')]:
            k = int(N * keep)
            sel = torch.cat([torch.arange(0, s, device=dev), pos[:k], torch.arange(e, T, device=dev)])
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
