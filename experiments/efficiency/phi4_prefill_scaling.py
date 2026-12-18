"""Phi-4-multimodal: does the audio-token count (and hence the prefill bottleneck) scale with
duration, or is it capped by a 30s encoder window? Measures N(duration) and prefill latency at
full vs keep rates. No generation, no data needed (synthetic audio: latency is length-driven)."""
import os, sys, time, json, argparse, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from transformers.cache_utils import DynamicCache
if not hasattr(DynamicCache, 'get_usable_length'):
    DynamicCache.get_usable_length = lambda self, n, layer_idx=0: self.get_seq_length(layer_idx)
PHI = os.environ.get("AA_PHI4", "microsoft/Phi-4-multimodal-instruct")
SPEECH = 2

p = argparse.ArgumentParser()
p.add_argument('--secs', default='30,60,120,300,600')
p.add_argument('--keeps', default='0.65,0.5,0.35')
p.add_argument('--rep', type=int, default=5)
p.add_argument('--attn', default='sdpa', help="must match the other models' kernel or the cross-model comparison is confounded (eager is O(N^2) in memory and inflates the speedup)")
p.add_argument('--out', default=os.path.join(os.environ.get('RESULTS_DIR', '.'), 'phi4_prefill_scaling.json'))
a = p.parse_args()
dev = 'cuda'
from transformers import AutoModelForCausalLM, AutoProcessor
proc = AutoProcessor.from_pretrained(PHI, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(PHI, torch_dtype=torch.bfloat16, trust_remote_code=True,
                                             _attn_implementation=a.attn)
try:
    model.load_adapter(PHI, adapter_name='speech', adapter_kwargs={'subfolder': 'speech-lora'})
    model.set_adapter('speech')
except Exception as _e:   # keep going on the base weights, but say so: timings then lack the LoRA
    print('WARNING: speech-LoRA adapter not loaded (%s); timing the base model' % str(_e)[:90], flush=True)
model.requires_grad_(False); model.to(dev).eval()
# 200011 is Phi-4-multimodal's <|endoftext11|> audio placeholder id, used if the config does not name one
audio_tok = getattr(model.config, 'audio_token_id', None) or 200011
print('attn=%s audio_tok=%s' % (a.attn, audio_tok), flush=True)
MSG = "<|audio_1|>\nTranscribe the audio verbatim. Output only the exact words spoken, no commentary."
prompt = proc.tokenizer.apply_chat_template([{"role": "user", "content": MSG}], tokenize=False, add_generation_prompt=True)

@torch.no_grad()
def timeit(embeds, rep):
    T = embeds.shape[1]; am = torch.ones(1, T, device=dev, dtype=torch.long)
    for _ in range(2):
        model(inputs_embeds=embeds, attention_mask=am, use_cache=False, return_dict=True, input_mode=SPEECH)
    torch.cuda.synchronize(); t = time.time()
    for _ in range(rep):
        model(inputs_embeds=embeds, attention_mask=am, use_cache=False, return_dict=True, input_mode=SPEECH)
    torch.cuda.synchronize()
    return (time.time() - t) / rep * 1000

out = {}
for sec in [int(x) for x in a.secs.split(',')]:
    wav = (np.random.randn(sec * 16000) * 0.01).astype(np.float32)
    try:
        inp = proc(text=prompt, audios=[(wav, 16000)], return_tensors='pt')
        inp = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in inp.items()}
        ids = inp['input_ids'][0]
        ap = (ids == audio_tok).nonzero(as_tuple=True)[0]
        N, T = len(ap), int(ids.shape[0])
        with torch.no_grad():
            o = model(**inp, output_hidden_states=True, use_cache=False, return_dict=True)
            emb = o.hidden_states[0].clone()   # post-injection embeds (layer-0 input)
            del o; torch.cuda.empty_cache()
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
