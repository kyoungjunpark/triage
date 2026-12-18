"""Latency: audio-LLM (full / our compression) vs an ASR->text cascade, at several audio lengths.
Headline = TIME-TO-FIRST-TOKEN (TTFT): the cascade must transcribe the WHOLE clip (autoregressive)
before it can answer, whereas the audio LLM answers from a single (compressed) prefill.

Per length we time three paths to the first answer token, plus peak memory:
  ours_full : thinker prefill on all N audio tokens
  ours_comp : thinker prefill on r2*N tokens (Stage-1+2 budget; timing depends on COUNT, dummy keep)
  cascade   : Whisper transcribe (encode + autoregressive decode) + thinker prefill on the transcript
Same thinker serves as the cascade's text LLM (fair; no separate model). Whisper-small.en (cached).
The audio is the first TEDLIUM talk ($AA_TEDLIUM), cut or tiled to each length. Tab. I.3 takes the cascade
column from this script (our column comes from early_cut_efficiency.py --time_encoder):
    python latency_cascade.py --arch qwen2_5 --model_id "$AA_M3B" --secs 30,60,300
    python latency_cascade.py --arch qwen3 --model_id "$AA_M30B" --secs 30,300,600
"""
from __future__ import annotations
import os, sys, json, argparse, io, glob, time
import numpy as np, torch, soundfile as sf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_loader import load_thinker
from data_mmsu import _resample
import config as C

TED = os.environ.get("AA_TEDLIUM", "")
SYS = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of "
       "perceiving auditory and visual inputs, as well as generating text and speech.")


def load_wav(sec):
    import pyarrow.parquet as pq
    au = next(pq.ParquetFile(TED).iter_batches(batch_size=1, columns=["audio"])).to_pydict()["audio"][0]
    wav, sr = sf.read(io.BytesIO(au["bytes"])); wav = np.asarray(wav, np.float32)
    if wav.ndim > 1: wav = wav.mean(1)
    wav = _resample(wav, sr); need = int(sec * 16000)
    return (wav[:need] if len(wav) >= need else np.tile(wav, int(np.ceil(need / len(wav))))[:need])


def build_audio(proc, thinker, audio_tok, arch, wav, dev):
    embed = thinker.get_input_embeddings()
    if arch == 'qwen3':
        fe = proc.feature_extractor(wav, sampling_rate=16000, padding=True, truncation=False,
                                    max_length=len(wav), return_attention_mask=True, return_tensors='pt')
        enc = thinker.get_audio_features(fe['input_features'].to(dev, torch.bfloat16),
                                         feature_attention_mask=fe['attention_mask'].to(dev))
        pre = proc.tokenizer("<|im_start|>user\n", return_tensors='pt').input_ids.to(dev)[0]
        post = proc.tokenizer("\nWhat is happening in this audio?<|im_end|>\n<|im_start|>assistant\n",
                              return_tensors='pt').input_ids.to(dev)[0]
        return embed(pre), enc, embed(post)
    conv = [{"role": "system", "content": [{"type": "text", "text": SYS}]},
            {"role": "user", "content": [{"type": "audio", "audio": wav},
                                         {"type": "text", "text": "What is happening in this audio?"}]}]
    text = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
    inp = proc(text=text, audio=[wav], sampling_rate=16000, return_tensors='pt')
    inp = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in inp.items()}
    ids = inp['input_ids'][0]; ap = (ids == audio_tok).nonzero(as_tuple=True)[0]; s, e = int(ap[0]), int(ap[-1]) + 1
    enc = thinker.get_audio_features(inp['input_features'], feature_attention_mask=inp.get('feature_attention_mask'))
    em = embed(ids); return em[:s], enc, em[e:]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--arch', default='qwen2_5'); p.add_argument('--model_id', required=True)
    p.add_argument('--secs', default='10,30,60'); p.add_argument('--r2', type=float, default=0.25)
    p.add_argument('--whisper_id', default='openai/whisper-small.en')
    p.add_argument('--iters', type=int, default=4); p.add_argument('--device', default='cuda')
    a = p.parse_args(); dev = a.device; secs = [int(x) for x in a.secs.split(',')]
    proc, thinker, audio_tok = load_thinker(a.model_id, a.arch, dev, attn='sdpa')
    tok = proc.tokenizer
    from transformers import pipeline
    asr = pipeline("automatic-speech-recognition", model=a.whisper_id, device=0, chunk_length_s=30,
                   torch_dtype=torch.float16)

    @torch.no_grad()
    def ttft_embeds(seq):  # prefill -> logits for first token; return wall-clock (s) + peak GB
        am = torch.ones(seq.shape[:2], dtype=torch.long, device=dev)
        for _ in range(1): thinker(inputs_embeds=seq, attention_mask=am, use_cache=True, return_dict=True)
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        ts = []
        for _ in range(a.iters):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            o = thinker(inputs_embeds=seq, attention_mask=am, use_cache=True, return_dict=True)
            _ = o.logits[0, -1].argmax(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t0)
        return float(np.median(ts)), torch.cuda.max_memory_allocated() / 1e9

    @torch.no_grad()
    def ttft_ids(ids):
        for _ in range(1): thinker(input_ids=ids, use_cache=True, return_dict=True)
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        ts = []
        for _ in range(a.iters):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            o = thinker(input_ids=ids, use_cache=True, return_dict=True)
            _ = o.logits[0, -1].argmax(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t0)
        return float(np.median(ts)), torch.cuda.max_memory_allocated() / 1e9

    def whisper_time(wav):
        _ = asr(wav.copy())  # warmup
        torch.cuda.synchronize(); ts = []
        for _ in range(max(2, a.iters // 2)):
            torch.cuda.synchronize(); t0 = time.perf_counter(); txt = asr(wav.copy())['text']
            torch.cuda.synchronize(); ts.append(time.perf_counter() - t0)
        return float(np.median(ts)), txt

    rows = []
    for sec in secs:
        wav = load_wav(sec)
        pre, enc, post = build_audio(proc, thinker, audio_tok, a.arch, wav, dev); N = enc.shape[0]
        K = max(1, int(N * a.r2))
        seq_full = torch.cat([pre, enc, post], 0).unsqueeze(0)
        seq_comp = torch.cat([pre, enc[:K], post], 0).unsqueeze(0)
        t_full, m_full = ttft_embeds(seq_full)
        t_comp, m_comp = ttft_embeds(seq_comp)
        w_t, txt = whisper_time(wav)
        # cascade text side: feed transcript to the SAME thinker
        q = (f"You are given a transcript of an audio clip.\nTranscript: \"{txt.strip()}\"\n\n"
             f"What is happening in this audio?")
        conv = [{"role": "system", "content": [{"type": "text", "text": SYS}]},
                {"role": "user", "content": [{"type": "text", "text": q}]}]
        ids = tok(proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False), return_tensors='pt').input_ids.to(dev)
        t_txt, m_txt = ttft_ids(ids)
        row = {'sec': sec, 'N_audio': N, 'K': K, 'transcript_tokens': int(ids.shape[1]),
               'ttft_ours_full': t_full, 'ttft_ours_comp': t_comp,
               'ttft_cascade': w_t + t_txt, 'whisper_s': w_t, 'cascade_text_s': t_txt,
               'peakGB_ours_comp': m_comp, 'peakGB_cascade_text': m_txt, 'peakGB_ours_full': m_full}
        rows.append(row)
        print(f"sec={sec:4d} N={N:5d} K={K:5d} | TTFT ours_full {t_full*1e3:7.1f}ms  ours_comp {t_comp*1e3:7.1f}ms  "
              f"cascade {(w_t+t_txt)*1e3:7.1f}ms (whisper {w_t*1e3:.0f}+text {t_txt*1e3:.0f})", flush=True)
    out = {'arch': a.arch, 'r2': a.r2, 'whisper': a.whisper_id, 'rows': rows}
    json.dump(out, open(f"{os.environ.get('RESULTS_DIR', './results')}/latency_cascade_{a.arch}.json", 'w'), indent=1)
    print("saved")


if __name__ == '__main__': main()
