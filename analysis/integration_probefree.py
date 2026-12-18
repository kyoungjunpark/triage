#!/usr/bin/env python3
"""How well does an audio encoder speak its language model's input language?

The Stage-1 read transfers well to some audio LLMs and collapses on others. Describing the
difference after the fact ("the encoder is bolted on") is not a test that can be applied to a new
model; this script turns it into one.

The quantity has to be computable BEFORE anything is fitted: no ridge, no labels, no downstream
run. So it is measured where the two towers actually meet -- the projected audio embedding that is
spliced into the language model's input sequence -- against the only reference the language model
itself provides, its own token embedding matrix.

Four measures, all from weights plus a handful of unlabelled clips, none of them fitted:

  occ_cos    mean cosine from each projected audio embedding to its nearest *text* token embedding.
             A jointly trained encoder lands audio where words already live; a bolted-on projector
             lands it off-manifold and the LM has to re-encode from scratch.
  occ_norm   median ||audio embedding|| / median ||text embedding||. Scale mismatch is the crudest
             form of the same thing and needs no geometry at all.
  occ_var    fraction of audio-embedding variance inside the top-k principal subspace of the text
             embedding matrix (k chosen to hold 90% of text variance). Subspace occupancy.
  drift      how far the audio positions move through the first few layers, ||h_L - h_0|| / ||h_0||
             averaged over audio positions (drift_L<L>; drift_L2 is the screen's Delta_2), and the
             same divided by the text positions' movement in the same forward pass
             (drift_ratio_L<L>). Foreign inputs get rewritten hardest. This is the only measure
             that needs a forward pass; the other three need only weights.

None of these looks at attention, so none of them can be accused of being our target in disguise.

Usage:
    python integration_probefree.py --arch qwen2_5 --model Qwen/Qwen2.5-Omni-3B --n 24
    python integration_probefree.py --arch qwen2audio --model Qwen/Qwen2-Audio-7B-Instruct --n 24

Writes one JSON per model; `--out` defaults to $RESULTS_DIR/integration/<arch>.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


SYS = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of "
       "perceiving auditory and visual inputs, as well as generating text and speech.")
INSTR = "Transcribe the audio verbatim. Output only the exact words spoken, no commentary."
# AA_INSTR swaps the instruction *wording* inside whatever format the model normally uses. Every
# architecture accepts it, so prompt sensitivity can be measured on the same axis for all of them.
# AA_BARE_PROMPT (in build_prompt) changes the prompt *format* instead, where the model allows it.
if os.environ.get("AA_INSTR"):
    INSTR = os.environ["AA_INSTR"]


def build_prompt(proc, wav, arch, dev, tmpd):
    """One prompt per architecture, copied from the script that already deploys that architecture.

    The measures below compare audio embeddings against the LM's text embeddings, so the prompt
    only has to be the one the model is normally run with -- but it has to be *that* one, or the
    audio span lands in a different place and the comparison is against a different context.
    """
    import soundfile as sf
    if arch in ("qwen2_5", "qwen3"):
        # Qwen-Omni is normally run with the long system turn above. AA_BARE_PROMPT=1 drops it, the
        # largest format change this processor accepts without breaking.
        conv = [{"role": "system", "content": [{"type": "text", "text": SYS}]},
                {"role": "user", "content": [{"type": "audio", "audio": wav},
                                             {"type": "text", "text": INSTR}]}]
        if os.environ.get("AA_BARE_PROMPT") == "1":
            conv = conv[1:]
        text = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
        inp = proc(text=text, audio=[wav], sampling_rate=16000, return_tensors="pt")
    elif arch == "phi4":
        msg = "<|audio_1|>\n" + INSTR
        # AA_BARE_PROMPT=1 strips the chat template this model is normally run with.
        if os.environ.get("AA_BARE_PROMPT") == "1":
            prompt = msg
        else:
            prompt = proc.tokenizer.apply_chat_template([{"role": "user", "content": msg}],
                                                        tokenize=False, add_generation_prompt=True)
        inp = proc(text=prompt, audios=[(wav, 16000)], return_tensors="pt")
    elif arch == "voxtral":
        fn = os.path.join(tmpd, "a.wav"); sf.write(fn, wav, 16000)
        conv = [{"role": "user", "content": [{"type": "audio", "path": fn},
                                             {"type": "text", "text": "Transcribe the audio."}]}]
        inp = proc.apply_chat_template(conv, return_tensors="pt")
    elif arch == "meralion":
        tmpl = "Given the following audio context: <SpeechHere>\n\nText instruction: " + INSTR
        conv = [{"role": "user", "content": tmpl}]
        text = proc.tokenizer.apply_chat_template(conversation=conv, tokenize=False,
                                                  add_generation_prompt=True)
        inp = proc(text=text, audios=wav)
    elif arch == "ultravox":
        # Ultravox is normally run bare -- placeholder plus instruction, no role markup. That makes
        # it the mirror image of the qwen2audio AA_BARE_PROMPT switch: there a model normally run
        # with a chat template is stripped of one, here a model normally run without gets one. The
        # pair is what separates "this model's rho is format-sensitive" from "format changes move
        # every model's rho".
        txt = "<|audio|>\n" + INSTR
        if os.environ.get("AA_CHAT_WRAP") == "1":
            txt = proc.tokenizer.apply_chat_template(
                [{"role": "user", "content": txt}], tokenize=False, add_generation_prompt=True)
        inp = proc(audio=np.asarray(wav, np.float32), text=txt,
                   sampling_rate=16000, return_tensors="pt")
    elif arch == "granite":
        # This processor ships no chat_template, so the Granite-3.3 role markup is written out
        # rather than generated. Getting it wrong would put the audio span in a different context,
        # which is exactly what these measures are sensitive to.
        text = ("<|start_of_role|>user<|end_of_role|><|audio|>" + INSTR +
                "<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>")
        inp = proc(text, torch.tensor(wav, dtype=torch.float32).unsqueeze(0), return_tensors="pt")
    elif arch == "qwen2audio":
        fn = os.path.join(tmpd, "a.wav"); sf.write(fn, wav, 16000)
        if os.environ.get("AA_BARE_PROMPT") == "1":
            # Qwen2-Audio's own pre-chat format: no system turn and no role markup.
            text = ("<|audio_bos|><|AUDIO|><|audio_eos|>" + INSTR)
        else:
            conv = [{"role": "user", "content": [{"type": "audio", "audio_url": fn},
                                                 {"type": "text", "text": INSTR}]}]
            text = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
        # transformers 4.57 renamed this kwarg; the old name is silently IGNORED, which produces a
        # prompt with an audio placeholder and no audio behind it.
        inp = proc(text=text, audio=[wav], sampling_rate=16000, return_tensors="pt", padding=True)
    else:
        raise SystemExit("no prompt builder for arch %r -- add one rather than guessing" % arch)
    out = {}
    for k, v in inp.items():
        if torch.is_tensor(v):
            v = v.to(dev)
            if k == "input_features" and arch == "qwen3":
                v = v.to(torch.bfloat16)
        out[k] = v
    return out


def _text_embedding_matrix(model):
    """The LM's own input embedding matrix (all rows), as float32."""
    emb = model.get_input_embeddings().weight.detach()
    return emb.float()


def occupancy(audio_e: torch.Tensor, text_W: torch.Tensor, var_keep=0.90, chunk=4096):
    """The three weight-only measures. audio_e [N,H], text_W [V,H], both float32 on CPU."""
    a = audio_e
    an = a / (a.norm(dim=1, keepdim=True) + 1e-9)
    tn = text_W / (text_W.norm(dim=1, keepdim=True) + 1e-9)

    # nearest-neighbour cosine, chunked over the vocabulary so a 150k x 4096 matrix never lands
    best = torch.full((a.shape[0],), -1.0)
    for i in range(0, tn.shape[0], chunk):
        sims = an @ tn[i:i + chunk].T
        best = torch.maximum(best, sims.max(dim=1).values)
    occ_cos = float(best.mean())

    occ_norm = float(a.norm(dim=1).median() / (text_W.norm(dim=1).median() + 1e-9))

    # principal subspace of the text embeddings, from a sample (the full matrix is not needed and
    # a 150k-row SVD is the slowest thing here by an order of magnitude)
    idx = torch.randperm(text_W.shape[0])[:20000]
    Ts = text_W[idx]
    Ts = Ts - Ts.mean(0, keepdim=True)
    # economy SVD on the covariance side
    _, S, V = torch.linalg.svd(Ts, full_matrices=False)
    ev = (S ** 2)
    k = int((torch.cumsum(ev, 0) / ev.sum() < var_keep).sum().item()) + 1
    Vk = V[:k]
    ac = a - a.mean(0, keepdim=True)
    proj = ac @ Vk.T
    occ_var = float((proj ** 2).sum() / ((ac ** 2).sum() + 1e-9))
    return dict(occ_cos=occ_cos, occ_norm=occ_norm, occ_var=occ_var, text_rank_k=k)


def drift(hidden_states, s, e, n_text_tail=32, layers=(1, 2, 3, 4, 6, 8)):
    """Relative movement of audio positions vs text positions over the first few layers.

    hidden_states is the tuple transformers returns: index 0 is the embedding output, so
    hidden_states[L] is the output of layer L.
    """
    h0 = hidden_states[0][0].float()
    out = {}
    for L in layers:
        if L >= len(hidden_states):
            continue
        hL = hidden_states[L][0].float()
        d = (hL - h0).norm(dim=1) / (h0.norm(dim=1) + 1e-9)
        a = float(d[s:e].mean())
        t = float(d[e:e + n_text_tail].mean()) if e + 2 < h0.shape[0] else float("nan")
        out["drift_L%d" % L] = a
        out["drift_ratio_L%d" % L] = a / t if t == t and t > 0 else float("nan")
    return out



def measure_rho(proc, model, audio_tok, arch, dev, tmpd, rows, n_train):
    """The paper's Stage-1 read, on a new architecture, with nothing else changed.

    g is Eq. (1) with the audio rows as the query set -- attention summed over every layer and head
    from the audio rows onto the audio columns. The prior is the same closed-form ridge on the same
    spliced audio embeddings the rest of the pipeline uses, fit on the first `n_train` clips and
    scored by Spearman on the rest. This is the outcome the screen is meant to predict.
    """
    from probe_learnability import ridge_fit, ridge_pred
    def _sp(a, b):
        a, b = np.asarray(a, float), np.asarray(b, float)
        ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
        return float(np.corrcoef(ra, rb)[0, 1])

    X, Y = [], []
    for wav, _tx in rows:
        try:
            inp = build_prompt(proc, wav, arch, dev, tmpd)
            ids = inp["input_ids"][0]
            # same two conventions as the screen path: a placeholder expanded into input_ids, or a
            # span reported separately and spliced at forward time (Ultravox). Read, never pop --
            # the model needs these fields alongside audio_values.
            if "audio_token_start_idx" in inp:
                s = int(inp["audio_token_start_idx"][0])
                e = s + int(inp["audio_token_len"][0])
            else:
                pos = (ids == audio_tok).nonzero(as_tuple=True)[0]
                s, e = int(pos[0]), int(pos[-1]) + 1
            N = e - s
            if N < 16:
                continue
            with torch.no_grad():
                out = model(**inp, output_attentions=True, output_hidden_states=True,
                            use_cache=False, return_dict=True)
            g = np.zeros(N)
            for att in out.attentions:
                g += att[0, :, s:e, s:e].sum(dim=(0, 1)).float().cpu().numpy()
            X.append(out.hidden_states[0][0][s:e].float().cpu().numpy())
            Y.append((g - g.mean()) / (g.std() + 1e-6))
            del out
            torch.cuda.empty_cache()
        except Exception as ex:                        # noqa: BLE001
            torch.cuda.empty_cache()
            print("rho clip err", str(ex)[:110], flush=True)
    if len(X) < n_train + 4:
        print("too few clips for rho (%d)" % len(X)); return None
    w = ridge_fit(np.concatenate(X[:n_train]), np.concatenate(Y[:n_train]))
    rr = [_sp(ridge_pred(w, x), y) for x, y in zip(X[n_train:], Y[n_train:])]
    return dict(rho=float(np.mean(rr)), rho_sd=float(np.std(rr)),
                n_train=n_train, n_test=len(rr))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--n", type=int, default=24, help="clips; the measures saturate quickly")
    p.add_argument("--out", default="")
    # Clip source. LibriSpeech is the default; FLEURS and TED-LIUM test whether the number is a
    # property of the model or of read English speech.
    p.add_argument("--clips", default="librispeech", choices=("librispeech", "fleurs", "tedlium"))
    # Disjoint draws. A bootstrap within one draw cannot see between-draw variance; --offset takes
    # a non-overlapping block of clips, so repeated runs give independent samples.
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--rho", action="store_true",
                   help="also measure the Stage-1 read (the screen's outcome variable)")
    p.add_argument("--n_train", type=int, default=40)
    p.add_argument("--n_rho_test", type=int, default=40)
    a = p.parse_args()
    dev = "cuda"
    import tempfile
    tmpd = tempfile.mkdtemp()

    from model_loader import load_thinker
    proc, model, audio_tok = load_thinker(a.model, a.arch, dev, attn="eager")
    from asr_nll import load_ls
    def _clips(k):
        if a.clips == "fleurs":
            from msweep_ablation_asr import load_bench
            return [(r[0], r[1]) for r in load_bench("fleurs", k)]
        if a.clips == "tedlium":
            # 60 s windows instead of 5--10 s utterances: tests whether the measure depends on how
            # much audio it is shown. Same chunking as the long-form harness.
            import glob, io, soundfile as _sf, pyarrow.parquet as pq
            TED = os.environ.get("AA_TEDLIUM",
                                 "./audio_attn/data/benchmarks/tedlium_long/data/*.parquet")
            TED = (sorted(glob.glob(TED)) or [TED])[0]     # AA_TEDLIUM may be a file or a glob
            out = []
            for b in pq.ParquetFile(TED).iter_batches(batch_size=2, columns=["audio"]):
                for au in b.to_pydict()["audio"]:
                    w, sr = _sf.read(io.BytesIO(au["bytes"])); w = np.asarray(w, np.float32)
                    if w.ndim > 1: w = w.mean(1)
                    L = int(60 * sr)
                    for st in range(0, len(w) - int(15 * sr), L):
                        out.append((w[st:st + L], ""))
                        if len(out) >= k: return out
            return out
        return load_ls(k)
    rows = _clips(a.n + a.offset + 6)[a.offset: a.offset + a.n]

    text_W = _text_embedding_matrix(model).cpu()
    emb = model.get_input_embeddings()

    A, drifts = [], []
    for wav, _tx in rows:
        try:
            inp = build_prompt(proc, wav, a.arch, dev, tmpd)
            ids = inp["input_ids"][0]
            # Most processors expand the audio placeholder into one id per audio token, so the span
            # is found by searching for that id. Ultravox does not -- it reports the span separately
            # and splices the embeddings at forward time, so searching finds nothing and every clip
            # dies with an empty-index error. Prefer the reported span when there is one.
            if "audio_token_start_idx" in inp:
                # read, do not pop: the model requires these alongside audio_values
                s = int(inp["audio_token_start_idx"][0])
                e = s + int(inp["audio_token_len"][0])
            else:
                pos = (ids == audio_tok).nonzero(as_tuple=True)[0]
                s, e = int(pos[0]), int(pos[-1]) + 1
            with torch.no_grad():
                out = model(**inp, output_hidden_states=True, use_cache=False, return_dict=True)
            h0 = out.hidden_states[0][0]
            A.append(h0[s:e].float().cpu())
            drifts.append(drift(out.hidden_states, s, e))
            del out
            torch.cuda.empty_cache()
        except Exception as ex:                            # noqa: BLE001
            print("clip err", str(ex)[:120], flush=True)

    if not A:
        print("no clips survived; nothing to report")
        return 1
    audio_e = torch.cat(A, 0)
    res = occupancy(audio_e, text_W)
    for k in drifts[0]:
        res[k] = float(np.nanmean([d[k] for d in drifts]))
    # Keep the per-clip values, not just their mean. The screen's whole claim is that two classes of
    # model sit on either side of an empty band, and a band between two point estimates is not a
    # separation until the estimates have a width. Bootstrapping needs the clips.
    res["drift_L2_perclip"] = [float(d.get("drift_L2", float("nan"))) for d in drifts]
    res["drift_L1_perclip"] = [float(d.get("drift_L1", float("nan"))) for d in drifts]
    if a.rho:
        # Apply --offset to the rho clips too, so repeats with different offsets are disjoint.
        k = a.n_train + a.n_rho_test
        rrows = _clips(k + a.offset + 6)[a.offset: a.offset + k]
        r = measure_rho(proc, model, audio_tok, a.arch, dev, tmpd, rrows, a.n_train)
        if r:
            res.update(r)
            print("RHO = %.4f (sd %.3f over %d test clips)" % (r["rho"], r["rho_sd"], r["n_test"]),
                  flush=True)
    res.update(model=a.model, arch=a.arch, n_clips=len(A), n_audio_tokens=int(audio_e.shape[0]),
               hidden=int(audio_e.shape[1]), vocab=int(text_W.shape[0]))
    out = a.out or os.path.join(os.environ.get("RESULTS_DIR", "./audio_attn/results"),
                                "integration", "%s.json" % a.arch)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res, indent=1))
    print("saved", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
