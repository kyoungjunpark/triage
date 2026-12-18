"""Arch-aware loader so the same experiments run on Qwen2.5-Omni-3B, Qwen3-Omni-30B-A3B,
and Phi-4-multimodal. All expose get_input_embeddings() and config.audio_token_id (or equivalent).
Phi-4 uses a different API (audio_input_features + speech LoRA adapter) but we normalize it here."""
from __future__ import annotations
import os
import torch


def _rb_load_thinker_hf(model_id, arch='qwen2_5', device='cuda', attn='sdpa'):
    if arch == 'phi4':
        from transformers import AutoModelForCausalLM, AutoProcessor, AutoConfig
        proc = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        # Phi-4's remote code wraps its own *base* module in a peft adapter for the VISION path
        # (`get_peft_model(self.model, vision_lora_config, ...)`, modeling_phi4mm.py:1959), and
        # peft >= 0.17 caches `base_model.prepare_inputs_for_generation` in its constructor. A base
        # module has no such method, so the load dies with
        #   AttributeError: 'Phi4MMModel' object has no attribute 'prepare_inputs_for_generation'
        # before a single weight is read. The vision adapter cannot simply be skipped -- line 1950
        # asserts `config.vision_lora is not None` -- so give the class the attribute peft wants.
        # The stub is only ever reached through the vision adapter, which no audio experiment uses;
        # the speech LoRA is loaded explicitly below and is untouched by this.
        try:
            from transformers.dynamic_module_utils import get_class_from_dynamic_module
            _K = get_class_from_dynamic_module('modeling_phi4mm.Phi4MMModel', model_id)
            if not hasattr(_K, 'prepare_inputs_for_generation'):
                _K.prepare_inputs_for_generation = lambda self, *a, **k: {}
                print('phi4: stubbed Phi4MMModel.prepare_inputs_for_generation for peft', flush=True)
        except Exception as _e:
            print('phi4: could not pre-resolve Phi4MMModel (%s)' % str(_e)[:80], flush=True)
        # Second patch. Phi-4's remote forward slices
        #   logits = self.lm_head(hidden_states[:, -num_logits_to_keep:, :])
        # and transformers 4.57 no longer supplies that kwarg (it renamed it `logits_to_keep`), so
        # every direct `model(inputs_embeds=...)` call -- used by the observed-attention pass and
        # the spliced-embedding decode -- would fail with
        #   TypeError: bad operand type for unary -: 'NoneType'
        # Default it to 0, which is HF's "keep all logits".
        try:
            _KC = get_class_from_dynamic_module('modeling_phi4mm.Phi4MMForCausalLM', model_id)
            _orig_fwd = _KC.forward
            if not getattr(_orig_fwd, '_nltk_defaulted', False):
                def _fwd(self, *args, **kw):
                    if kw.get('num_logits_to_keep', None) is None:
                        kw['num_logits_to_keep'] = 0
                    return _orig_fwd(self, *args, **kw)
                _fwd._nltk_defaulted = True
                _KC.forward = _fwd
                print('phi4: defaulted num_logits_to_keep=0 on Phi4MMForCausalLM.forward', flush=True)
        except Exception as _e:
            print('phi4: could not patch forward (%s)' % str(_e)[:80], flush=True)
        # Phi-4 remote code, loaded with eager attention
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.bfloat16,
            trust_remote_code=True, _attn_implementation='eager')
        # Speech LoRA adapter. The `subfolder=` route silently fails when model_id is a local
        # snapshot dir, which leaves the speech path un-adapted -- so try the direct path first and
        # assert loudly if neither works (an un-adapted Phi-4 is a different model).
        import os as _os
        _loaded = False
        for _src, _kw in ((_os.path.join(model_id, 'speech-lora'), {}),
                          (model_id, {"subfolder": "speech-lora"})):
            try:
                if _kw or _os.path.isdir(_src):
                    model.load_adapter(_src, adapter_name="speech", adapter_kwargs=_kw)
                    model.set_adapter("speech"); _loaded = True
                    print(f"speech adapter loaded from {_src}")
                    break
            except Exception as e:
                print(f"speech adapter via {_src}: {str(e)[:120]}")
        if not _loaded:
            raise RuntimeError("Phi-4 speech LoRA NOT loaded; refusing to run un-adapted")
        model.requires_grad_(False); model.to(device).eval()
        # audio_token_id from config
        audio_tok = getattr(model.config, 'audio_token_id', None)
        if audio_tok is None:
            # search in tokenizer
            audio_tok = proc.tokenizer.convert_tokens_to_ids('<|audio|>')
            if audio_tok == proc.tokenizer.unk_token_id:
                audio_tok = 200011  # Phi-4-multimodal's audio placeholder id; fallback when '<|audio|>' is not a token
        return proc, model, audio_tok
    elif arch == 'voxtral':
        from transformers import VoxtralForConditionalGeneration, AutoProcessor
        proc = AutoProcessor.from_pretrained(model_id)
        model = VoxtralForConditionalGeneration.from_pretrained(
            model_id, dtype=torch.bfloat16, attn_implementation=attn)
        model.requires_grad_(False); model.to(device).eval()
        return proc, model, model.config.audio_token_id
    elif arch == 'qwen2audio':
        # The bolted-on control: a frozen Whisper encoder joined to a text LM by a projector, as
        # opposed to the Omni pair, which were trained with both towers in the loop. This is the
        # model the Stage-1 read collapses on, so it has to load through the same path as the rest
        # or the comparison is between two harnesses.
        from transformers import Qwen2AudioForConditionalGeneration, AutoProcessor
        proc = AutoProcessor.from_pretrained(model_id)
        model = Qwen2AudioForConditionalGeneration.from_pretrained(
            model_id, dtype=torch.bfloat16, attn_implementation=attn)
        model.requires_grad_(False); model.to(device).eval()
        tok = getattr(model.config, 'audio_token_index', None)
        if tok is None:
            tok = proc.tokenizer.convert_tokens_to_ids('<|AUDIO|>')
        return proc, model, tok
    elif arch == 'qwen3':
        from transformers import (Qwen3OmniMoeProcessor,
                                  Qwen3OmniMoeThinkerForConditionalGeneration)
        proc = Qwen3OmniMoeProcessor.from_pretrained(model_id)
        thinker = Qwen3OmniMoeThinkerForConditionalGeneration.from_pretrained(
            model_id, dtype=torch.bfloat16, attn_implementation=attn,
            **({'device_map': 'auto'} if os.environ.get('AA_SHARD') == '1' else {}))
    elif arch == 'qwen2_5':
        from transformers import (Qwen2_5OmniProcessor,
                                  Qwen2_5OmniThinkerForConditionalGeneration)
        proc = Qwen2_5OmniProcessor.from_pretrained(model_id)
        thinker = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
            model_id, dtype=torch.bfloat16, attn_implementation=attn,
            **({'device_map': 'auto'} if os.environ.get('AA_SHARD') == '1' else {}))
    else:
        raise ValueError(f'unknown arch {arch!r}')
    thinker.requires_grad_(False)
    # AA_SHARD=1 spreads the thinker over all visible GPUs; AA_SHARD=i/k (with a slash) is a different
    # switch, the item shard that msweep_mcq.standard_split reads
    if os.environ.get('AA_SHARD') == '1':
        # accelerate has already placed the weights across the visible GPUs; calling .to(device)
        # would drag all 60 GB back onto one card and defeat the point.
        thinker.eval()
        print('AA_SHARD=1: thinker sharded over %d GPUs -> %s'
              % (torch.cuda.device_count(), getattr(thinker, 'hf_device_map', 'n/a')), flush=True)
    else:
        thinker.to(device).eval()
    return proc, thinker, thinker.config.audio_token_id


def span(ids, audio_tok):
    """[start, end) of the contiguous run of audio placeholder tokens in a 1-D id tensor."""
    apos = (ids == audio_tok).nonzero(as_tuple=True)[0]
    return int(apos[0]), int(apos[-1]) + 1


def load_thinker(model_id, arch='qwen2_5', device='cuda', attn='sdpa'):
    """the release loader; with AA_RB_MOE_FAST=1, Qwen 30B's MoE blocks get the bitwise-identical
    fast forward of moe_fastpath.py (checked here, and off again if the check fails)."""
    out = _rb_load_thinker_hf(model_id, arch, device, attn)
    if arch == 'qwen3' and os.environ.get('AA_RB_MOE_FAST') == '1':
        import moe_fastpath as _MF
        n = _MF.install(out[1])
        try:
            k = _MF.check(out[1])
            print(f'MoE fast path on {n} blocks; {k} bitwise checks passed', flush=True)
        except RuntimeError as e:
            _MF.uninstall(out[1])
            print(f'MoE fast path OFF: {e}', flush=True)
    return out
