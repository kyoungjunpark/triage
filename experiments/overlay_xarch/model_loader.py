"""Arch-aware loader so the same experiments run on Qwen2.5-Omni-3B, Qwen3-Omni-30B-A3B,
Phi-4-multimodal, and Voxtral-Mini. All expose get_input_embeddings() and config.audio_token_id (or equivalent).
Phi-4 uses a different API (audio_input_features + speech LoRA adapter) but we normalize it here."""
from __future__ import annotations
import os
import torch


def load_thinker(model_id, arch='qwen2_5', device='cuda', attn='sdpa'):
    if arch == 'voxtral':
        # Voxtral (Mistral) exposes a different surface than the Qwen thinkers: audio embeddings
        # come from `get_audio_embeds`, and the decoder that must be forwarded with
        # `inputs_embeds` is `model.language_model`, not the top-level wrapper. Rather than
        # branching at every call site, return a proxy that answers the thinker contract the MCQ
        # and ASR harnesses already use -- get_audio_features / get_input_embeddings / __call__ --
        # and delegates everything else (including `.model`, `.lm_head`, so ECV.get_core finds the
        # layer stack for the Stage-2 replay) to the language model.
        from transformers import AutoProcessor, VoxtralForConditionalGeneration
        proc = AutoProcessor.from_pretrained(model_id)
        full = VoxtralForConditionalGeneration.from_pretrained(
            model_id, dtype=torch.bfloat16, attn_implementation=attn)
        full.requires_grad_(False)
        full.to(device).eval()

        class _VoxThinker:
            def __init__(self, full):
                self._full = full
                self._lm = full.language_model
                self.config = full.config

            def __getattr__(self, k):            # .model, .lm_head, .device, ...
                return getattr(self._lm, k)

            def __call__(self, *a, **kw):
                return self._lm(*a, **kw)

            def get_input_embeddings(self):
                return self._full.get_input_embeddings()

            def get_audio_features(self, input_features, feature_attention_mask=None):
                if input_features.dtype != torch.bfloat16:
                    input_features = input_features.to(torch.bfloat16)
                return self._full.get_audio_embeds(input_features)

        return proc, _VoxThinker(full), full.config.audio_token_id
    if arch == 'phi4':
        from transformers import AutoModelForCausalLM, AutoProcessor, AutoConfig
        # Phi-4's remote code calls the pre-4.47 cache API during generation. transformers 4.57
        # dropped `DynamicCache.get_usable_length` / `get_max_length`, which free decoding needs (the
        # MCQ path reads logits only). DynamicCache is unbounded, so the usable length is just the
        # cached length.
        try:
            from transformers.cache_utils import DynamicCache as _DC
            if not hasattr(_DC, 'get_usable_length'):
                def _usable(self, new_seq_length=None, layer_idx=0):
                    return self.get_seq_length(layer_idx)
                _DC.get_usable_length = _usable
            if not hasattr(_DC, 'get_max_length'):
                _DC.get_max_length = lambda self: None
        except Exception as _ce:
            print(f'phi4 cache shim: {str(_ce)[:80]}')
        proc = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        # Phi-4 remote code; config patched for eager attn (no flash-attn on aarch64).
        # The remote `Phi4MMModel.__init__` calls peft's `get_peft_model` on the *inner* model, and
        # peft 0.20 reads `prepare_inputs_for_generation` off it. Transformers moved that method to
        # GenerationMixin, so on 4.57 the inner class no longer has it and loading dies before the
        # weights are read. Attach the real implementation (not a stub -- a stub would silently
        # break any later .generate()).
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        from transformers import GenerationMixin as _GM
        for _cls in ('modeling_phi4mm.Phi4MMModel', 'modeling_phi4mm.Phi4MMForCausalLM'):
            try:
                _k = get_class_from_dynamic_module(_cls, model_id)
                if not hasattr(_k, 'prepare_inputs_for_generation'):
                    _k.prepare_inputs_for_generation = _GM.prepare_inputs_for_generation
            except Exception as _e:
                print(f'phi4 shim {_cls}: {str(_e)[:80]}')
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
        # transformers 4.57 renamed `num_logits_to_keep` to `logits_to_keep`, so the remote
        # forward receives None for its own name and dies on `hidden_states[:, -None:, :]`. Only
        # generation passes it, which is why MCQ (logits-only) never hit this. 1 = keep the last
        # position, which is what decoding wants.
        try:
            _cls = type(model)
            if not getattr(_cls, '_nlk_patched', False):
                _orig_fwd = _cls.forward
                def _fwd(self, *fa, **fkw):
                    if fkw.get('num_logits_to_keep', 0) is None:
                        fkw['num_logits_to_keep'] = 1
                    return _orig_fwd(self, *fa, **fkw)
                _cls.forward = _fwd
                _cls._nlk_patched = True
        except Exception as _pe:
            print(f'phi4 num_logits_to_keep shim: {str(_pe)[:80]}')
        model.requires_grad_(False); model.to(device).eval()

        class _Phi4Thinker:
            """Phi-4 with `input_mode=SPEECH` pinned on every forward.

            Phi-4-multimodal selects its LoRA adapter from `input_mode`; a forward that omits it
            runs the *text* path, so the speech adapter silently does nothing and the model that
            answers is not the model we mean to measure. Every call site in the MCQ/ASR harnesses
            forwards `inputs_embeds` without it, so it is pinned here rather than threaded through
            each of them. Everything else delegates, so ECV.get_core still finds the layer stack.
            """
            SPEECH = 2

            def __init__(self, m):
                self._m = m
                self.config = m.config

            def __getattr__(self, k):
                return getattr(self._m, k)

            def __call__(self, *a, **kw):
                kw.setdefault('input_mode', self.SPEECH)
                # Phi-4's audio encoder is wrapped in gradient checkpointing, which marks its
                # activations `requires_grad=True` even in eval and with every parameter frozen.
                # Any forward outside no_grad then yields outputs that cannot be `.numpy()`d. Qwen
                # has no checkpointing, so the shared call sites carry no guard; pin it here instead
                # of at each of them.
                with torch.no_grad():
                    return self._m(*a, **kw)

            def generate(self, *a, **kw):
                # `__getattr__` would hand `generate` straight to the wrapped model, skipping the
                # `input_mode` injection above -- so a free-decode run would silently generate in
                # TEXT mode with the speech adapter inert. MCQ never noticed because it reads
                # logits; ASR does not have that luxury.
                kw.setdefault('input_mode', self.SPEECH)
                with torch.no_grad():
                    return self._m.generate(*a, **kw)

            def get_input_embeddings(self):
                return self._m.get_input_embeddings()

        model = _Phi4Thinker(model)
        # audio_token_id from config
        audio_tok = getattr(model.config, 'audio_token_id', None)
        if audio_tok is None:
            # search in tokenizer
            audio_tok = proc.tokenizer.convert_tokens_to_ids('<|audio|>')
            if audio_tok == proc.tokenizer.unk_token_id:
                audio_tok = 200011  # Phi-4-multimodal's audio placeholder id; fallback when '<|audio|>' is not a token
        return proc, model, audio_tok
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
