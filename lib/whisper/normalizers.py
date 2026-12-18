"""Shim so that `from whisper.normalizers import EnglishTextNormalizer` resolves to the
vendored copy in english_normalizer.py without openai-whisper installed. That copy carries a
zero-argument subclass (HF's EnglishTextNormalizer requires english_spelling_mapping)."""
from english_normalizer import EnglishTextNormalizer  # noqa: F401
