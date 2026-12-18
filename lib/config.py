"""Shared settings: data paths, the HF cache, device, sample rate, seed, and the ASR model that
transcribes the text-only condition.

Paths default under ./audio_attn and can be overridden via env vars.
"""
from __future__ import annotations

import os

# --------------------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------------------
PROJECT_ROOT = os.environ.get("AUDIO_ATTN_ROOT", "./audio_attn")
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
HF_CACHE = os.environ.get("HF_HOME", os.path.join(PROJECT_ROOT, "hf_cache"))
os.environ.setdefault("HF_HOME", HF_CACHE)

# Secondary data location, checked after the primary one
DURABLE_ROOT = os.environ.get("AA_DURABLE_ROOT", "./audio_attn/durable")
MMSU_LOCAL_DIR = os.environ.get(
    "MMSU_LOCAL_DIR",
    os.path.join(DATA_DIR, "mmsu")  # ./audio_attn/data/mmsu
)
MMSU_DURABLE_DIR = os.path.join(DURABLE_ROOT, "data", "mmsu")

DEVICE = "cuda"
TARGET_SR = 16000

# ASR model for the text-only condition transcript.
ASR_MODEL = os.environ.get("AUDIO_ATTN_ASR", "openai/whisper-large-v3")

SEED = 42
