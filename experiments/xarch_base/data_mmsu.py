"""MMSU dataset loading + condition preparation.

Defensive: MMSU column names are confirmed at runtime (introspect on first load). We normalize any
schema into a common Record so the rest of the pipeline is dataset-agnostic. Also builds the
text-only (STT), silence, and shuffled-audio condition inputs.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np

import config as C

MMSU_REPO = "ddwang2000/MMSU"
MMSU_SPLIT = "train"   # MMSU ships a single split named 'train' (5000 examples, 47 sub-tasks)

# Confirmed MMSU columns (from the HF dataset card / a real example):
#   id, task_name, audio(16k), question, choice_a, choice_b, choice_c, choice_d,
#   answer_gt, category(Perception/Reasoning), sub-category, sub-sub-category,
#   linguistics_sub_discipline
MMSU_CHOICE_COLS = ["choice_a", "choice_b", "choice_c", "choice_d"]
MMSU_CHOICE_LETTERS = ["A", "B", "C", "D"]


@dataclass
class Record:
    sample_id: str
    audio: np.ndarray            # mono float32 waveform @ TARGET_SR
    sr: int
    question: str
    options: List[str]           # the 4 MC choices (A,B,C,D order)
    answer: str                  # ground-truth answer TEXT (matches one option)
    task: str                    # task_name (one of 47 sub-tasks)
    category: str = ""           # Perception / Reasoning
    sub_category: str = ""
    transcript: Optional[str] = None   # filled later by STT (MMSU has none)
    source: str = "mmsu"
    prompt_text: Optional[str] = None  # if set, used verbatim (non-MC datasets)

    def prompt(self) -> str:
        """Build the prompt shared by both conditions.

        If prompt_text is set (non-multiple-choice datasets), use it verbatim.
        Otherwise build the MMSU multiple-choice prompt from question + options.
        """
        if self.prompt_text is not None:
            return self.prompt_text
        opts = "\n".join(f"{L}. {o}" for L, o in zip(MMSU_CHOICE_LETTERS, self.options))
        return (f"{self.question}\n{opts}\n"
                "Answer with the letter of the correct option.")

    def answer_letter(self) -> str:
        """Map the gold answer text back to its A/B/C/D letter (\"\" if not found)."""
        for L, o in zip(MMSU_CHOICE_LETTERS, self.options):
            if o.strip() == self.answer.strip():
                return L
        return ""


def _resample(wav: np.ndarray, sr: int, target_sr: int = C.TARGET_SR) -> np.ndarray:
    if sr == target_sr:
        return wav.astype(np.float32)
    import librosa
    return librosa.resample(wav.astype(np.float32), orig_sr=sr, target_sr=target_sr)



def _undecoded(ds):
    """Turn off the Audio feature's decoder; we decode bytes ourselves (no torchcodec/FFmpeg)."""
    try:
        from datasets import Audio
        if "audio" in getattr(ds, "features", {}):
            ds = ds.cast_column("audio", Audio(decode=False))
    except Exception as e:
        print("undecoded cast skipped:", str(e)[:80])
    return ds

def _load_audio_field(val: Any) -> tuple[np.ndarray, int]:
    """Handle HF Audio feature (dict with array/sampling_rate) or a path string."""
    if isinstance(val, dict) and val.get("bytes") is not None and "array" not in val:
        # datasets>=4 needs torchcodec (and its CUDA/FFmpeg libs) to decode the
        # Audio feature, so we keep it undecoded and read the bytes with soundfile instead.
        import io, soundfile as sf
        wav, sr = sf.read(io.BytesIO(val["bytes"]))
        wav = np.asarray(wav, dtype=np.float32)
    elif isinstance(val, dict) and "array" in val:
        wav = np.asarray(val["array"], dtype=np.float32)
        sr = int(val.get("sampling_rate", C.TARGET_SR))
    elif isinstance(val, str):
        import soundfile as sf
        wav, sr = sf.read(val)
        wav = np.asarray(wav, dtype=np.float32)
    else:
        raise TypeError(f"Unrecognized audio field type: {type(val)}")
    if wav.ndim > 1:                      # stereo -> mono
        wav = wav.mean(axis=1)
    return _resample(wav, sr), C.TARGET_SR


def load_mmsu(max_samples: Optional[int] = None, streaming: bool = False,
              task_filter: Optional[List[str]] = None,
              local_dir: Optional[str] = None):
    """Load MMSU. Prefers local parquet (no CDN), falls back to HF streaming.

    Local parquet dir is checked at `local_dir` (when a caller passes one, e.g. from --data_root),
    then C.MMSU_LOCAL_DIR, then C.MMSU_DURABLE_DIR. The first directory that holds parquet
    files wins; a directory without any falls through to the configured locations.
    task_filter: optional list of task_name values to keep.
    """
    from datasets import load_dataset, Dataset
    import glob, os

    # 1) Try local parquet files
    for mmsu_dir in ([local_dir] if local_dir else []) + [C.MMSU_LOCAL_DIR, C.MMSU_DURABLE_DIR]:
        parquets = sorted(glob.glob(os.path.join(mmsu_dir, "*.parquet")))
        if parquets:
            ds = load_dataset("parquet", data_files=parquets, split="train")
            if task_filter:
                keep = set(task_filter)
                ds = ds.filter(lambda r: r["task_name"] in keep)
            if max_samples:
                ds = ds.select(range(min(max_samples, len(ds))))
            return _undecoded(ds)

    # 2) Fallback: HF streaming (non-xet path). Set HTTP(S)_PROXY yourself if your network needs one.
    os.environ.setdefault("HTTP_PROXY", "")
    os.environ.setdefault("HTTPS_PROXY", "")
    ds = load_dataset(MMSU_REPO, split=MMSU_SPLIT, streaming=streaming,
                      cache_dir=C.HF_CACHE)
    if task_filter:
        keep = set(task_filter)
        ds = ds.filter(lambda r: r["task_name"] in keep)
    if max_samples and not streaming:
        ds = ds.select(range(min(max_samples, len(ds))))
    return _undecoded(ds)


def row_to_record(row: Dict[str, Any], idx: int = 0) -> Record:
    wav, sr = _load_audio_field(row["audio"])
    return Record(
        sample_id=str(row.get("id", idx)),
        audio=wav, sr=sr,
        question=str(row.get("question", "")),
        options=[str(row.get(c, "")) for c in MMSU_CHOICE_COLS],
        answer=str(row.get("answer_gt", "")),
        task=str(row.get("task_name", "unknown")),
        category=str(row.get("category", "")),
        sub_category=str(row.get("sub-category", "")),
    )


def to_records(ds, max_samples: Optional[int] = None) -> List[Record]:
    recs: List[Record] = []
    for i, row in enumerate(ds):
        if max_samples and i >= max_samples:
            break
        recs.append(row_to_record(row, i))
    return recs


# --------------------------------------------------------------------------------------
# Condition controls
# --------------------------------------------------------------------------------------
def make_silence(rec: Record) -> np.ndarray:
    """Silence-audio control: same length, zeroed waveform."""
    return np.zeros_like(rec.audio)


def make_shuffled(rec: Record, frame_s: float = 0.1, seed: int = C.SEED) -> np.ndarray:
    """Shuffled-audio control: permute short frames to destroy temporal structure, keep spectrum-ish."""
    rng = np.random.default_rng(seed)
    n = max(1, int(frame_s * rec.sr))
    frames = [rec.audio[i:i + n] for i in range(0, len(rec.audio), n)]
    rng.shuffle(frames)
    return np.concatenate(frames) if frames else rec.audio


def transcribe(recs: List[Record], asr_model: str = C.ASR_MODEL,
               device: str = C.DEVICE, batch_size: int = 8) -> List[str]:
    """Whisper STT for the text-only condition. Skips clips that already ship a transcript."""
    import torch
    from transformers import pipeline
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    asr = pipeline("automatic-speech-recognition", model=asr_model,
                   torch_dtype=dtype, device=device)
    out: List[str] = []
    for r in recs:
        if r.transcript:
            out.append(r.transcript)
            continue
        res = asr({"array": r.audio, "sampling_rate": r.sr})
        out.append(res["text"].strip())
    return out
