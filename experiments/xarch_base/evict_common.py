"""Shared helper for the cross-architecture harness: the span of the audio placeholder tokens."""
from __future__ import annotations


def span(ids, audio_tok):
    """[start, end) of the contiguous run of audio placeholder tokens in a 1-D id tensor."""
    apos = (ids == audio_tok).nonzero(as_tuple=True)[0]
    return int(apos[0]), int(apos[-1]) + 1
