"""Discover which voices the model under test accepts.

The model's voice list isn't published, but an unknown `speaker` returns an error that lists the
available ones. That list is parsed once and cached in results/_voices.txt (no characters are spent:
the request is rejected before synthesis).
"""
from __future__ import annotations

import re

from .config import ROOT

CACHE = ROOT / "results" / "_voices.txt"
VOICE_ID = re.compile(r"\b[a-z]+_(?:[a-z]{2}|enhi)_[a-z_]+\b")


def available_voices(refresh: bool = False) -> list[str]:
    legacy = ROOT / "private_notes" / "pro_voices.txt"  # the author's original copy, if present
    for p in ([] if refresh else [CACHE, legacy]):
        if p.exists() and p.read_text().split():
            return p.read_text().split()
    from .clients import Sarvam
    r = Sarvam().tts("Hello.", "en-IN", speaker="__no_such_voice__")
    found = sorted(set(VOICE_ID.findall(r.error or "")))
    if found:
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_text("\n".join(found))
    return found
