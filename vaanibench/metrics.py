"""Intelligibility metrics: compare the script that was sent to TTS with what STT heard back."""

from __future__ import annotations

import difflib
import re
import unicodedata

TAG_RE = re.compile(r"</?[a-zA-Z]+>|\[[A-Za-z]+\]")
EMOTION_TAGS = {"happy", "sad", "angry", "fear", "confused", "lust", "whisper", "shout"}
SOUND_TAGS = {"LAUGH", "CRY", "SIGH", "COUGH"}


def strip_tags(text: str) -> str:
    return TAG_RE.sub(" ", text)


def extract_tags(text: str) -> list[str]:
    return [m.group(0) for m in TAG_RE.finditer(text)]


def normalize(text: str) -> str:
    """Remove tags, punctuation and case; keep letters, combining marks (Indic matras) and digits."""
    text = unicodedata.normalize("NFC", strip_tags(text)).lower()
    out = []
    for ch in text:
        cat = unicodedata.category(ch)
        if cat[0] in ("L", "M", "N"):
            out.append(ch)
        else:
            out.append(" ")
    return " ".join("".join(out).split())


def _edit_distance(a: list, b: list) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


def wer(ref: str, hyp: str) -> float:
    r, h = normalize(ref).split(), normalize(hyp).split()
    if not r:
        return 0.0 if not h else 1.0
    return _edit_distance(r, h) / len(r)


def cer(ref: str, hyp: str) -> float:
    r, h = normalize(ref).replace(" ", ""), normalize(hyp).replace(" ", "")
    if not r:
        return 0.0 if not h else 1.0
    return _edit_distance(list(r), list(h)) / len(r)


def word_diff(ref: str, hyp: str) -> dict[str, list[str]]:
    """Words the TTS likely dropped (in script, not heard) and words that appeared from nowhere."""
    r, h = normalize(ref).split(), normalize(hyp).split()
    missing, extra = [], []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=r, b=h, autojunk=False).get_opcodes():
        if op in ("delete", "replace"):
            missing.extend(r[i1:i2])
        if op in ("insert", "replace"):
            extra.extend(h[j1:j2])
    return {"missing": missing, "extra": extra}


def spoken_tag_leak(text: str, hyp: str) -> list[str]:
    """Tag names that were *heard* in the audio (e.g. the model read '<happy>' aloud)."""
    heard = normalize(hyp).split()
    leaks = []
    for tag in extract_tags(text):
        name = tag.strip("<>/[]").lower()
        if name in heard and name not in normalize(strip_tags(text)).split():
            leaks.append(tag)
    return leaks


def chars_per_second(text: str, duration_s: float | None) -> float | None:
    if not duration_s:
        return None
    return len(normalize(text).replace(" ", "")) / duration_s
