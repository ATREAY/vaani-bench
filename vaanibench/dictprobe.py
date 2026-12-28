"""Pronunciation dictionary × expressive tags on the latest TTS model.

1. Dictionary word inside an emotion tag and right before a sound tag.
2. Case sensitivity of keys (documented? we just observe).
3. Multi-word key.
4. A replacement that itself contains a tag: is it applied as a tag, read aloud, or stripped?
5. A key that is a substring of a longer word (does "Ram" also rewrite "Ramesh"?).

Run:  uv run python -m vaanibench.dictprobe
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import httpx

from . import metrics
from .clients import Sarvam

URL = "https://api.sarvam.ai/text-to-speech/pronunciation-dictionary"
DIC = {"pronunciations": {"en-IN": {
    "Zyqora": "zye-kora",
    "NASA": "naasa",
    "New Delhi": "Nayi Dilli",
    "Ram": "Raam",
    "Wowza": "<shout>wow</shout>",
    "hehe": "[LAUGH]",
}}}
SPK = "aparna_en_companion"
CASES = [
    ("in-tag", "<happy>Welcome to Zyqora, friends!</happy>", ["kora"]),
    ("before-sound", "Welcome to Zyqora [LAUGH] friends.", ["kora"]),
    ("plain", "Welcome to Zyqora, friends.", ["kora"]),
    ("case-upper", "NASA launched a rocket.", ["naasa", "nasa"]),
    ("case-lower", "nasa launched a rocket.", ["naasa", "nasa"]),
    ("multiword", "I live in New Delhi now.", ["nayi", "dilli"]),
    ("substring", "Ramesh and Ram went home.", ["ramesh"]),
    ("tag-in-replacement", "That was amazing, Wowza!", ["wow"]),
    ("sound-in-replacement", "That joke, hehe, was good.", []),
]


def main() -> None:
    sv = Sarvam()
    out = Path("results") / f"{datetime.now():%Y%m%d-%H%M%S}-dictprobe"; (out / "audio").mkdir(parents=True)
    rows = []
    r = httpx.post(URL, headers={"api-subscription-key": sv.s.api_key}, timeout=60,
                   files={"file": ("d.json", json.dumps(DIC, ensure_ascii=False).encode(), "application/json")})
    did = r.json().get("dictionary_id"); print("dict", r.status_code, did, r.text[:200] if not did else "")
    if not did:
        return
    try:
        for cid, text, expect in CASES:
            for use in (True, False):
                res = sv.tts(text, "en-IN", speaker=SPK, **({"dict_id": did} if use else {}))
                if not res.ok:
                    print("ERR", cid, res.error[:120]); continue
                (out / "audio" / f"{cid}_{'dict' if use else 'nodict'}.wav").write_bytes(res.audio)
                d = sv.dictate(res.audio, "en-IN"); d = d.get("transcript") if isinstance(d, dict) else d
                a = sv.stt(res.audio, "en-IN").transcript
                leak = metrics.spoken_tag_leak("<shout> </shout> [LAUGH]", (d or "") + " " + (a or ""))
                row = {"id": cid, "dict": use, "text": text, "saaras": a, "dictate": d, "dur": res.duration_s,
                       "leaks": leak, "warnings": res.warnings}
                rows.append(row)
                print(f"{cid:<22} dict={use!s:<5} dur {res.duration_s:.2f} | {d} | saaras: {a} {('LEAK ' + str(leak)) if leak else ''}", flush=True)
    finally:
        httpx.delete(f"{URL}/{did}", headers={"api-subscription-key": sv.s.api_key}, timeout=30)
    (out / "results.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows))
    print("→", out)


if __name__ == "__main__":
    main()
