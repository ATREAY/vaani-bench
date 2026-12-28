"""Per-voice robustness: one hard sentence per language through many voices.

The day-1 sweep used a simple sentence for all 224 voices. This checks whether some voices
fail on harder text (number + date + sound tag + English word) that others handle.

Run:  uv run python -m vaanibench.voicestress [--per-lang 5]
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from . import metrics
from .clients import Sarvam

HARD = {
    "hi-IN": "15 अगस्त को ₹2,450 का ऑर्डर डिलीवर होगा [LAUGH] थैंक यू!",
    "en-IN": "Your order of ₹2,450 arrives on 15 August [LAUGH] thank you!",
    "ta-IN": "ஆகஸ்ட் 15 அன்று ₹2,450 ஆர்டர் வரும் [LAUGH] தேங்க் யூ!",
    "bn-IN": "১৫ আগস্ট ₹2,450-এর অর্ডার আসবে [LAUGH] থ্যাংক ইউ!",
}


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--per-lang", type=int, default=5); a = ap.parse_args()
    from .voices import available_voices
    voices = available_voices()
    sv = Sarvam()
    out = Path("results") / f"{datetime.now():%Y%m%d-%H%M%S}-voicestress"; (out / "audio").mkdir(parents=True)
    rows = []
    for lang, text in HARD.items():
        tag = lang[:2]
        pool = [v for v in voices if f"_{tag}_" in v][: a.per_lang]
        for v in pool:
            r = sv.tts(text, lang, speaker=v)
            if not r.ok:
                rows.append({"voice": v, "lang": lang, "error": r.error[:150]}); print("ERR", v, r.error[:80]); continue
            (out / "audio" / f"{v}.wav").write_bytes(r.audio)
            d = sv.dictate(r.audio, lang); d = d.get("transcript") if isinstance(d, dict) else d
            st = sv.stt(r.audio, lang).transcript
            ref = metrics.strip_tags(text)
            cer = metrics.cer(ref, st or "")
            ver = sv.verify(text, st, lang, audio=r.audio) if cer > 0.05 else {}
            row = {"voice": v, "lang": lang, "saaras": st, "dictate": d, "cer": round(cer, 3), "dur": r.duration_s,
                   "leak": metrics.spoken_tag_leak(text, d or ""), "p_same": ver.get("p_same"),
                   "second_agrees": ver.get("second_listener_agrees"), "issues": ver.get("issues")}
            rows.append(row)
            flag = row["leak"] or (ver and ver.get("equivalent") is False and ver.get("second_listener_agrees") is not False)
            print(f"[{'FLAG' if flag else 'ok  '}] {v:<28} CER {cer:.2f} | {d}", flush=True)
    (out / "results.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows))
    print("→", out)


if __name__ == "__main__":
    main()
