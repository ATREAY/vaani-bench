"""Latest TTS model, edge round 3: things not covered by earlier suites.

1. REST vs HTTP stream parity for tags and normalisation (same text, same voice).
2. Pronunciation dictionary as a workaround for today's findings (sq.ft., No., masked card).
3. Newlines / paragraph breaks: are they read, ignored, or paused on?
4. Text in one language sent with another language_code.
5. One very long token with no spaces.

Run:  uv run python -m vaanibench.edges3
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import httpx
from sarvamai import SarvamAI

from . import metrics
from .analysis import analyze
from .clients import Sarvam
from .config import get_settings


def listen(sv: Sarvam, audio: bytes, lang: str) -> tuple[str, str]:
    a = sv.stt(audio, lang).transcript
    d = sv.dictate(audio, lang)
    return a, (d.get("transcript") if isinstance(d, dict) else str(d))


def main() -> None:
    s = get_settings()
    sv = Sarvam()
    out = Path("results") / f"{datetime.now():%Y%m%d-%H%M%S}-edges3"
    (out / "audio").mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    chars = 0

    def log(row: dict) -> None:
        rows.append(row)
        print(f"[{'DEV ' if row.get('deviation') else 'ok  '}] {row['id']:<26} {str(row.get('summary'))[:150]}", flush=True)

    # 1. REST vs stream parity
    for cid, lang, spk, text in [
        ("parity-tags-en", "en-IN", "aparna_en_companion", "<happy>That is great news!</happy> [LAUGH] See you soon."),
        ("parity-neg-rupee", "en-IN", "aparna_en_companion", "Your balance is -₹1,234.50 today."),
        ("parity-hi-tags", "hi-IN", "ritu_hi_conversation", "<sad>आज मन ठीक नहीं है।</sad> [SIGH]"),
    ]:
        rest = sv.tts(text, lang, speaker=spk)
        strm = sv.tts_stream(text, lang, speaker=spk, output_audio_codec="wav") if hasattr(sv, "tts_stream") else None
        chars += 2 * len(text)
        res = {}
        for name, r in (("rest", rest), ("stream", strm)):
            if r is None or not r.ok:
                res[name] = {"error": (r.error[:120] if r else "no stream helper")}
                continue
            (out / "audio" / f"{cid}-{name}.wav").write_bytes(r.audio)
            a, d = listen(sv, r.audio, lang)
            res[name] = {"saaras": a, "dictate": d, "dur": round(analyze(r.audio).duration_s, 2),
                         "leaks": metrics.spoken_tag_leak(text, d or "")}
        dev = any(v.get("leaks") for v in res.values()) or ("error" in res.get("stream", {}))
        if "rest" in res and "stream" in res and "dur" in res["rest"] and "dur" in res["stream"]:
            dev = dev or abs(res["rest"]["dur"] - res["stream"]["dur"]) > 0.4 * res["rest"]["dur"]
        log({"id": cid, "text": text, **res, "deviation": dev,
             "summary": f"REST: {res.get('rest', {}).get('dictate')} | STREAM: {res.get('stream', {}).get('dictate') or res.get('stream')}"})

    # 2. dictionary workaround
    c = SarvamAI(api_subscription_key=s.api_key, timeout=60)
    dic = {"pronunciations": {"hi-IN": {"sq.ft.": "स्क्वायर फीट", "No.": "नंबर"},
                              "en-IN": {"No.": "number", "XXXX": "X X X X"}}}
    dict_id = None
    try:
        r = httpx.post("https://api.sarvam.ai/text-to-speech/pronunciation-dictionary",
                       headers={"api-subscription-key": s.api_key},
                       files={"file": ("d.json", json.dumps(dic, ensure_ascii=False).encode(), "application/json")}, timeout=60)
        dict_id = r.json().get("dictionary_id")
        log({"id": "dict-create", "status": r.status_code, "summary": dict_id or r.text[:150], "deviation": not dict_id})
    except Exception as e:
        log({"id": "dict-create", "summary": str(e)[:150], "deviation": True})
    if dict_id:
        for cid, lang, spk, text, must in [
            ("dict-sqft-hi", "hi-IN", "ritu_hi_conversation", "फ्लैट 1200 sq.ft. का है।", "स्क्वायर"),
            ("dict-no-hi", "hi-IN", "ritu_hi_conversation", "बस No. 45 शाम को निकलेगी।", "नंबर"),
            ("dict-no-en", "en-IN", "aparna_en_companion", "Bus No. 45 leaves at noon.", "number"),
            ("dict-card-en", "en-IN", "aparna_en_companion", "Paid with card XXXX XXXX XXXX 4821.", "x x x x x x x x x x x x"),
        ]:
            r = sv.tts(text, lang, speaker=spk, dict_id=dict_id)
            chars += len(text)
            if not r.ok:
                log({"id": cid, "summary": r.error[:150], "deviation": True}); continue
            a, d = listen(sv, r.audio, lang)
            ok = must.lower() in (d or "").lower() or must.lower() in (a or "").lower()
            log({"id": cid, "text": text, "saaras": a, "dictate": d, "deviation": not ok,
                 "summary": f"{'fixed' if ok else 'NOT fixed'} by dictionary | {d}"})
        try:
            httpx.delete(f"https://api.sarvam.ai/text-to-speech/pronunciation-dictionary/{dict_id}",
                         headers={"api-subscription-key": s.api_key}, timeout=30)
        except Exception:
            pass

    # 3. newlines
    for cid, text in [("newline-single", "First line.\nSecond line."),
                      ("newline-para", "First paragraph.\n\nSecond paragraph."),
                      ("no-newline", "First line. Second line.")]:
        r = sv.tts(text, "en-IN", speaker="aparna_en_companion"); chars += len(text)
        if not r.ok:
            log({"id": cid, "summary": r.error[:150], "deviation": True}); continue
        st = analyze(r.audio)
        a, d = listen(sv, r.audio, "en-IN")
        log({"id": cid, "dur": round(st.duration_s, 2), "pause_ratio": round(st.pause_ratio, 2), "dictate": d,
             "deviation": "slash" in (d or "").lower() or "new line" in (d or "").lower(),
             "summary": f"dur {st.duration_s:.2f}s pause {st.pause_ratio:.2f} | {d}"})

    # 4. language_code mismatch
    for cid, text, lang, spk in [("hi-text-ta-code", "आज मौसम बहुत अच्छा है।", "ta-IN", "gokul_ta_narration"),
                                 ("ta-text-hi-code", "இன்று வானிலை நன்றாக உள்ளது.", "hi-IN", "ritu_hi_conversation"),
                                 ("en-text-bn-code", "The weather is lovely today.", "bn-IN", "arnab_bn_conversation")]:
        r = sv.tts(text, lang, speaker=spk); chars += len(text)
        if not r.ok:
            log({"id": cid, "status": r.status, "summary": r.error[:160], "deviation": False}); continue
        true_lang = {"आ": "hi-IN", "இ": "ta-IN", "T": "en-IN"}[text[0]]
        a, d = listen(sv, r.audio, true_lang)
        cer = metrics.cer(text, d or "")
        log({"id": cid, "warnings": r.warnings, "dictate": d, "cer": round(cer, 3),
             "deviation": cer > 0.3 and not r.warnings,
             "summary": f"200, warnings={r.warnings} | heard as {true_lang}: {d} (CER {cer:.2f})"})

    # 5. long token, no spaces
    tok = "ABCDEFGHIJ" * 30
    r = sv.tts(f"Code {tok} end.", "en-IN", speaker="aparna_en_companion"); chars += len(tok) + 10
    if r.ok:
        st = analyze(r.audio)
        a, d = listen(sv, r.audio, "en-IN")
        log({"id": "long-token-300", "dur": round(st.duration_s, 2), "dictate": (d or "")[:200], "warnings": r.warnings,
             "deviation": st.duration_s < 20,
             "summary": f"dur {st.duration_s:.1f}s (300 letters spelled would take ~60s+) | {(d or '')[:120]}"})
    else:
        log({"id": "long-token-300", "status": r.status, "summary": r.error[:160], "deviation": False})

    (out / "results.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows))
    print(f"\n~{chars} chars → {out}")


if __name__ == "__main__":
    main()
