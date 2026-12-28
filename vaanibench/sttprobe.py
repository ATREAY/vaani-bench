"""Saaras speech-to-text probes: modes, word timestamps, keyterms, and batch diarization.

Uses clips the harness already generated where possible (no new TTS cost), plus one short
two-voice clip for diarization.

Run:  uv run python -m vaanibench.sttprobe
"""
from __future__ import annotations

import io
import json
import re
import subprocess
import tempfile
import wave
from datetime import datetime
from pathlib import Path

from sarvamai import SarvamAI

from .clients import Sarvam
from .config import get_settings

CORE = Path("results/20261225-000608/audio")


def wav_secs(b: bytes) -> float:
    with wave.open(io.BytesIO(b)) as w:
        return w.getnframes() / w.getframerate()


def main() -> None:
    s = get_settings()
    c = SarvamAI(api_subscription_key=s.api_key, timeout=120)
    sv = Sarvam()
    out: dict = {"modes": [], "timestamps": [], "keyterms": [], "diarization": None}

    # 1. modes on code-mixed and Tamil clips
    for clip, lang in [("mix-hinglish-deva__test.wav", "hi-IN"), ("mix-tanglish__test.wav", "ta-IN"),
                       ("lang-bn-IN__test.wav", "bn-IN")]:
        b = (CORE / clip).read_bytes()
        for mode in ["transcribe", "translate", "verbatim", "translit", "codemix"]:
            try:
                r = c.speech_to_text.transcribe(file=(clip, b, "audio/wav"), model="saaras:v4", mode=mode,
                                                language_code=lang)
                txt = r.transcript
                latin = sum(ch.isascii() and ch.isalpha() for ch in txt)
                letters = sum(ch.isalpha() for ch in txt) or 1
                out["modes"].append({"clip": clip, "mode": mode, "transcript": txt, "latin_share": round(latin / letters, 2),
                                     "language": getattr(r, "language_code", None)})
            except Exception as e:
                out["modes"].append({"clip": clip, "mode": mode, "error": str(getattr(e, "body", e))[:200]})
        print("modes", clip, flush=True)

    # 2. word timestamps sanity
    for clip, lang in [("lang-hi-IN__test.wav", "hi-IN"), ("lang-en-IN__test.wav", "en-IN"), ("lang-ta-IN__test.wav", "ta-IN")]:
        b = (CORE / clip).read_bytes()
        dur = wav_secs(b)
        try:
            r = c.speech_to_text.transcribe(file=(clip, b, "audio/wav"), model="saaras:v4", language_code=lang,
                                            with_timestamps=True, timestamp_granularity="word")
            ts = r.timestamps.dict() if getattr(r, "timestamps", None) else {}
            words = ts.get("words") or []
            st, en = ts.get("start_time_seconds") or [], ts.get("end_time_seconds") or []
            mono = all(a <= b2 for a, b2 in zip(st, st[1:])) and all(a <= b2 for a, b2 in zip(st, en))
            out["timestamps"].append({"clip": clip, "audio_secs": round(dur, 2), "n_words_ts": len(words),
                                      "n_words_transcript": len(r.transcript.split()), "first": st[:1], "last_end": en[-1:],
                                      "monotonic": mono, "past_end": bool(en and en[-1] > dur + 0.3),
                                      "words": words[:12], "transcript": r.transcript})
        except Exception as e:
            out["timestamps"].append({"clip": clip, "error": str(getattr(e, "body", e))[:300]})
        print("ts", clip, flush=True)

    # 3. keyterms: does biasing help with a code / brand the plain transcript gets wrong?
    tts = sv.tts("Your IFSC is IDIB0000001 and the app is called Zyqora.", "en-IN", speaker="aparna_en_companion")
    if tts.ok:
        for kt in (None, ["IDIB0000001", "Zyqora"]):
            kw = {"keyterms": kt} if kt else {}
            try:
                r = c.speech_to_text.transcribe(file=("kt.wav", tts.audio, "audio/wav"), model="saaras:v4",
                                                language_code="en-IN", **kw)
                out["keyterms"].append({"keyterms": kt, "transcript": r.transcript})
            except Exception as e:
                out["keyterms"].append({"keyterms": kt, "error": str(getattr(e, "body", e))[:200]})
    print("keyterms", flush=True)

    # 4. batch diarization on a two-voice clip
    a = sv.tts("नमस्ते, मैं आपकी कैसे मदद कर सकती हूँ?", "hi-IN", speaker="ritu_hi_conversation")
    b = sv.tts("मुझे अपना टिकट रद्द करना है।", "hi-IN", speaker="aayan_hi_conversational")
    c2 = sv.tts("ठीक है, आपका PNR नंबर बताइए।", "hi-IN", speaker="ritu_hi_conversation")
    if a.ok and b.ok and c2.ok:
        with tempfile.TemporaryDirectory() as td:
            files = []
            for i, x in enumerate((a, b, c2)):
                p = Path(td) / f"p{i}.wav"; p.write_bytes(x.audio); files.append(str(p))
            mix = Path(td) / "dialogue.wav"
            lst = Path(td) / "l.txt"; lst.write_text("".join(f"file '{f}'\n" for f in files))
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst),
                            "-ar", "16000", "-ac", "1", str(mix)], check=True)
            try:
                job = c.speech_to_text_job.create_job(model="saaras:v4", mode="transcribe", language_code="hi-IN",
                                                      with_diarization=True, num_speakers=2, with_timestamps=True)
                job.upload_files([str(mix)])
                job.start()
                st = job.wait_until_complete(poll_interval=3, timeout=300)
                od = Path(td) / "out"; od.mkdir()
                job.download_outputs(str(od))
                res = [json.loads(p.read_text()) for p in od.glob("*.json")]
                ent = (res[0].get("diarized_transcript") or {}).get("entries", []) if res else []
                out["diarization"] = {"job_state": getattr(st, "job_state", str(st))[:40],
                                      "speakers": sorted({e.get("speaker_id") for e in ent}),
                                      "entries": [{k: e.get(k) for k in ("speaker_id", "transcript", "start_time_seconds", "end_time_seconds")} for e in ent],
                                      "expected": ["A: नमस्ते...", "B: मुझे अपना टिकट...", "A: ठीक है..."],
                                      "raw_keys": list(res[0].keys()) if res else None}
            except Exception as e:
                out["diarization"] = {"error": f"{type(e).__name__}: {str(getattr(e, 'body', e))[:300]}"}
    print("diarization", flush=True)

    d = Path("results") / f"{datetime.now():%Y%m%d-%H%M%S}-sttprobe"
    d.mkdir(parents=True, exist_ok=True)
    (d / "probes.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"wrote {d}/probes.json")


if __name__ == "__main__":
    main()
