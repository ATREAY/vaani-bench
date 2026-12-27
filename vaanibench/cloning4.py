"""Instant Voice Cloning (beta), round 4: reference formats and the long-text / duration controls.

1. Create a voice from the same stock reference in other documented formats (mp3, flac, 8 kHz
   telephony WAV, stereo WAV): accepted? same identity (median pitch) as the WAV original?
2. Long English text (~950 chars, documented max 1000) is split into sentence chunks server-side:
   is every sentence present, and are the joins clean (no long gaps)?
3. max_audio_duration: documented as "time-stretched to fit" and "silently floored to the reference
   clip's duration when the clip is longer". Does output length follow the request?
4. ref_audio_duration (documented as an override for dubbing): does it change anything?

References are Sarvam stock voices (results/_clone_refs), never a real person. Voices are deleted.

Run:  uv run python -m vaanibench.cloning4
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from datetime import datetime

from .analysis import analyze
from .clients import wav_duration
from .cloning import ROOT, Study, _cut, _err_summary

SENTENCES = [f"Sentence {w}: " + s for w, s in zip(
    ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"],
    ["the train left the station a little after six in the morning.",
     "most passengers were still half asleep in their seats.",
     "a vendor walked down the aisle selling tea and biscuits.",
     "outside, the fields were covered in a thin layer of fog.",
     "the conductor checked tickets and wished everyone a good day.",
     "a child near the window counted the cows they passed.",
     "by eight o'clock the sun had burned the fog away.",
     "the train slowed down as it crossed a long iron bridge.",
     "below, fishermen were already out on the wide river.",
     "someone started playing an old song on a small radio.",
     "the next station was crowded with families and luggage.",
     "finally, the train reached the city just before noon."])]
LONG_EN = " ".join(SENTENCES)
NUMS = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"]


def convert(wav: bytes, args: list[str], ext: str) -> bytes:
    with tempfile.TemporaryDirectory() as d:
        src, dst = f"{d}/in.wav", f"{d}/out.{ext}"
        open(src, "wb").write(wav)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", src, *args, dst], check=True)
        return open(dst, "rb").read()


def main() -> None:
    out = ROOT / "results" / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-cloning4")
    st = Study(out, keep=False)
    st.voices += [a for a in sys.argv[1:] if a.startswith("svc-")]
    try:
        refs = st.make_references()
        ref = refs["en"]
        src_f0 = analyze(ref).f0_median_hz
        probe_text = "The quick brown fox jumps over the lazy dog near the river bank."

        # 1. reference formats
        variants = [("wav", ref, "audio/wav"),
                    ("mp3", convert(ref, ["-b:a", "128k"], "mp3"), "audio/mpeg"),
                    ("flac", convert(ref, [], "flac"), "audio/flac"),
                    ("wav-8k", convert(ref, ["-ar", "8000"], "wav"), "audio/wav"),
                    ("wav-stereo", convert(ref, ["-ac", "2"], "wav"), "audio/wav")]
        first_vid = None
        for name, data, ctype in variants:
            ext = "mp3" if name == "mp3" else ("flac" if name == "flac" else "wav")
            import httpx
            from .cloning import API, _hdr
            for attempt in range(6):
                r = httpx.post(f"{API}/voices/create", headers=_hdr(st.key), timeout=120,
                               files={"file": (f"ref.{ext}", data, ctype)}, data={"name": f"vb4-{name}", "language": "en-IN"})
                if r.status_code != 429:
                    break
                import time; time.sleep(20)
            if r.status_code not in (200, 201):
                st.log({"id": f"fmt-{name}", "status": r.status_code, "deviation": True, "summary": _err_summary(r)[:150]}); continue
            vid = r.json().get("data", r.json()).get("voice_id"); st.voices.append(vid)
            first_vid = first_vid or vid
            resp, audio, _ = st.gen({"voice_id": vid, "text": probe_text, "language_code": "en-IN"})
            if resp.status_code != 200:
                st.log({"id": f"fmt-{name}", "status": resp.status_code, "deviation": True, "summary": _err_summary(resp)}); continue
            (out / "audio" / f"fmt-{name}.wav").write_bytes(audio)
            f0 = analyze(audio).f0_median_hz
            sc = st.score(probe_text, audio, "en-IN")
            dev = (f0 and src_f0 and abs(f0 - src_f0) > 30) or (sc.get("cer") or 0) > 0.15
            st.log({"id": f"fmt-{name}", "status": 200, "f0": f0, "src_f0": src_f0, "cer": sc.get("cer"),
                    "transcript": sc.get("transcript"), "deviation": bool(dev),
                    "summary": f"F0 {f0:.0f} Hz (source {src_f0:.0f}) | CER {sc.get('cer')} | {str(sc.get('transcript'))[:70]}"})
        vid = first_vid
        if not vid:
            return

        # 2. long text chunked server-side
        resp, audio, _ = st.gen({"voice_id": vid, "text": LONG_EN, "language_code": "en-IN"})
        if resp.status_code == 200:
            (out / "audio" / "long-en.wav").write_bytes(audio)
            dur = wav_duration(audio) or 0
            heard, t = [], 0.0
            while t < dur:
                heard.append(st.sv.stt(_cut(audio, t, min(dur, t + 25)), "en-IN").transcript or "")
                t += 25
            joined = " ".join(heard).lower()
            missing = [n for n in NUMS if f"sentence {n}" not in joined and f"sentence {NUMS.index(n) + 1}" not in joined]
            a = analyze(audio)
            st.log({"id": "long-en-chunked", "status": 200, "chars": len(LONG_EN), "dur": round(dur, 1), "transcript": joined,
                    "missing": missing, "pause_ratio": a.pause_ratio, "deviation": bool(missing),
                    "summary": f"{len(LONG_EN)} chars → {dur:.1f}s, pause ratio {a.pause_ratio:.2f}; missing: {missing or 'none'}"})
        else:
            st.log({"id": "long-en-chunked", "status": resp.status_code, "deviation": True, "summary": _err_summary(resp)})

        # 3. max_audio_duration (ref is ~11.8 s)
        text = "This sentence is long enough that it normally takes about five or six seconds to say out loud."
        resp, base, _ = st.gen({"voice_id": vid, "text": text, "language_code": "en-IN"})
        base_d = wav_duration(base) if resp.status_code == 200 else None
        for mx in ("3", "5", "20"):
            resp, audio, _ = st.gen({"voice_id": vid, "text": text, "language_code": "en-IN", "max_audio_duration": mx})
            if resp.status_code != 200:
                st.log({"id": f"max-{mx}", "status": resp.status_code, "summary": _err_summary(resp)[:150]}); continue
            d = wav_duration(audio)
            (out / "audio" / f"max-{mx}.wav").write_bytes(audio)
            sc = st.score(text, audio, "en-IN")
            dev = d is not None and d > float(mx) + 0.3
            st.log({"id": f"max-{mx}", "status": 200, "dur": d, "base_dur": base_d, "cer": sc.get("cer"),
                    "deviation": dev, "summary": f"max {mx}s → {d:.2f}s (unconstrained {base_d:.2f}s) | CER {sc.get('cer')}"})

        # 4. ref_audio_duration override
        for rad in (None, "3", "30"):
            data = {"voice_id": vid, "text": text, "language_code": "en-IN"} | ({"ref_audio_duration": rad} if rad else {})
            resp, audio, _ = st.gen(data)
            if resp.status_code != 200:
                st.log({"id": f"refdur-{rad}", "status": resp.status_code, "summary": _err_summary(resp)[:150]}); continue
            a = analyze(audio)
            st.log({"id": f"refdur-{rad}", "status": 200, "dur": a.duration_s, "f0": a.f0_median_hz,
                    "summary": f"dur {a.duration_s:.2f}s F0 {a.f0_median_hz:.0f} Hz"})
    finally:
        st.cleanup()
        st.report()
        print("chars used:", st.chars, "→", out)


if __name__ == "__main__":
    main()
