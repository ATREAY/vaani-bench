"""Instant Voice Cloning (beta), round 2: areas the first study did not cover.

1. Expressive tags with a cloned voice (applied, ignored, or read aloud?).
2. Do the latest TTS model's normalisation bugs (negative currency, "No.", fractions, "sq.ft.")
   also appear with a cloned voice? (shared front end or not)
3. Two voices created from the same reference: same identity (pitch)?
4. Undocumented params (pitch, loudness, speaker, model): rejected or silently ignored?

References are Sarvam stock voices generated earlier (results/_clone_refs), never a real person.
All created voices are deleted at the end.

Run:  uv run python -m vaanibench.cloning2
"""
from __future__ import annotations

import io
import wave
from datetime import datetime

import numpy as np

from . import metrics
from .analysis import analyze
from .cloning import ROOT, Study, _err_summary

TAG_CASES = [
    ("tag-happy", "en-IN", "<happy>We won the match, this is wonderful news!</happy>"),
    ("tag-laugh", "en-IN", "That was so funny [LAUGH] I cannot stop."),
    ("tag-whisper", "en-IN", "<whisper>Please keep this a secret between us.</whisper>"),
    ("tag-hi-sad", "hi-IN", "<sad>मुझे आज बहुत अकेलापन महसूस हो रहा है।</sad>"),
]
CONTROL = ("plain", "en-IN", "We won the match, this is wonderful news!")
NORM_CASES = [
    ("neg-rupee", "en-IN", "Your balance is -₹1,234.50 today.", "minus"),
    ("no-dot", "hi-IN", "बस No. 45 शाम को निकलेगी।", "नंबर"),
    ("fraction", "en-IN", "Use ½ cup of milk.", "half"),
    ("sqft-hi", "hi-IN", "फ्लैट 1200 sq.ft. का है।", "स्क्वायर"),
]


def f0(audio: bytes) -> float | None:
    try:
        return analyze(audio).f0_median_hz
    except Exception:
        return None


def main() -> None:
    out = ROOT / "results" / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-cloning2")
    st = Study(out, keep=False)
    import sys
    st.voices += [a for a in sys.argv[1:] if a.startswith("svc-")]
    try:
        refs = st.make_references()
        ref = refs["en"]
        r = st.create(ref, "vb2-a", "en-IN")
        if r.status_code not in (200, 201):
            st.log({"id": "create", "status": r.status_code, "deviation": True, "summary": _err_summary(r)}); return
        d = r.json().get("data", r.json()); vid = d.get("voice_id") or d.get("id"); st.voices.append(vid)
        st.log({"id": "create", "status": r.status_code, "summary": str(vid)})

        # 1. tags
        base = None
        for cid, lang, text in [CONTROL] + TAG_CASES:
            resp, audio, dt = st.gen({"voice_id": vid, "text": text, "language_code": lang})
            if resp.status_code != 200:
                st.log({"id": cid, "status": resp.status_code, "deviation": True, "summary": _err_summary(resp)}); continue
            (out / "audio" / f"{cid}.wav").write_bytes(audio)
            sc = st.score(text, audio, lang)
            a = analyze(audio)
            leak = metrics.spoken_tag_leak(text, sc.get("transcript", "") or "")
            row = {"id": cid, "status": 200, "text": text, "transcript": sc.get("transcript"), "cer": sc.get("cer"),
                   "f0": a.f0_median_hz, "rms_dbfs": a.rms_dbfs, "dur": a.duration_s, "voiced": a.voiced_ratio,
                   "tag_leaks": leak, "warnings": resp.json().get("warnings")}
            if cid == "plain":
                base = row
            else:
                row["vs_plain"] = {"dur": round(a.duration_s - base["dur"], 2) if base else None,
                                   "f0": round(a.f0_median_hz - base["f0"], 1) if base and a.f0_median_hz and base["f0"] else None,
                                   "rms": round(a.rms_dbfs - base["rms_dbfs"], 1) if base else None}
            row["deviation"] = bool(leak) or (sc.get("cer") or 0) > 0.3
            row["summary"] = f"CER {sc.get('cer')} | {str(sc.get('transcript'))[:90]} | vs plain {row.get('vs_plain')}"
            st.log(row)

        # 2. normalisation bugs on a cloned voice
        for cid, lang, text, must in NORM_CASES:
            resp, audio, _ = st.gen({"voice_id": vid, "text": text, "language_code": lang})
            if resp.status_code != 200:
                st.log({"id": cid, "status": resp.status_code, "deviation": True, "summary": _err_summary(resp)}); continue
            (out / "audio" / f"{cid}.wav").write_bytes(audio)
            sa = st.sv.stt(audio, lang).transcript
            d = st.sv.dictate(audio, lang); d = d.get("transcript") if isinstance(d, dict) else d
            st.log({"id": f"norm-{cid}", "status": 200, "text": text, "saaras": sa, "dictate": d,
                    "deviation": must.lower() not in (d or "").lower() and must.lower() not in (sa or "").lower(),
                    "summary": f"saaras: {sa} | dictate: {d}"})

        # 3. second voice from the same reference: identity
        r2 = st.create(ref, "vb2-b", "en-IN")
        if r2.status_code in (200, 201):
            d2 = r2.json().get("data", r2.json()); vid2 = d2.get("voice_id") or d2.get("id"); st.voices.append(vid2)
            text = "Good morning, your appointment is confirmed for Friday."
            f = {}
            for v in (vid, vid2):
                resp, audio, _ = st.gen({"voice_id": v, "text": text, "language_code": "en-IN"})
                f[v] = f0(audio) if resp.status_code == 200 else None
            src = f0(ref)
            vals = [x for x in f.values() if x]
            spread = round(max(vals) - min(vals), 1) if len(vals) == 2 else None
            st.log({"id": "same-ref-two-voices", "status": 200, "f0": f, "f0_source": src, "spread_hz": spread,
                    "deviation": spread is not None and spread > 15,
                    "summary": f"F0 voice A {f.get(vid)} / voice B {f.get(vid2)} / source {src}"})

        # 4. undocumented params: rejected or silently ignored?
        text = "This sentence checks an extra parameter."
        resp0, a0, _ = st.gen({"voice_id": vid, "text": text, "language_code": "en-IN"})
        f_base = f0(a0) if resp0.status_code == 200 else None
        for p, v in [("pitch", 0.6), ("loudness", 2.0), ("speaker", "anushka"), ("model", "bulbul:v2"), ("temperature", 0.1)]:
            resp, audio, _ = st.gen({"voice_id": vid, "text": text, "language_code": "en-IN", p: v})
            if resp.status_code == 200:
                ff = f0(audio)
                st.log({"id": f"param-{p}", "status": 200, "f0": ff, "f0_base": f_base,
                        "deviation": True, "summary": f"accepted silently (200); F0 {ff} vs base {f_base} — no error for an unsupported parameter"})
            else:
                st.log({"id": f"param-{p}", "status": resp.status_code, "deviation": False, "summary": _err_summary(resp)[:150]})
    finally:
        st.cleanup()
        st.report()


if __name__ == "__main__":
    main()
