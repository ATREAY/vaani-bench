"""Instant Voice Cloning (beta), round 3: documented behaviours rounds 1-2 did not check.

1. Cross-lingual output in the languages not yet tried (od, ml, pa, gu, kn, te, mr).
2. language_code omitted: is auto-detection right for each script (Marathi vs Hindi share Devanagari)?
3. enable_text_normalization true/false: digits, currency, dates.
4. Long text (~900 chars, documented max 1000) is split into sentence chunks server-side: is every
   sentence present in the audio?
5. Output codecs at non-default sample rates: does the container report the requested rate?

References are Sarvam stock voices (results/_clone_refs), never a real person. Voices are deleted.

Run:  uv run python -m vaanibench.cloning3
"""
from __future__ import annotations

import io
import subprocess
import sys
import tempfile
from datetime import datetime

from . import metrics
from .cloning import ROOT, Study, _err_summary

XLING = [
    ("od-IN", "ଆଜି ସନ୍ଧ୍ୟାରେ ଆମେ ବଜାରକୁ ଯିବା ଏବଂ ଫଳ କିଣିବା।"),
    ("ml-IN", "ഇന്ന് വൈകുന്നേരം ഞങ്ങൾ ചന്തയിൽ പോയി പഴങ്ങൾ വാങ്ങും."),
    ("pa-IN", "ਅੱਜ ਸ਼ਾਮ ਅਸੀਂ ਬਾਜ਼ਾਰ ਜਾਵਾਂਗੇ ਅਤੇ ਫਲ ਖਰੀਦਾਂਗੇ।"),
    ("gu-IN", "આજે સાંજે અમે બજારમાં જઈશું અને ફળ ખરીદીશું."),
    ("kn-IN", "ಇಂದು ಸಂಜೆ ನಾವು ಮಾರುಕಟ್ಟೆಗೆ ಹೋಗಿ ಹಣ್ಣುಗಳನ್ನು ಖರೀದಿಸುತ್ತೇವೆ."),
    ("te-IN", "ఈ రోజు సాయంత్రం మేము మార్కెట్‌కి వెళ్లి పండ్లు కొంటాము."),
    ("mr-IN", "आज संध्याकाळी आम्ही बाजारात जाऊ आणि फळे विकत घेऊ."),
]
NORM = [("en-IN", "Call 9840950950 before 15/08/2026 to pay ₹2,450."),
        ("hi-IN", "15/08/2026 से पहले 9840950950 पर कॉल करके ₹2,450 भरें।")]
LONG_HI = ("पहला वाक्य: आज सुबह बारिश हुई। दूसरा वाक्य: सड़कें गीली थीं। तीसरा वाक्य: बच्चे स्कूल देर से पहुँचे। "
           "चौथा वाक्य: दुकानें दस बजे खुलीं। पाँचवाँ वाक्य: दोपहर में धूप निकल आई। छठा वाक्य: लोग पार्क में टहलने गए। "
           "सातवाँ वाक्य: शाम को ठंडी हवा चली। आठवाँ वाक्य: बाज़ार में भीड़ बढ़ गई। नौवाँ वाक्य: रात को आसमान साफ़ था। "
           "दसवाँ वाक्य: सबने खाना खाया और सो गए।")
ORDINALS = ["पहला", "दूसरा", "तीसरा", "चौथा", "पाँचवाँ", "छठा", "सातवाँ", "आठवाँ", "नौवाँ", "दसवाँ"]
CODECS = [("flac", "16000"), ("mp3", "44100"), ("aac", "16000"), ("opus", "48000"), ("wav", "8000"), ("wav", "48000")]


def probe_rate(data: bytes, ext: str) -> str:
    with tempfile.NamedTemporaryFile(suffix="." + ext) as f:
        f.write(data); f.flush()
        p = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_name,sample_rate,channels",
                            "-show_entries", "format=duration", "-of", "compact", f.name], capture_output=True, text=True)
    return (p.stdout or p.stderr).strip().replace("\n", " | ")


def main() -> None:
    out = ROOT / "results" / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-cloning3")
    st = Study(out, keep=False)
    st.voices += [a for a in sys.argv[1:] if a.startswith("svc-")]
    try:
        refs = st.make_references()
        r = st.create(refs["en"], "vb3-a", "en-IN")
        if r.status_code not in (200, 201):
            st.log({"id": "create", "status": r.status_code, "deviation": True, "summary": _err_summary(r)}); return
        d = r.json().get("data", r.json()); vid = d.get("voice_id") or d.get("id"); st.voices.append(vid)
        st.log({"id": "create", "status": r.status_code, "summary": str(vid)})

        def say(cid, data, check_lang=None):
            resp, audio, _ = st.gen({"voice_id": vid, **data})
            if resp.status_code != 200:
                st.log({"id": cid, "status": resp.status_code, "deviation": True, "summary": _err_summary(resp)}); return None, None
            (out / "audio" / f"{cid}.wav").write_bytes(audio)
            return resp, audio

        # 1 + 2: cross-lingual, with and without language_code
        for lang, text in XLING:
            for mode in ("given", "omitted"):
                data = {"text": text} | ({"language_code": lang} if mode == "given" else {})
                resp, audio = say(f"x-{lang}-{mode}", data)
                if audio is None:
                    continue
                sc = st.score(text, audio, lang)
                dk = st.sv.dictate(audio, lang); dk = dk.get("transcript") if isinstance(dk, dict) else dk
                bad = (sc.get("cer") or 0) > 0.25 and sc.get("judge_equivalent") is False
                st.log({"id": f"x-{lang}-{mode}", "status": 200, "text": text, "transcript": sc.get("transcript"),
                        "dictate": dk, "cer": sc.get("cer"), "prism_p_same": sc.get("prism_p_same"),
                        "warnings": resp.json().get("warnings"), "deviation": bad,
                        "summary": f"CER {sc.get('cer')} | {str(sc.get('transcript'))[:80]}"})

        # 3: normalisation switch
        for lang, text in NORM:
            for flag in ("true", "false"):
                resp, audio = say(f"norm-{lang}-{flag}", {"text": text, "language_code": lang, "enable_text_normalization": flag})
                if audio is None:
                    continue
                dk = st.sv.dictate(audio, lang); dk = dk.get("transcript") if isinstance(dk, dict) else dk
                sc = st.score(text, audio, lang)
                st.log({"id": f"norm-{lang}-{flag}", "status": 200, "text": text, "transcript": sc.get("transcript"),
                        "dictate": dk,
                        "summary": f"{str(dk)[:120]}"})

        # 4: long text, chunked server-side
        resp, audio = say("long-hi-900", {"text": LONG_HI, "language_code": "hi-IN"})
        if audio is not None:
            from .clients import wav_duration
            dur = wav_duration(audio)
            # split into <=25 s pieces for the 30 s STT limit
            from .cloning import _cut
            heard = []
            t = 0.0
            while t < dur:
                piece = _cut(audio, t, min(dur, t + 25))
                heard.append(st.sv.stt(piece, "hi-IN").transcript or "")
                t += 25
            joined = " ".join(heard)
            missing = [o for o in ORDINALS if o.rstrip("ाँ")[:3] not in joined]
            st.log({"id": "long-hi-900", "status": 200, "chars": len(LONG_HI), "dur": round(dur, 2), "transcript": joined,
                    "missing_ordinals": missing, "deviation": bool(missing),
                    "summary": f"{len(LONG_HI)} chars → {dur:.1f}s; missing sentences: {missing or 'none'}"})

        # 5: codecs and sample rates
        for codec, rate in CODECS:
            resp, audio, _ = st.gen({"voice_id": vid, "text": "Testing the output format.", "language_code": "en-IN",
                                     "output_audio_codec": codec, "speech_sample_rate": rate})
            if resp.status_code != 200:
                st.log({"id": f"codec-{codec}-{rate}", "status": resp.status_code, "deviation": True, "summary": _err_summary(resp)}); continue
            (out / "audio" / f"codec.{rate}.{codec}").write_bytes(audio)
            info = probe_rate(audio, codec)
            st.log({"id": f"codec-{codec}-{rate}", "status": 200, "probe": info, "bytes": len(audio),
                    "deviation": f"sample_rate={rate}" not in info, "summary": info[:140]})
    finally:
        st.cleanup()
        st.report()
        print("chars used:", st.chars, "→", out)


if __name__ == "__main__":
    main()
