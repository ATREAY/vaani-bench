"""Instant Voice Cloning (beta) study: checks the documented contract and output quality.

The reference voices are Sarvam's own stock TTS voices (generated here), never a real person's voice.

    uv run python -m vaanibench.cloning            # full study (~2,500 characters of generation)
    uv run python -m vaanibench.cloning --keep     # keep the created voices instead of deleting them

What it checks
  * create / get / list / delete voices, and their documented errors (422 quality checks, 400 content type)
  * generation with a saved voice: same language, cross-lingual, code-mixed, numbers, auto-detect,
    romanised and Urdu input (documented 400) -- each scored with Saaras + Prism
  * speaker similarity: pitch of the clone vs. the source voice vs. a different voice
  * QC on/off latency, VAD trimming, min/max duration controls, sample-rate/codec defaults,
    the 1,000-character limit, and the documented 400s for invalid combinations
  * inline ref_audio (<= 15 s documented), HTTP streaming time to first audio
  * Sarvam's watermark detector on cloned vs. stock-TTS audio
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import time
import wave
from datetime import datetime
from pathlib import Path

import httpx
import numpy as np

from . import metrics
from .analysis import analyze
from .clients import Sarvam, wav_duration
from .config import ROOT, get_settings

API = "https://api.sarvam.ai"

# ~12 s neutral reads used as reference clips (generated with stock voices of the model under test)
REF_EN = ("Good morning, and welcome to the weekly community update. Today we will talk about the new library "
          "timings, the cleanliness drive in the market, and the cricket match planned for Sunday evening.")
REF_HI = ("नमस्ते, साप्ताहिक समाचार में आपका स्वागत है। आज हम नए पुस्तकालय के समय, बाज़ार में सफ़ाई अभियान, "
          "और रविवार शाम होने वाले क्रिकेट मैच के बारे में बात करेंगे।")

GEN = [  # (id, language_code or None, text)
    ("same-en", "en-IN", "The train to Chennai will leave from platform three in ten minutes. Please keep your tickets ready."),
    ("x-hi", "hi-IN", "चेन्नई जाने वाली ट्रेन दस मिनट में प्लेटफ़ॉर्म तीन से रवाना होगी। कृपया अपने टिकट तैयार रखें।"),
    ("x-ta", "ta-IN", "சென்னை செல்லும் ரயில் பத்து நிமிடங்களில் மூன்றாவது நடைமேடையில் இருந்து புறப்படும்."),
    ("x-bn", "bn-IN", "চেন্নাইগামী ট্রেন দশ মিনিটের মধ্যে তিন নম্বর প্ল্যাটফর্ম থেকে ছাড়বে।"),
    ("x-as", "as-IN", "চেন্নাইলৈ যোৱা ৰেলখন দহ মিনিটৰ ভিতৰত তিনি নম্বৰ প্লেটফৰ্মৰ পৰা যাত্ৰা আৰম্ভ কৰিব।"),
    ("mix-hinglish", "hi-IN", "आज की meeting में हम Q3 का budget review करेंगे, और फिर lunch break होगा।"),
    ("numbers-en", "en-IN", "Your OTP is 4 8 2 9 1 6, and the amount due is ₹1,24,500 by 15 March 2027."),
    ("auto-detect-hi", None, "मुझे कल सुबह दिल्ली जाना है, क्या आप टिकट बुक कर सकते हैं?"),
]

EXPECT_400 = [  # documented rejections on POST /voices/clone (with a valid voice_id unless noted)
    ("romanised-hindi", {"text": "Mujhe kal subah Delhi jaana hai, kya aap ticket book kar sakte hain?"}),
    ("urdu", {"text": "مجھے کل صبح دہلی جانا ہے۔"}),
    ("text-1001-chars", {"text": "a" * 1001, "language_code": "en-IN"}),
    ("pace+max_duration", {"text": "Hello there, how are you?", "language_code": "en-IN", "pace": "1.2", "max_audio_duration": "3"}),
    ("pace-2.5", {"text": "Hello there, how are you?", "language_code": "en-IN", "pace": "2.5"}),
    ("max<min-duration", {"text": "Hello there, how are you?", "language_code": "en-IN", "min_audio_duration": "5", "max_audio_duration": "2"}),
    ("opus@22050", {"text": "Hello there, how are you?", "language_code": "en-IN", "output_audio_codec": "opus", "speech_sample_rate": "22050"}),
    ("sample-rate-12345", {"text": "Hello there, how are you?", "language_code": "en-IN", "speech_sample_rate": "12345"}),
]


# ------------------------------------------------------------------ helpers
def _hdr(key: str) -> dict:
    return {"api-subscription-key": key}


def _body(r: httpx.Response):
    try:
        return r.json()
    except Exception:
        return r.text[:300]


def _err_summary(r: httpx.Response) -> str:
    b = _body(r)
    return json.dumps(b, ensure_ascii=False)[:300] if not isinstance(b, str) else b


def _has_request_id(b) -> bool:
    s = json.dumps(b) if not isinstance(b, str) else b
    return "request_id" in s


def _wav_info(data: bytes) -> dict:
    try:
        with wave.open(io.BytesIO(data)) as w:
            return {"sr": w.getframerate(), "dur": round(w.getnframes() / w.getframerate(), 3)}
    except Exception:
        return {}


def _cut(data: bytes, start_s: float, end_s: float) -> bytes:
    with wave.open(io.BytesIO(data)) as w:
        sr, ch = w.getframerate(), w.getnchannels()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").reshape(-1, ch)[:, 0]
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes(x[int(start_s * sr):int(end_s * sr)].tobytes())
    return buf.getvalue()


def _concat(a: bytes, b: bytes) -> bytes:
    xs, sr = [], None
    for d in (a, b):
        with wave.open(io.BytesIO(d)) as w:
            sr = w.getframerate()
            xs.append(np.frombuffer(w.readframes(w.getnframes()), dtype="<i2"))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes(np.concatenate(xs).tobytes())
    return buf.getvalue()


def _silence(seconds: float, sr: int = 22050) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((np.random.default_rng(0).normal(0, 3, int(seconds * sr))).astype("<i2").tobytes())
    return buf.getvalue()


# ------------------------------------------------------------------ study
class Study:
    def __init__(self, out: Path, keep: bool):
        self.s = get_settings()
        self.sv = Sarvam()
        self.key = self.s.api_key
        self.out = out
        self.keep = keep
        (out / "audio").mkdir(parents=True, exist_ok=True)
        self.rows: list[dict] = []
        self.chars = 0
        self.voices: list[str] = []

    def log(self, row: dict) -> None:
        row = json.loads(json.dumps(row, default=lambda o: float(o) if hasattr(o, "__float__") else str(o)))
        self.rows.append(row)
        with open(self.out / "results.jsonl", "a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        mark = "DEV " if row.get("deviation") else "ok  "
        print(f"[{mark}] {row['id']:<28} {row.get('status', ''):<4} {row.get('summary', '')[:110]}")

    # --- API wrappers
    create_429s = 0

    def create(self, wav: bytes, name: str, language: str, ctype: str = "audio/wav", **extra) -> httpx.Response:
        for attempt in range(6):  # voice creation is rate limited (~5/min, no Retry-After header)
            r = httpx.post(f"{API}/voices/create", headers=_hdr(self.key), timeout=120,
                           files={"file": (f"{name}.wav", wav, ctype)},
                           data={"name": name, "language": language, **extra})
            if r.status_code != 429:
                return r
            self.create_429s += 1
            time.sleep(int(r.headers.get("retry-after") or 20))
        return r

    def clone(self, data: dict, ref: bytes | None = None, stream: bool = False) -> httpx.Response:
        files = {"ref_audio": ("ref.wav", ref, "audio/wav")} if ref is not None else None
        url = f"{API}/voices/clone" + ("/stream" if stream else "")
        if not files:  # force multipart even without a file
            files = {k: (None, str(v)) for k, v in data.items()}
            return httpx.post(url, headers=_hdr(self.key), files=files, timeout=120)
        return httpx.post(url, headers=_hdr(self.key), files=files, data=data, timeout=120)

    def gen(self, data: dict, ref: bytes | None = None) -> tuple[httpx.Response, bytes, float]:
        t = time.perf_counter()
        r = self.clone(data, ref)
        dt = time.perf_counter() - t
        audio = b""
        if r.status_code == 200:
            b = r.json()
            audio = base64.b64decode(b.get("audio_b64") or b.get("audio") or "")
            self.chars += len(data.get("text", ""))
        return r, audio, dt

    def score(self, text: str, audio: bytes, lang: str) -> dict:
        st = self.sv.stt(audio, lang)
        if not st.ok:
            return {"stt_error": st.error[:150]}
        ref = metrics.strip_tags(text)
        out = {"transcript": st.transcript, "cer": round(metrics.cer(ref, st.transcript), 3)}
        if out["cer"] > 0.05:
            out.update(self.sv.verify(text, st.transcript, lang))
        return out

    # --- steps
    def make_references(self) -> dict:
        refs = {}
        cache = ROOT / "results" / "_clone_refs"
        cache.mkdir(parents=True, exist_ok=True)
        for tag, text, lang, spk in (("en", REF_EN, "en-IN", "shubh_en_narration"),
                                     ("hi", REF_HI, "hi-IN", "ritu_hi_conversation"),
                                     ("other", REF_EN, "en-IN", "simran_en_narration")):
            cached = cache / f"ref_{tag}.wav"
            if cached.exists():
                audio = cached.read_bytes()
            else:
                r = self.sv.tts(text, lang, speaker=spk)
                self.chars += len(text)
                if not r.ok:
                    raise SystemExit(f"could not make reference {tag}: {r.error}")
                audio = r.audio
                cached.write_bytes(audio)
            (self.out / "audio" / f"ref_{tag}.wav").write_bytes(audio)
            refs[tag] = audio
            st = analyze(audio)
            dur = wav_duration(audio)
            self.log({"id": f"reference-{tag}", "status": 200, "duration_s": round(dur, 2),
                      "f0_median_hz": st.f0_median_hz, "speaker": spk,
                      "summary": f"{dur:.1f}s stock voice, F0 {st.f0_median_hz:.0f} Hz"})
        return refs

    def step_create(self, refs: dict) -> str | None:
        voice_id = None
        for tag, lang in (("en", "en-IN"), ("hi", "hi-IN")):
            t = time.perf_counter()
            r = self.create(refs[tag], f"vaanibench-{tag}-{int(time.time())}", lang)
            dt = time.perf_counter() - t
            b = _body(r)
            row = {"id": f"create-{tag}", "status": r.status_code, "latency_s": round(dt, 2), "body": b}
            if r.status_code in (200, 201) and isinstance(b, dict):
                d = b.get("data", b)
                vid = d.get("voice_id")
                self.voices.append(vid)
                voice_id = voice_id or vid
                rt = d.get("reference_text") or ""
                src = REF_EN if tag == "en" else REF_HI
                row.update(voice_id_prefix=(vid or "")[:4], reference_text=rt,
                           reference_text_cer=round(metrics.cer(src, rt), 3) if rt else None)
                row["summary"] = f"{dt:.1f}s, auto-transcript CER {row['reference_text_cer']}, keys={sorted(d)}"
                row["deviation"] = not vid
            else:
                row["summary"], row["deviation"] = _err_summary(r), True
            self.log(row)
        return voice_id

    def step_create_errors(self, refs: dict) -> None:
        cases = [
            ("create-3s-clip", _cut(refs["en"], 0, 3.0), "audio/wav", 422, "duration"),
            ("create-8s-silence", _silence(8.0), "audio/wav", 422, "vocal_duration"),
            ("create-octet-stream", refs["en"], "application/octet-stream", 400, None),
        ]
        for cid, wav, ctype, want, check in cases:
            r = self.create(wav, f"vaanibench-bad-{int(time.time())}", "en-IN", ctype=ctype)
            b = _body(r)
            if r.status_code in (200, 201) and isinstance(b, dict):  # accepted by mistake: clean it up
                vid = b.get("data", b).get("voice_id")
                if vid:
                    self.voices.append(vid)
            s = json.dumps(b, ensure_ascii=False)
            dev = r.status_code != want or (check is not None and check not in s)
            self.log({"id": cid, "status": r.status_code, "expected": want, "body": b, "deviation": dev,
                      "summary": f"expected {want}{' + ' + check if check else ''}: {s[:160]}"})

    def step_library(self, voice_id: str) -> None:
        r = httpx.get(f"{API}/voices", headers=_hdr(self.key), timeout=60)
        b = _body(r)
        n = len((b.get("data") or {}).get("voices", [])) if isinstance(b, dict) else None
        self.log({"id": "list-voices", "status": r.status_code, "count": n,
                  "deviation": r.status_code != 200 or (n or 0) < len(self.voices),
                  "summary": f"{n} voices listed, {len(self.voices)} created"})
        r = httpx.get(f"{API}/voices/{voice_id}", headers=_hdr(self.key), timeout=60)
        b = _body(r)
        d = b.get("data", b) if isinstance(b, dict) else {}
        self.log({"id": "get-voice", "status": r.status_code, "keys": sorted(d) if isinstance(d, dict) else None,
                  "deviation": r.status_code != 200,
                  "summary": f"keys={sorted(d)[:14] if isinstance(d, dict) else d}"})
        r = httpx.get(f"{API}/voices", headers={"api-subscription-key": "sk_invalid_000"}, timeout=60)
        self.log({"id": "library-bad-key", "status": r.status_code, "expected": 401,
                  "deviation": r.status_code != 401, "summary": f"docs: 401 on voice library; got {_err_summary(r)[:120]}"})

    def step_generate(self, voice_id: str, refs: dict) -> None:
        src_f0 = analyze(refs["en"]).f0_median_hz
        other_f0 = analyze(refs["other"]).f0_median_hz
        for gid, lang, text in GEN:
            data = {"voice_id": voice_id, "text": text}
            if lang:
                data["language_code"] = lang
            r, audio, dt = self.gen(data)
            row = {"id": f"gen-{gid}", "status": r.status_code, "language_code": lang, "latency_s": round(dt, 2)}
            if r.status_code != 200:
                row.update(body=_body(r), deviation=True, summary=_err_summary(r))
                self.log(row); continue
            (self.out / "audio" / f"gen_{gid}.wav").write_bytes(audio)
            b = r.json()
            st = analyze(audio)
            real = wav_duration(audio)
            row.update(duration_s=round(real, 2), audio_duration_field=b.get("audio_duration"),
                       sr=_wav_info(audio).get("sr"), f0_median_hz=st.f0_median_hz,
                       has_request_id=bool(b.get("request_id")),
                       **self.score(text, audio, lang or "hi-IN"))
            f0 = st.f0_median_hz or 0
            row["closer_to_source_voice"] = abs(f0 - src_f0) < abs(f0 - other_f0)
            judged_bad = row.get("judge_equivalent") is False or (row.get("cer", 0) > 0.2 and row.get("judge_equivalent") is None)
            field_off = b.get("audio_duration") is not None and abs(b["audio_duration"] - real) > 0.1
            row["deviation"] = bool(judged_bad or field_off or not row["closer_to_source_voice"])
            p = row.get("prism_p_same")
            row["summary"] = (f"{dt:.2f}s, CER {row.get('cer')}{f', P(same) {p:.2f}' if p is not None else ''}, "
                              f"F0 {f0:.0f} (src {src_f0:.0f} / other {other_f0:.0f}), "
                              f"dur {real:.2f} vs field {b.get('audio_duration')}, sr {row['sr']} | {row.get('transcript', '')[:60]}")
            self.log(row)

    def step_expect_400(self, voice_id: str, refs: dict) -> None:
        for cid, extra in EXPECT_400:
            r = self.clone({"voice_id": voice_id, **extra})
            if r.status_code == 200:
                self.chars += len(extra.get("text", ""))
            b = _body(r)
            self.log({"id": f"reject-{cid}", "status": r.status_code, "expected": 400, "body": b,
                      "has_request_id": _has_request_id(b), "deviation": r.status_code != 400,
                      "summary": _err_summary(r)[:150] if r.status_code != 200 else "accepted (documented 400)"})
        # both voice_id and ref_audio / neither
        r = self.clone({"voice_id": voice_id, "text": "Hello there.", "language_code": "en-IN"}, ref=_cut(refs["en"], 0, 11))
        self.log({"id": "reject-voice_id+ref_audio", "status": r.status_code, "expected": 400, "deviation": r.status_code != 400,
                  "summary": _err_summary(r)[:150]})
        r = self.clone({"text": "Hello there.", "language_code": "en-IN"})
        self.log({"id": "reject-neither", "status": r.status_code, "expected": 400, "deviation": r.status_code != 400,
                  "summary": _err_summary(r)[:150]})
        r = self.clone({"voice_id": "svc-00000000-0000-0000-0000-000000000000", "text": "Hello there.", "language_code": "en-IN"})
        self.log({"id": "unknown-voice_id", "status": r.status_code, "expected": 404, "deviation": r.status_code not in (400, 404),
                  "summary": _err_summary(r)[:150]})

    def step_controls(self, voice_id: str) -> None:
        base = {"voice_id": voice_id, "language_code": "en-IN", "text": "Please keep your tickets ready."}
        variants = [
            ("default", {}),
            ("min-duration-6", {"min_audio_duration": "6"}),
            ("max-duration-1.2", {"max_audio_duration": "1.2"}),
            ("vad-off", {"enable_vad": "false"}),
            ("pace-0.6", {"pace": "0.6"}),
            ("pace-1.8", {"pace": "1.8"}),
            ("sr-16000", {"speech_sample_rate": "16000"}),
        ]
        durs = {}
        for cid, extra in variants:
            r, audio, dt = self.gen({**base, **extra})
            if r.status_code != 200:
                self.log({"id": f"ctl-{cid}", "status": r.status_code, "deviation": True, "summary": _err_summary(r)}); continue
            info = _wav_info(audio)
            durs[cid] = info.get("dur")
            (self.out / "audio" / f"ctl_{cid}.wav").write_bytes(audio)
            dev = False
            d0 = durs.get("default") or 0
            if cid == "default":
                dev = info.get("sr") != 22050
            elif cid == "min-duration-6":
                dev = (info.get("dur") or 0) < 5.95
            elif cid == "max-duration-1.2":
                dev = (info.get("dur") or 99) > 1.25
            elif cid == "vad-off":
                dev = (info.get("dur") or 0) < d0  # untrimmed should not be shorter
            elif cid == "pace-0.6":
                dev = (info.get("dur") or 0) < d0 * 1.3
            elif cid == "pace-1.8":
                dev = (info.get("dur") or 99) > d0 * 0.75
            elif cid == "sr-16000":
                dev = info.get("sr") != 16000
            self.log({"id": f"ctl-{cid}", "status": 200, "latency_s": round(dt, 2), **info, "deviation": dev,
                      "summary": f"dur {info.get('dur')} s (default {d0}), sr {info.get('sr')}, {dt:.2f}s"})

    def step_qc(self, voice_id: str) -> None:
        for cid, lang, text in (("single-script", "en-IN", "Your appointment is confirmed for Monday morning."),
                                ("code-mixed", "hi-IN", "आपका appointment Monday morning के लिए confirm हो गया है।")):
            lat = {}
            for qc in ("false", "true"):
                r, audio, dt = self.gen({"voice_id": voice_id, "language_code": lang, "text": text, "enable_qc": qc})
                lat[qc] = round(dt, 2) if r.status_code == 200 else f"status {r.status_code}"
            extra = (lat["true"] - lat["false"]) if all(isinstance(v, float) for v in lat.values()) else None
            self.log({"id": f"qc-{cid}", "status": 200, "latency": lat, "qc_extra_s": extra, "deviation": False,
                      "summary": f"QC off {lat['false']}s, on {lat['true']}s (docs: +0.5s single-script, several s code-mixed)"})

    def step_inline_and_stream(self, voice_id: str, refs: dict) -> None:
        text = "Please keep your tickets ready."
        r, audio, dt = self.gen({"text": text, "language_code": "en-IN"}, ref=_cut(refs["en"], 0, 11.5))
        self.log({"id": "inline-ref-11.5s", "status": r.status_code, "latency_s": round(dt, 2), "deviation": r.status_code != 200,
                  "summary": f"{dt:.2f}s" if r.status_code == 200 else _err_summary(r)})
        if r.status_code == 200:
            (self.out / "audio" / "inline_ref.wav").write_bytes(audio)
        long_ref = _concat(refs["en"], refs["en"])  # ~24 s, over the documented 15 s inline maximum
        r = self.clone({"text": text, "language_code": "en-IN"}, ref=long_ref)
        if r.status_code == 200:
            self.chars += len(text)
        self.log({"id": "inline-ref-over-15s", "status": r.status_code, "expected": 400,
                  "ref_s": round(wav_duration(long_ref), 1), "deviation": r.status_code != 400,
                  "summary": f"{wav_duration(long_ref):.1f}s ref: " + (_err_summary(r)[:140] if r.status_code != 200 else "accepted (documented 400)")})
        # HTTP streaming
        for codec in ("wav", "mp3"):
            data = {"voice_id": voice_id, "language_code": "en-IN", "output_audio_codec": codec,
                    "text": "Streaming lets playback start before the whole sentence has been generated. This is the second sentence."}
            t = time.perf_counter(); ttfb = None; total = b""
            with httpx.stream("POST", f"{API}/voices/clone/stream", headers=_hdr(self.key), timeout=120,
                              files={k: (None, v) for k, v in data.items()}) as s:
                status = s.status_code
                for chunk in s.iter_bytes():
                    if ttfb is None and chunk:
                        ttfb = time.perf_counter() - t
                    total += chunk
            dt = time.perf_counter() - t
            if status == 200:
                self.chars += len(data["text"])
                (self.out / "audio" / f"stream.{codec}").write_bytes(total)
            self.log({"id": f"stream-{codec}", "status": status, "ttfb_s": round(ttfb or 0, 2), "total_s": round(dt, 2),
                      "bytes": len(total), "deviation": status != 200,
                      "summary": f"TTFB {ttfb or 0:.2f}s, total {dt:.2f}s, {len(total)} bytes"
                      if status == 200 else total[:150].decode("utf-8", "ignore")})

    def step_watermark(self) -> None:
        for f in ("gen_same-en.wav", "gen_x-hi.wav", "ref_en.wav"):
            p = self.out / "audio" / f
            if not p.exists():
                continue
            r = httpx.post(f"{API}/voices/watermark/detect", headers=_hdr(self.key), timeout=60,
                           files={"file": (f, p.read_bytes(), "audio/wav")})
            if r.status_code == 404:  # fall back to the SDK, which knows the path
                from sarvamai import SarvamAI
                try:
                    d = SarvamAI(api_subscription_key=self.key).voice_cloning.detect_watermark(file=open(p, "rb")).data
                    verdict, secs, status = d.verdict, d.analysed_seconds, 200
                except Exception as e:
                    verdict, secs, status = str(e)[:80], None, getattr(e, "status_code", 0)
            else:
                b = _body(r)
                d = (b.get("data") or {}) if isinstance(b, dict) else {}
                verdict, secs, status = d.get("verdict", b), d.get("analysed_seconds"), r.status_code
            kind = "stock TTS" if f.startswith("ref") else "cloned"
            self.log({"id": f"watermark-{f.split('.')[0]}", "status": status, "kind": kind, "verdict": verdict,
                      "deviation": False, "summary": f"{kind}: {verdict} ({secs}s analysed)"})

    def cleanup(self) -> None:
        if self.keep:
            print("keeping voices:", self.voices); return
        for vid in self.voices:
            r = httpx.delete(f"{API}/voices/delete/{vid}", headers=_hdr(self.key), timeout=60)
            self.log({"id": "delete-voice", "status": r.status_code, "deviation": r.status_code not in (200, 204),
                      "summary": _err_summary(r)[:120] if r.status_code not in (200, 204) else "deleted"})
        if self.voices:
            vid = self.voices[0]
            r = httpx.get(f"{API}/voices/{vid}", headers=_hdr(self.key), timeout=60)
            self.log({"id": "get-deleted-voice", "status": r.status_code, "expected": 404, "deviation": r.status_code != 404,
                      "summary": _err_summary(r)[:120]})
            r = httpx.delete(f"{API}/voices/delete/{vid}", headers=_hdr(self.key), timeout=60)
            self.log({"id": "delete-again", "status": r.status_code, "expected": 404, "deviation": r.status_code != 404,
                      "summary": _err_summary(r)[:120]})
            r = self.clone({"voice_id": vid, "text": "Hello.", "language_code": "en-IN"})
            self.log({"id": "generate-with-deleted-voice", "status": r.status_code, "expected": 404,
                      "deviation": r.status_code not in (400, 404), "summary": _err_summary(r)[:120]})

    def report(self) -> None:
        devs = [r for r in self.rows if r.get("deviation")]
        lines = [f"# Instant Voice Cloning (beta) study — {self.out.name}", "",
                 f"{len(self.rows)} checks, {len(devs)} deviations, ~{self.chars} characters generated "
                 "(references are stock TTS voices, not real people).", "",
                 "| Check | Status | Deviation | Summary |", "|---|---|---|---|"]
        for r in self.rows:
            lines.append(f"| {r['id']} | {r.get('status', '')} | {'**yes**' if r.get('deviation') else ''} | "
                         f"{str(r.get('summary', '')).replace('|', '/')[:220]} |")
        (self.out / "report.md").write_text("\n".join(lines) + "\n")
        print(f"\n{len(devs)} deviations, ~{self.chars} chars → {self.out / 'report.md'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--cleanup", nargs="*", default=[], help="extra voice IDs to delete at the end")
    a = ap.parse_args()
    out = ROOT / "results" / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-cloning")
    st = Study(out, a.keep)
    st.voices += a.cleanup
    try:
        refs = st.make_references()
        vid = st.step_create(refs)
        st.step_create_errors(refs)
        if vid:
            st.step_library(vid)
            st.step_generate(vid, refs)
            st.step_expect_400(vid, refs)
            st.step_controls(vid)
            st.step_qc(vid)
            st.step_inline_and_stream(vid, refs)
            st.step_watermark()
    finally:
        st.cleanup()
        st.rows.append({"id": "create-rate-limit", "status": 429 if st.create_429s else "", "deviation": bool(st.create_429s),
                        "summary": f"{st.create_429s} create calls got 429 (no Retry-After header, body {{'detail': ...}})"})
        st.report()


if __name__ == "__main__":
    main()
