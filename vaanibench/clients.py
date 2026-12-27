"""Thin, instrumented wrappers around the Sarvam SDK: TTS (Bulbul), STT (Saaras, Dictate), judges (Prism,
Sarvam 105B) and Sarvam Translate.

Every call returns a result object with timing and the raw error (status + message) instead of
raising, because for a test harness the *failure* is data too.
"""

from __future__ import annotations

import base64
import io
import json
import time
import wave
from dataclasses import dataclass, field
from typing import Any

import httpx
from sarvamai import SarvamAI
from sarvamai.core.api_error import ApiError
from sarvamai.core.request_options import RequestOptions

from .config import Settings, get_settings

STREAM_URL = "https://api.sarvam.ai/text-to-speech/stream"
RETRY_STATUSES = {429, 503, 504}


@dataclass
class TTSResult:
    ok: bool
    status: int
    latency_s: float
    audio: bytes = b""
    codec: str = "wav"
    warnings: list[str] = field(default_factory=list)
    error: str = ""
    request_id: str = ""
    ttfb_s: float | None = None  # streaming only

    @property
    def duration_s(self) -> float | None:
        return wav_duration(self.audio) if self.codec == "wav" else None


@dataclass
class STTResult:
    ok: bool
    transcript: str = ""
    language_code: str = ""
    latency_s: float = 0.0
    error: str = ""


def wav_duration(data: bytes) -> float | None:
    try:
        with wave.open(io.BytesIO(data)) as w:
            return w.getnframes() / float(w.getframerate())
    except Exception:
        return None


def split_wav_at_pauses(data: bytes, max_s: float) -> list[bytes]:
    """Cut a WAV into pieces of at most `max_s` seconds, preferring the quietest point near each limit."""
    import numpy as np

    with wave.open(io.BytesIO(data)) as w:
        sr, width, ch = w.getframerate(), w.getsampwidth(), w.getnchannels()
        raw = w.readframes(w.getnframes())
    x = np.frombuffer(raw, dtype="<i2").reshape(-1, ch)[:, 0].astype(np.float32)
    hop = int(0.02 * sr)
    out, start = [], 0
    while start < len(x):
        limit = start + int(max_s * sr)
        if limit >= len(x):
            cut = len(x)
        else:
            lo = start + int(max_s * 0.6 * sr)  # search the last 40% of the window for a pause
            seg = x[lo:limit]
            frames = seg[: len(seg) // hop * hop].reshape(-1, hop)
            cut = lo + int(np.argmin((frames ** 2).mean(axis=1))) * hop + hop // 2
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
            w.writeframes(x[start:cut].astype("<i2").tobytes())
        out.append(buf.getvalue())
        start = cut
    return out


def _error_message(e: ApiError) -> str:
    body = e.body
    if isinstance(body, dict):
        err = body.get("error", body)
        if isinstance(err, dict):
            return str(err.get("message", err))
        return str(err)
    return str(body)


class Sarvam:
    def __init__(self, settings: Settings | None = None, max_retries: int = 3):
        self.s = settings or get_settings()
        self.client = SarvamAI(api_subscription_key=self.s.api_key, timeout=self.s.timeout_s)
        self.max_retries = max_retries
        self._opts = RequestOptions(max_retries=0)  # we do our own retry so we can log it

    # ---------------------------------------------------------------- TTS (REST)
    def tts(self, text: str, language_code: str, model: str | None = None, **params: Any) -> TTSResult:
        model = model or self.s.tts_model
        codec = params.get("output_audio_codec", "wav")
        for attempt in range(self.max_retries + 1):
            t0 = time.perf_counter()
            try:
                resp = self.client.text_to_speech.convert(
                    text=text, language_code=language_code, model=model,
                    request_options=self._opts, **params,
                )
                dt = time.perf_counter() - t0
                audio = base64.b64decode("".join(resp.audios))
                warnings = list(getattr(resp, "warnings", None) or [])
                return TTSResult(True, 200, dt, audio, codec, warnings,
                                 request_id=getattr(resp, "request_id", "") or "")
            except ApiError as e:
                dt = time.perf_counter() - t0
                status = e.status_code or 0
                if status in RETRY_STATUSES and attempt < self.max_retries:
                    time.sleep(2 ** attempt)
                    continue
                return TTSResult(False, status, dt, codec=codec, error=_error_message(e))
            except Exception as e:  # network / parse
                dt = time.perf_counter() - t0
                if attempt < self.max_retries:
                    time.sleep(2 ** attempt)
                    continue
                return TTSResult(False, 0, dt, codec=codec, error=f"{type(e).__name__}: {e}")
        raise AssertionError("unreachable")

    # ---------------------------------------------------------- TTS (HTTP stream)
    def tts_stream(self, text: str, language_code: str, model: str | None = None, **params: Any) -> TTSResult:
        """Streams raw audio; records time-to-first-byte. Uses httpx directly for precise timing."""
        model = model or self.s.tts_model
        body = {"text": text, "language_code": language_code, "model": model, **params}
        codec = params.get("output_audio_codec", "mp3")
        headers = {"api-subscription-key": self.s.api_key, "Content-Type": "application/json"}
        t0 = time.perf_counter()
        ttfb = None
        chunks: list[bytes] = []
        try:
            with httpx.stream("POST", STREAM_URL, json=body, headers=headers, timeout=self.s.timeout_s) as r:
                if r.status_code != 200:
                    raw = r.read().decode("utf-8", "replace")
                    try:
                        msg = json.loads(raw).get("error", {}).get("message", raw)
                    except Exception:
                        msg = raw
                    return TTSResult(False, r.status_code, time.perf_counter() - t0, codec=codec, error=msg)
                warn_hdr = r.headers.get("x-tts-warnings")
                for chunk in r.iter_bytes():
                    if ttfb is None and chunk:
                        ttfb = time.perf_counter() - t0
                    chunks.append(chunk)
        except Exception as e:
            return TTSResult(False, 0, time.perf_counter() - t0, codec=codec, error=f"{type(e).__name__}: {e}")
        warnings = []
        if warn_hdr:
            try:
                warnings = list(json.loads(warn_hdr))
            except Exception:
                warnings = [warn_hdr]
        return TTSResult(True, 200, time.perf_counter() - t0, b"".join(chunks), codec, warnings, ttfb_s=ttfb)

    # --------------------------------------------------------------- STT (Saaras)
    def stt(self, audio: bytes, language_code: str | None = None, codec: str = "wav",
            mode: str = "transcribe") -> STTResult:
        # Saaras REST accepts at most 30 s of audio: split longer WAVs at pauses and join the transcripts.
        if codec == "wav" and (wav_duration(audio) or 0) > 28:
            parts = [self.stt(seg, language_code, "wav", mode) for seg in split_wav_at_pauses(audio, 25.0)]
            bad = next((p for p in parts if not p.ok), None)
            if bad:
                return bad
            return STTResult(True, " ".join(p.transcript for p in parts), parts[0].language_code,
                             sum(p.latency_s for p in parts))
        t0 = time.perf_counter()
        kwargs: dict[str, Any] = {"model": self.s.stt_model, "mode": mode}
        if language_code:
            kwargs["language_code"] = language_code
        for attempt in range(self.max_retries + 1):
            try:
                resp = self.client.speech_to_text.transcribe(
                    file=(f"audio.{codec}", audio, f"audio/{codec}"), request_options=self._opts, **kwargs,
                )
                return STTResult(True, resp.transcript or "", resp.language_code or "",
                                 time.perf_counter() - t0)
            except ApiError as e:
                if (e.status_code or 0) in RETRY_STATUSES and attempt < self.max_retries:
                    time.sleep(2 ** attempt)
                    continue
                return STTResult(False, error=_error_message(e), latency_s=time.perf_counter() - t0)
            except Exception as e:
                return STTResult(False, error=f"{type(e).__name__}: {e}", latency_s=time.perf_counter() - t0)
        raise AssertionError("unreachable")

    # ------------------------------------------------------- LLM (Sarvam 105B)
    def chat(self, messages: list[dict], **params: Any) -> str:
        params.setdefault("reasoning_effort", "none")
        resp = self.client.chat.completions_v2(model=self.s.llm_model, messages=messages, **params)
        return resp.choices[0].message.content or ""

    def judge_equivalence(self, script: str, transcript: str, language_code: str) -> dict:
        """Ask Sarvam 105B whether a transcript says the same thing as the script.

        Character error rate punishes legitimate differences (digits vs. spoken numbers, English
        words written in Devanagari, punctuation). The judge separates those from real errors such
        as dropped, added or mispronounced words.
        """
        system = (
            "You verify text-to-speech output. You get the SCRIPT that was sent to a TTS engine and "
            "the TRANSCRIPT a speech recogniser produced from the audio. Decide whether the audio "
            "said the same words as the script.\n"
            "Treat these as EQUIVALENT (not errors): numbers written as digits vs. spoken in words "
            "(including Indian lakh/crore wording), dates/times/currency read out in words, "
            "abbreviations expanded (Dr. -> Doctor), punctuation and casing, English words written "
            "in an Indian script or vice versa (transliteration), romanised Indic text vs. native "
            "script, minor spelling variants.\n"
            "Treat these as ERRORS: missing words, extra words, wrong words, markup or tags read "
            "aloud (e.g. 'less than break', 'clap'), letters spelled out where a word was expected, "
            "wrong numbers.\n"
            'Reply with JSON only: {"equivalent": true|false, "issues": ["short description", ...]}'
        )
        user = f"Language: {language_code}\nSCRIPT: {script}\nTRANSCRIPT: {transcript}"
        try:
            raw = self.chat(
                [{"role": "system", "content": system}, {"role": "user", "content": user}],
                max_tokens=300, temperature=0, response_format={"type": "json_object"},
            )
            data = json.loads(raw[raw.find("{"): raw.rfind("}") + 1])
            return {"equivalent": bool(data.get("equivalent")), "issues": list(data.get("issues") or [])}
        except Exception as e:
            return {"equivalent": None, "issues": [f"judge failed: {type(e).__name__}: {e}"]}

    # ----------------------------------------------------- Dictate (second, independent listener)
    def dictate(self, audio: bytes, language_code: str) -> dict:
        """Verbatim transcript from Sarvam Dictate (no clean-up), used to double-check Saaras.

        Two different listeners agreeing that the audio says something else is much stronger evidence of a TTS
        problem than one ASR model's transcript; when they disagree, the error is more likely the listener's."""
        lang = {"od-IN": "or-IN"}.get(language_code, language_code)  # Dictate uses or-IN for Odia
        try:
            r = self.client.dictate.transcribe(file=("clip.wav", audio, "audio/wav"), language_code=lang,
                                               mode="verbatim", style={"preset": "none"})
            return {"transcript": r.transcript or r.text or "", "request_id": r.request_id}
        except ApiError as e:
            return {"transcript": None, "error": _error_message(e)[:200]}
        except Exception as e:
            return {"transcript": None, "error": f"{type(e).__name__}: {e}"[:200]}

    # ----------------------------------------------------- Sarvam Translate / Mayura
    def translate(self, text: str, source: str, target: str, model: str = "sarvam-translate:v1", **extra) -> dict:
        try:
            r = self.client.text.translate(input=text, source_language_code=source, target_language_code=target,
                                           model=model, **extra)
            return {"text": r.translated_text, "request_id": r.request_id}
        except ApiError as e:
            return {"text": None, "error": _error_message(e)[:200]}

    PRISM_THRESHOLD = 0.9  # chosen on 22 hand-labelled pairs (results/*-judges): 22/22 correct

    def verify(self, script: str, transcript: str, language_code: str, audio: bytes | None = None) -> dict:
        """Decide with Prism (calibrated probability); ask 105B to explain only when Prism says 'different'.

        With `audio`, a Prism "different" verdict is double-checked by a second listener (Sarvam Dictate):
        `second_listener_agrees` is True when Dictate also hears something different from the script."""
        p = self.judge_prism(script, transcript, language_code)
        out = {"prism_p_same": p.get("p_same"), "judge_issues": []}
        if p.get("p_same") is None:  # Prism unavailable: fall back to the LLM judge
            j = self.judge_equivalence(script, transcript, language_code)
            out.update(judge_equivalent=j["equivalent"], judge_issues=j["issues"], judge="sarvam-105b (fallback)")
            return out
        out["judge_equivalent"] = p["p_same"] >= self.PRISM_THRESHOLD
        out["judge"] = "sarvam-prism"
        if not out["judge_equivalent"]:
            out["judge_issues"] = self.judge_equivalence(script, transcript, language_code)["issues"]
            if audio is not None:
                d = self.dictate(audio, language_code)
                out["dictate_transcript"] = d.get("transcript")
                if d.get("transcript"):
                    p2 = self.judge_prism(script, d["transcript"], language_code).get("p_same")
                    out["dictate_p_same"] = p2
                    if p2 is not None:
                        out["second_listener_agrees"] = p2 < self.PRISM_THRESHOLD
                else:
                    out["dictate_error"] = d.get("error")
        return out

    # ----------------------------------------------------- Sarvam Prism (decisions)
    MEANING_Q = {
        "type": "noul",
        "instructions": (
            "Two English sentences: the original, and a version that went through translation into an Indian "
            "language and back. Would a person acting on the second do exactly what the first asks? Paraphrase and "
            "word choice don't matter. It is NOT the same if any fact changed: a number, dose, frequency, time, date, "
            "place, or a negation (e.g. 'does not go down' vs 'goes down')."),
        "criteria": {"true": "Same facts and instructions; only wording differs",
                     "false": "A fact, number, frequency, time or negation changed, or something is missing"},
    }

    def judge_prism_meaning(self, original_en: str, round_trip_en: str) -> dict:
        """Prism: do two English sentences carry the same facts? (for translate -> speak -> translate back)."""
        return self.judge_prism(original_en, round_trip_en, "en-IN", question=self.MEANING_Q,
                                state={"original": original_en, "after_round_trip": round_trip_en})

    def judge_prism(self, script: str, transcript: str, language_code: str, question: dict | None = None,
                    state: dict | None = None) -> dict:
        """Calibrated judge: Sarvam Prism returns P(transcript says the same thing as the script)."""
        state = state or {"language": language_code, "script_sent_to_tts": script, "transcript_of_audio": transcript}
        questions = {"same": question} if question else {
            "same": {
                "type": "noul",
                "instructions": (
                    "A text-to-speech engine read the script aloud and a speech recogniser transcribed the audio. "
                    "Did the audio say the same words as the script? Ignore differences that are only formatting: "
                    "digits vs. numbers spoken in words (incl. lakh/crore), dates/times/currency in words, expanded "
                    "abbreviations, punctuation, casing, transliteration between scripts. Count as NOT the same: "
                    "missing, extra or wrong words; markup or tags read aloud; a word spelled out letter by letter; "
                    "a wrong number, unit or quantity."),
                "criteria": {"true": "Same words; only formatting differs",
                             "false": "Words or meaning differ (missing, extra, wrong, markup spoken, spelled out)"},
            }
        }
        headers = {"api-subscription-key": self.s.api_key, "Content-Type": "application/json"}
        for attempt in range(self.max_retries + 1):
            try:
                r = httpx.post("https://api.sarvam.ai/v2/systemone", headers=headers, timeout=60,
                               json={"model": "sarvam-prism", "state": state, "questions": questions})
                if r.status_code in (429, 502, 503) and attempt < self.max_retries:
                    time.sleep(2 ** attempt)
                    continue
                if r.status_code != 200:
                    return {"p_same": None, "error": f"HTTP {r.status_code}: {r.text[:150]}"}
                j = r.json()
                return {"p_same": j["answers"]["same"]["noul"],
                        "input_tokens": j.get("usage", {}).get("input_tokens")}
            except Exception as e:
                if attempt < self.max_retries:
                    time.sleep(2 ** attempt)
                    continue
                return {"p_same": None, "error": f"{type(e).__name__}: {e}"}
        raise AssertionError("unreachable")
