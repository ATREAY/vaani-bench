"""Thin, instrumented wrappers around the Sarvam SDK: TTS (Bulbul), STT (Saaras), LLM (Sarvam 105B).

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
