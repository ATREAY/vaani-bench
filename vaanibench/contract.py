"""Contract tests: raw-HTTP probes of input handling, Unicode, audio formats and streaming.

Bypasses the SDK on purpose (so client-side validation can't hide server behaviour) and inspects
the returned audio with ffprobe to check it is what was asked for.

    uv run python -m vaanibench.contract              # all probes
    uv run python -m vaanibench.contract --only fmt   # probes whose id starts with "fmt"
"""

from __future__ import annotations

import argparse
import base64
import json
import subprocess
import tempfile
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx

from . import metrics
from .clients import Sarvam, wav_duration
from .config import ROOT

BASE = "https://api.sarvam.ai/text-to-speech"
EN = "aparna_en_companion"
HI = "ritu_hi_conversation"


@dataclass
class Probe:
    id: str
    body: dict[str, Any]
    expect: str  # human-readable expectation (documented or reasonable behaviour)
    expect_status: int | None = 200
    stream: bool = False
    stt: bool = False          # transcribe the audio and record CER
    check_format: dict[str, Any] = field(default_factory=dict)  # e.g. {"sample_rate": 8000, "codec": "mp3"}
    raw_body: str | None = None  # send this exact string as the body (for malformed JSON)


def _p(id_, text, lang="en-IN", speaker=EN, expect="200 with audio", status=200, **kw) -> Probe:
    body = {"text": text, "language_code": lang}
    if speaker is not None:
        body["speaker"] = speaker
    extra = {k: kw.pop(k) for k in list(kw) if k in ("stream", "stt", "check_format", "raw_body")}
    body.update(kw)
    return Probe(id_, body, expect, status, **extra)


def probes() -> list[Probe]:
    hi500 = ("नमस्ते दोस्तों आज हम एक नई कहानी सुनेंगे। " * 20)
    P: list[Probe] = [
        # ---- Unicode & text handling
        _p("uni-emoji-inline", "I love this song 😍🔥 so much!", stt=True, expect="emoji skipped, words spoken"),
        _p("uni-emoji-only", "😍🔥🎉", expect="400 (no speakable text), like whitespace-only", status=400),
        _p("uni-punct-only", "?!... —", expect="400 (no speakable text)", status=400),
        _p("uni-nukta-nfc", unicodedata.normalize("NFC", "ज़िंदगी में फ़ैसले ख़ुद लेने चाहिए।"), "hi-IN", HI, stt=True),
        _p("uni-nukta-nfd", unicodedata.normalize("NFD", "ज़िंदगी में फ़ैसले ख़ुद लेने चाहिए।"), "hi-IN", HI, stt=True,
           expect="same as NFC (canonically equivalent text)"),
        _p("uni-zwj-zwnj", "क्‍ष और क्‌ष दोनों सही हैं।", "hi-IN", HI, stt=True, expect="ZWJ/ZWNJ handled silently"),
        _p("uni-deva-digits", "मेरा पिन कोड ११०००१ है और फ़ोन ९८७६५४३२१० है।", "hi-IN", HI, stt=True,
           expect="Devanagari digits read as numbers"),
        _p("uni-bengali-digits", "আমার বয়স ২৫ বছর।", "bn-IN", "arnab_bn_conversation", stt=True),
        _p("uni-control-char", "Hello\u0000 world\u0007, how are you?", stt=True, expect="control chars ignored or 400"),
        _p("uni-newlines", "First paragraph ends here.\n\nSecond paragraph starts here.\tTabbed.", stt=True),
        _p("uni-html-entities", "Tom &amp; Jerry &lt;3 each other.", stt=True,
           expect="entities decoded or flagged; not read as 'amp'"),
        _p("uni-markdown", "**Important:** read the _whole_ document. # Heading", stt=True,
           expect="markdown symbols not spoken"),
        _p("uni-repeated-punct", "Wait!!!!!! What???? Really......", stt=True),
        _p("uni-long-token", "a" * 120 + " end.", expect="200 or clear error"),
        _p("uni-urdu-script", "آپ کیسے ہیں؟", "hi-IN", HI, stt=True, expect="Urdu script under hi-IN: 400 or read"),
        # ---- character-limit counting
        _p("len-hi-500cp", hi500[:500], "hi-IN", HI, expect="500 code points accepted"),
        _p("len-hi-501cp", hi500[:501], "hi-IN", HI, status=400, expect="501 code points rejected"),
        _p("len-emoji-utf16", "Hi " + "🙂" * 260, expect="263 code points (523 UTF-16 units): accepted if counting code points"),
        # ---- language-code mismatch / absence
        _p("lang-hi-text-en-code", "आज मौसम बहुत सुहाना है।", "en-IN", EN, stt=True, expect="spoken correctly or warning"),
        _p("lang-en-text-hi-code", "The weather is lovely today.", "hi-IN", HI, stt=True),
        _p("lang-ta-text-hi-code", "இன்று வானிலை நன்றாக உள்ளது.", "hi-IN", HI, stt=True),
        Probe("lang-missing", {"text": "आज मौसम बहुत सुहाना है।", "speaker": HI}, "documented as required → 400, or auto-detect",
              200, stt=True),
        # ---- validation edge cases
        _p("val-pace-zero", "Testing.", pace=0, status=400, expect="400 (range 0.5–2.0)"),
        _p("val-pace-neg", "Testing.", pace=-1, status=400),
        _p("val-sr-11025", "Testing.", speech_sample_rate=11025, status=400, expect="400 (unsupported rate)"),
        _p("val-codec-ogg", "Testing.", output_audio_codec="ogg", status=400),
        _p("val-bitrate-rest", "Testing.", output_audio_bitrate="64k", expect="ignored or 400 (stream-only param)"),
        _p("val-unknown-field", "Testing.", foo_bar=1, expect="ignored (or 400)"),
        _p("val-speaker-space", "Testing.", speaker=EN + " ", expect="400 or trimmed", status=None),
        _p("val-speaker-empty", "Testing.", speaker="", expect="400 or default voice", status=None),
        _p("val-text-number", 12345, expect="400 (text must be a string) or spoken", status=None),
        _p("val-text-null", None, status=400),
        _p("val-model-typo", "Testing.", model="bulbul:v4pro", status=400,
           expect="400 whose message lists the valid models"),
        Probe("val-bad-json", {}, "400 with a clear JSON error message", 400, raw_body='{"text": "hi",'),
        _p("val-enable-preproc", "Dr. Rao paid ₹500 on 5/1.", enable_preprocessing=True, stt=True,
           expect="docs: no effect on this model"),
    ]
    # ---- audio format correctness (REST)
    for sr in (8000, 16000, 22050, 24000, 32000, 44100, 48000):
        P.append(_p(f"fmt-wav-{sr}", "Format check.", speech_sample_rate=sr, output_audio_codec="wav",
                    check_format={"sample_rate": sr, "codec": "pcm"}))
    for codec, sr in (("mp3", 22050), ("aac", 24000), ("flac", 22050), ("opus", 24000), ("opus", 48000),
                      ("linear16", 16000), ("mulaw", 8000), ("alaw", 8000), ("mulaw", 22050)):
        P.append(_p(f"fmt-{codec}-{sr}", "Format check.", speech_sample_rate=sr, output_audio_codec=codec,
                    check_format={"sample_rate": sr, "codec": codec}))
    # ---- streaming
    for codec, sr in (("mp3", 22050), ("wav", 22050), ("linear16", 16000), ("opus", 24000), ("aac", 24000)):
        P.append(_p(f"stream-{codec}-{sr}", "Streaming format check, with a slightly longer sentence.",
                    speech_sample_rate=sr, output_audio_codec=codec, stream=True,
                    check_format={"sample_rate": sr, "codec": codec}))
    for br in ("32k", "192k", "999k"):
        P.append(_p(f"stream-bitrate-{br}", "Bitrate check for the streaming endpoint.", output_audio_codec="mp3",
                    output_audio_bitrate=br, stream=True, status=400 if br == "999k" else 200,
                    check_format={"codec": "mp3", "bitrate": br}))
    P.append(_p("stream-tags-warn", "<excited>Streaming [CLAP] with tags.", stream=True,
                expect="x-tts-warnings header present (like REST warnings)"))
    return P


# ------------------------------------------------------------------------- runner
def ffprobe(data: bytes, codec_hint: str, sr: int | None) -> dict:
    """Decode-check audio with ffprobe. Raw PCM / G.711 need format hints."""
    raw_fmt = {"linear16": ("s16le", sr), "mulaw": ("mulaw", sr), "alaw": ("alaw", sr)}.get(codec_hint)
    with tempfile.NamedTemporaryFile(suffix=".bin") as f:
        f.write(data)
        f.flush()
        cmd = ["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format"]
        if raw_fmt:
            cmd += ["-f", raw_fmt[0], "-ar", str(raw_fmt[1] or 22050), "-ch_layout", "mono"]
        cmd.append(f.name)
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        except Exception as e:
            return {"decodes": False, "error": str(e)}
    if out.returncode != 0:
        return {"decodes": False, "error": out.stderr.strip()[:200], "magic": data[:4].hex()}
    j = json.loads(out.stdout or "{}")
    s = (j.get("streams") or [{}])[0]
    fmt = j.get("format", {})
    return {"decodes": True, "codec_name": s.get("codec_name"), "sample_rate": int(s.get("sample_rate") or 0),
            "channels": s.get("channels"), "duration": float(fmt.get("duration") or s.get("duration") or 0) or None,
            "bit_rate": int(fmt.get("bit_rate") or s.get("bit_rate") or 0) or None,
            "container": fmt.get("format_name"), "magic": data[:4].hex()}


def run_probe(sv: Sarvam, p: Probe, audio_dir: Path) -> dict:
    model = sv.s.tts_model
    body = {"model": model, **p.body}
    headers = {"api-subscription-key": sv.s.api_key, "Content-Type": "application/json"}
    url = BASE + ("/stream" if p.stream else "")
    content = p.raw_body if p.raw_body is not None else json.dumps(body, ensure_ascii=False)
    row: dict[str, Any] = {"id": p.id, "expect": p.expect, "expected_status": p.expect_status,
                           "request": {k: v for k, v in p.body.items() if k != "text"},
                           "text": p.body.get("text") if p.raw_body is None else p.raw_body}
    t0 = time.perf_counter()
    try:
        r = httpx.post(url, content=content.encode("utf-8"), headers=headers, timeout=sv.s.timeout_s)
    except Exception as e:
        row.update(status=-1, error=f"{type(e).__name__}: {e}")
        return row
    row["latency_s"] = round(time.perf_counter() - t0, 3)
    row["status"] = r.status_code
    row["content_type"] = r.headers.get("content-type")
    redact = lambda s: s.replace(model, "<model>") if isinstance(s, str) else s
    if r.status_code != 200:
        try:
            j = r.json()
            row["error"] = redact(j.get("error", {}).get("message") if isinstance(j.get("error"), dict) else str(j))
            row["error_code"] = j.get("error", {}).get("code") if isinstance(j.get("error"), dict) else None
            row["error_schema_ok"] = isinstance(j.get("error"), dict) and "message" in j["error"]
        except Exception:
            row["error"] = redact(r.text[:300])
            row["error_schema_ok"] = False
        return row

    codec = p.body.get("output_audio_codec", "mp3" if p.stream else "wav")
    if p.stream:
        audio = r.content
        w = r.headers.get("x-tts-warnings")
        row["warnings"] = [redact(x) for x in (json.loads(w) if w else [])]
    else:
        j = r.json()
        audio = base64.b64decode("".join(j.get("audios") or []))
        row["warnings"] = [redact(str(x)) for x in (j.get("warnings") or [])]
    row["audio_bytes"] = len(audio)
    ext = {"linear16": "pcm", "mulaw": "ulaw", "alaw": "alaw"}.get(codec, codec)
    path = audio_dir / f"{p.id}.{ext}"
    path.write_bytes(audio)
    row["audio_path"] = str(path.relative_to(ROOT))

    sr_req = p.body.get("speech_sample_rate")
    info = ffprobe(audio, codec, sr_req)
    row["probe"] = info
    if p.check_format:
        problems = []
        if not info.get("decodes"):
            problems.append(f"does not decode as {codec}: {info.get('error', '')[:100]}")
        else:
            want_sr = p.check_format.get("sample_rate")
            if want_sr and codec not in ("linear16", "mulaw", "alaw", "opus") and info["sample_rate"] != want_sr:  # Opus always decodes at 48 kHz
                problems.append(f"sample rate {info['sample_rate']} ≠ requested {want_sr}")
            want_c = p.check_format.get("codec")
            name = (info.get("codec_name") or "") + " " + (info.get("container") or "")
            alias = {"pcm": "pcm", "wav": "pcm", "mp3": "mp3", "aac": "aac", "flac": "flac", "opus": "opus"}
            if want_c in alias and alias[want_c] not in name:
                problems.append(f"codec/container '{name.strip()}' ≠ requested {want_c}")
            if want_c == "wav" or (want_c == "pcm" and codec == "wav"):
                d_hdr, d_probe = wav_duration(audio), info.get("duration")
                if d_hdr is None:
                    problems.append("WAV header unreadable")
            br = p.check_format.get("bitrate")
            if br and info.get("bit_rate"):
                want = int(br[:-1]) * 1000
                if abs(info["bit_rate"] - want) / want > 0.25:
                    problems.append(f"bitrate {info['bit_rate'] // 1000}k ≠ requested {br}")
        row["format_problems"] = problems

    if p.stt and codec in ("wav", "mp3"):
        lang = p.body.get("language_code")
        st = sv.stt(audio, lang if lang in ("hi-IN", "en-IN", "bn-IN", "ta-IN") else None, codec=codec)
        if st.ok:
            ref = metrics.strip_tags(str(p.body.get("text", "")))
            row["transcript"] = st.transcript
            row["stt_language"] = st.language_code
            row["cer"] = round(metrics.cer(ref, st.transcript), 3)
    if codec == "wav":
        row["duration_s"] = wav_duration(audio)
    return row


def verdict(row: dict) -> str:
    if row.get("expected_status") is not None and row.get("status") != row["expected_status"]:
        return f"status {row.get('status')} (expected {row['expected_status']})"
    if row.get("format_problems"):
        return "; ".join(row["format_problems"])
    if row.get("status") not in (200, None) and row.get("error_schema_ok") is False:
        return "error body not in the standard {error:{message}} shape"
    return ""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", help="run probes whose id starts with this prefix")
    args = ap.parse_args()
    sv = Sarvam()
    ps = [p for p in probes() if not args.only or p.id.startswith(args.only)]
    run_dir = ROOT / "results" / f"{datetime.now():%Y%m%d-%H%M%S}-contract"
    audio_dir = run_dir / "audio"
    audio_dir.mkdir(parents=True)
    print(f"contract probes: {len(ps)}")
    with ThreadPoolExecutor(max_workers=3) as ex:  # stay under the stream concurrency limit
        rows = list(ex.map(lambda p: run_probe(sv, p, audio_dir), ps))
    for r in rows:
        r["verdict"] = verdict(r)
    (run_dir / "results.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")

    lines = ["# Contract probes\n", f"{len(rows)} raw-HTTP probes · {sum(1 for r in rows if r['verdict'])} deviations\n",
             "| Probe | Status | Expected | Verdict | Detail |", "|---|---:|---|---|---|"]
    for r in rows:
        detail = r.get("error") or (f"heard: {r['transcript'][:80]} (CER {r.get('cer')})" if r.get("transcript") else "")
        if r.get("probe") and r["probe"].get("decodes"):
            pr = r["probe"]
            detail = (detail + " · " if detail else "") + f"{pr.get('codec_name')}/{pr.get('container')} {pr.get('sample_rate')}Hz"
        if r.get("warnings"):
            detail += " · warnings: " + "; ".join(r["warnings"])[:120]
        lines.append(f"| {r['id']} | {r.get('status')} | {r['expect'][:60]} | {r['verdict'] or 'ok'} | "
                     f"{str(detail).replace('|', '/').replace(chr(10), ' ')[:180]} |")
    path = run_dir / "report.md"
    path.write_text("\n".join(lines) + "\n")
    print(f"→ {path.relative_to(ROOT)}")
    for r in rows:
        print(f"[{'DEV ' if r['verdict'] else ' ok '}] {r['id']:24} {r.get('status')}  {r['verdict']}")


if __name__ == "__main__":
    main()
