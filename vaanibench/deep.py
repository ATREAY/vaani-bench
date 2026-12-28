"""Deeper behavioural studies of the model under test.

    uv run python -m vaanibench.deep bandwidth   # is high-sample-rate output genuinely wide-band?
    uv run python -m vaanibench.deep realtime    # does streaming deliver audio faster than playback?
    uv run python -m vaanibench.deep questions   # do questions get rising intonation?
    uv run python -m vaanibench.deep short       # very short inputs: letters, digits, acronyms
    uv run python -m vaanibench.deep pacetags    # do sound tags / emotions survive extreme pace?
    uv run python -m vaanibench.deep all
"""

from __future__ import annotations

import argparse
import io
import json
import time
import wave
from datetime import datetime
from pathlib import Path

import httpx
import numpy as np

from . import metrics
from .analysis import _f0_frame, analyze, load_wav
from .clients import STREAM_URL, Sarvam
from .config import ROOT

EN, HI = "aparna_en_companion", "ritu_hi_conversation"


def _run_dir(name: str) -> Path:
    d = ROOT / "results" / f"{datetime.now():%Y%m%d-%H%M%S}-{name}"
    (d / "audio").mkdir(parents=True)
    return d


def _save(run_dir: Path, rows: list[dict], lines: list[str]) -> Path:
    default = lambda o: o.item() if hasattr(o, "item") else str(o)
    (run_dir / "results.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False, default=default) for r in rows) + "\n")
    p = run_dir / "report.md"
    p.write_text("\n".join(lines) + "\n")
    print(f"→ {p.relative_to(ROOT)}", flush=True)
    return p


def _red(sv: Sarvam, s: str) -> str:
    return s.replace(sv.s.tts_model, "<model>") if s else s


# ------------------------------------------------------------------- bandwidth
def spectrum_stats(x: np.ndarray, sr: int) -> dict:
    """Effective bandwidth: frequency below which 99% / 99.9% of energy lies, plus energy above key cut-offs."""
    n = 1 << int(np.ceil(np.log2(min(len(x), sr * 4))))
    seg = x[:n] if len(x) >= n else np.pad(x, (0, n - len(x)))
    # average power spectrum over 50%-overlapping Hann windows
    win, hop = 4096, 2048
    frames = [x[i:i + win] * np.hanning(win) for i in range(0, max(1, len(x) - win), hop)]
    if not frames:
        frames = [np.pad(x, (0, win - len(x))) * np.hanning(win)]
    p = np.mean([np.abs(np.fft.rfft(f)) ** 2 for f in frames], axis=0)
    freqs = np.fft.rfftfreq(win, 1 / sr)
    c = np.cumsum(p) / p.sum()
    out = {"rolloff99_hz": float(freqs[np.searchsorted(c, 0.99)]),
           "rolloff999_hz": float(freqs[np.searchsorted(c, 0.999)])}
    for cut in (4000, 8000, 11025, 12000, 16000, 20000):
        if cut < sr / 2:
            out[f"db_above_{cut}"] = float(10 * np.log10(p[freqs >= cut].sum() / p.sum() + 1e-12))
    # highest frequency with energy within 60 dB of the peak band (detects brick-wall low-pass)
    pdb = 10 * np.log10(p / p.max() + 1e-15)
    above = np.flatnonzero(pdb > -60)
    out["max_freq_within_60db_hz"] = float(freqs[above[-1]]) if len(above) else 0.0
    return out


def exp_bandwidth(sv: Sarvam) -> Path:
    run_dir = _run_dir("bandwidth")
    text = "She sells seashells by the seashore, and the shells she sells are surely seashells."
    rows, lines = [], ["# Effective audio bandwidth per requested sample rate\n",
                       "A file at sample rate *sr* can hold frequencies up to sr/2. If high-rate output carries no "
                       "energy above ~11–12 kHz, it was generated at a lower rate and upsampled (more bytes, no "
                       "extra quality). Sibilant-heavy text ('s', 'sh') is used because it has the most high-frequency energy.\n",
                       "| Requested sr | Nyquist (Hz) | 99% energy below (Hz) | 99.9% below (Hz) | Highest freq within 60 dB of peak (Hz) | Energy above 12 kHz (dB) | Verdict |",
                       "|---:|---:|---:|---:|---:|---:|---|"]
    for sr in (8000, 16000, 22050, 24000, 32000, 44100, 48000):
        r = sv.tts(text, "en-IN", speaker=EN, speech_sample_rate=sr)
        row = {"sr": sr, "status": r.status, "error": _red(sv, r.error)}
        if r.ok:
            x, got_sr = load_wav(r.audio)
            (run_dir / "audio" / f"sr{sr}.wav").write_bytes(r.audio)
            s = spectrum_stats(x, got_sr)
            row.update(got_sr=got_sr, **s)
            mx = s["max_freq_within_60db_hz"]
            verdict = ("full band" if mx > 0.8 * sr / 2 else
                       f"band-limited to ~{mx / 1000:.1f} kHz (upsampled?)")
            lines.append(f"| {sr} | {sr // 2} | {s['rolloff99_hz']:.0f} | {s['rolloff999_hz']:.0f} | {mx:.0f} | "
                         f"{s.get('db_above_12000', float('nan')):.1f} | {verdict} |")
        rows.append(row)
    return _save(run_dir, rows, lines)


# -------------------------------------------------------------------- realtime
def exp_realtime(sv: Sarvam) -> Path:
    """Track when each streamed byte arrives vs. when it would be played (linear16 → exact audio clock)."""
    run_dir = _run_dir("realtime")
    texts = [("en-IN", EN, "short", "Hello! How can I help you today?"),
             ("en-IN", EN, "long", ("Thank you for calling. I can help you check your balance, block a lost card, "
                                    "update your address, or talk to a specialist about a loan. Before we start, "
                                    "please keep your registered mobile number handy, because I will send a "
                                    "one-time password to verify your identity. If you want to hear these options "
                                    "again at any time, just say repeat, and I will go over them one more time.")),
             ("hi-IN", HI, "long", ("कॉल करने के लिए धन्यवाद। मैं आपका बैलेंस बताने, खोया हुआ कार्ड ब्लॉक करने, पता बदलने "
                                    "या लोन के बारे में किसी विशेषज्ञ से बात कराने में आपकी मदद कर सकती हूँ। शुरू करने से "
                                    "पहले कृपया अपना रजिस्टर्ड मोबाइल नंबर तैयार रखें, क्योंकि पहचान की पुष्टि के लिए मैं एक "
                                    "वन टाइम पासवर्ड भेजूँगी।"))]
    sr = 16000
    rows = []
    lines = ["# Is streaming faster than real time?\n",
             f"HTTP stream with raw linear16 PCM at {sr} Hz, so every byte maps to an exact playback time "
             "(2 bytes = 1 sample). For each arriving chunk: wall-clock arrival vs. how much audio has been received. "
             "If received audio ever falls behind the playback clock (started at first byte), a player would stall. "
             "*Min buffer* = the head start a player needs to never stall.\n",
             "| Case | Chars | TTFB (s) | Total time (s) | Audio length (s) | Real-time factor | Chunks | Largest gap between chunks (s) | Min buffer to never stall (s) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for lang, spk, label, text in texts:
        body = {"text": text, "language_code": lang, "model": sv.s.tts_model, "speaker": spk,
                "output_audio_codec": "linear16", "speech_sample_rate": sr}
        hdr = {"api-subscription-key": sv.s.api_key, "Content-Type": "application/json"}
        arrivals, t0 = [], time.perf_counter()
        status, err = 0, ""
        try:
            with httpx.stream("POST", STREAM_URL, json=body, headers=hdr, timeout=90) as r:
                status = r.status_code
                if status != 200:
                    err = r.read().decode("utf-8", "replace")[:200]
                else:
                    total = 0
                    for chunk in r.iter_bytes():
                        if chunk:
                            total += len(chunk)
                            arrivals.append((time.perf_counter() - t0, total))
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
        row = {"case": f"{lang}-{label}", "chars": len(text), "status": status, "error": _red(sv, err)}
        if arrivals:
            t_first = arrivals[0][0]
            audio_s = arrivals[-1][1] / (2 * sr)
            # deficit: playback position (wall - t_first) minus audio received, just before each chunk arrives
            deficits, prev_bytes, gaps, prev_t = [], 0, [], t_first
            for t, b in arrivals:
                deficits.append((t - t_first) - prev_bytes / (2 * sr))
                gaps.append(t - prev_t)
                prev_bytes, prev_t = b, t
            need = max(0.0, max(deficits))
            row.update(ttfb_s=round(t_first, 3), total_s=round(arrivals[-1][0], 3), audio_s=round(audio_s, 3),
                       chunks=len(arrivals), max_gap_s=round(max(gaps), 3), min_buffer_s=round(need, 3),
                       rtf=round(arrivals[-1][0] / audio_s, 3) if audio_s else None,
                       curve=[(round(t, 3), round(b / (2 * sr), 3)) for t, b in arrivals[:: max(1, len(arrivals) // 40)]])
            lines.append(f"| {row['case']} | {len(text)} | {row['ttfb_s']} | {row['total_s']} | {row['audio_s']} | "
                         f"{row['rtf']} | {row['chunks']} | {row['max_gap_s']} | {row['min_buffer_s']} |")
        else:
            lines.append(f"| {row['case']} | {len(text)} | – | – | – | – | – | – | {status} {row['error'][:60]} |")
        rows.append(row)
        time.sleep(1)
    lines.append("\nReal-time factor = total generation time ÷ audio length (below 1 = faster than playback).")
    return _save(run_dir, rows, lines)


# ------------------------------------------------------------------- questions
QUESTION_PAIRS = [
    ("en-IN", EN, "You are coming to the party tonight.", "You are coming to the party tonight?"),
    ("en-IN", "shubh_en_narration", "The train has already left.", "The train has already left?"),
    ("hi-IN", HI, "तुम आज रात पार्टी में आ रहे हो।", "तुम आज रात पार्टी में आ रहे हो?"),
    ("hi-IN", "ratan_hi_documentary", "ट्रेन जा चुकी है।", "ट्रेन जा चुकी है?"),
    ("ta-IN", "gokul_ta_narration", "நீ இன்று இரவு விருந்துக்கு வருகிறாய்.", "நீ இன்று இரவு விருந்துக்கு வருகிறாயா?"),
    ("bn-IN", "arnab_bn_conversation", "তুমি আজ রাতে পার্টিতে আসছ।", "তুমি আজ রাতে পার্টিতে আসছ?"),
]


def final_pitch_slope(audio: bytes, tail_s: float = 0.6) -> dict:
    """Pitch in the last voiced `tail_s` seconds vs. the sentence median: a question should rise at the end."""
    x, sr = load_wav(audio)
    win, hop = int(0.04 * sr), int(0.01 * sr)
    f0 = []
    for i in range(0, len(x) - win, hop):
        fr = x[i:i + win]
        if np.sqrt((fr ** 2).mean()) > 10 ** (-40 / 20):
            f0.append((i / sr, _f0_frame(fr, sr)))
    voiced = [(t, f) for t, f in f0 if f]
    if len(voiced) < 10:
        return {}
    t_end = voiced[-1][0]
    tail = [f for t, f in voiced if t >= t_end - tail_s]
    body = [f for t, f in voiced if t < t_end - tail_s]
    med = float(np.median(body or tail))
    return {"median_hz": round(med, 1), "tail_hz": round(float(np.median(tail)), 1),
            "tail_vs_median_pct": round(100 * (np.median(tail) - med) / med, 1),
            "tail_max_hz": round(float(np.max(tail)), 1)}


def exp_questions(sv: Sarvam, repeats: int = 2) -> Path:
    run_dir = _run_dir("questions")
    rows = []
    lines = ["# Do questions get rising intonation?\n",
             "Identical sentences with '.' vs '?', same voice. Measured: median pitch of the last 0.6 s of voiced "
             "speech relative to the rest of the sentence (yes/no questions normally rise at the end). "
             f"Each version generated {repeats}× and averaged.\n",
             "| Lang | Voice | Statement: end vs body | Question: end vs body | Difference (pts) | Verdict |",
             "|---|---|---:|---:|---:|---|"]
    for i, (lang, spk, stmt, q) in enumerate(QUESTION_PAIRS):
        res = {}
        for label, text in (("statement", stmt), ("question", q)):
            vals = []
            for k in range(repeats):
                r = sv.tts(text, lang, speaker=spk)
                if r.ok:
                    (run_dir / "audio" / f"{i}_{lang}_{label}_{k}.wav").write_bytes(r.audio)
                    s = final_pitch_slope(r.audio)
                    rows.append({"pair": i, "lang": lang, "speaker": spk, "kind": label, "run": k, **s})
                    if s:
                        vals.append(s["tail_vs_median_pct"])
            res[label] = float(np.mean(vals)) if vals else None
        if res["statement"] is not None and res["question"] is not None:
            d = res["question"] - res["statement"]
            verdict = "✅ question rises" if d > 8 else ("≈ no difference" if abs(d) <= 8 else "⚠️ question falls")
            lines.append(f"| {lang} | `{spk}` | {res['statement']:+.1f}% | {res['question']:+.1f}% | {d:+.1f} | {verdict} |")
    return _save(run_dir, rows, lines)


# ----------------------------------------------------------------------- short
SHORT = [("en-IN", EN, t) for t in ["a", "I", "5", "OK", "Hi", "No.", "Yes!", "Hmm...", "NASA", "N.A.S.A.", "UPI", "Mr.", "100%", "₹"]] + \
        [("hi-IN", HI, t) for t in ["हाँ", "नहीं", "५", "क", "जी", "अच्छा?"]]


def exp_short(sv: Sarvam) -> Path:
    run_dir = _run_dir("short")
    rows = []
    lines = ["# Very short inputs\n", "| Lang | Text | Status | Duration (s) | Lead silence (s) | Trail silence (s) | Heard | Warnings / error |",
             "|---|---|---:|---:|---:|---:|---|---|"]
    for i, (lang, spk, text) in enumerate(SHORT):
        r = sv.tts(text, lang, speaker=spk)
        row = {"lang": lang, "text": text, "status": r.status, "error": _red(sv, r.error),
               "warnings": [_red(sv, str(w)) for w in r.warnings]}
        if r.ok:
            (run_dir / "audio" / f"{i:02d}_{lang}.wav").write_bytes(r.audio)
            a = analyze(r.audio)
            row.update(duration_s=round(a.duration_s, 2), lead=round(a.lead_silence_s, 2), trail=round(a.trail_silence_s, 2))
            s = sv.stt(r.audio, lang)
            row["heard"] = s.transcript if s.ok else f"(stt: {s.error[:40]})"
        rows.append(row)
        lines.append(f"| {lang} | `{text}` | {row['status']} | {row.get('duration_s', '–')} | {row.get('lead', '–')} | "
                     f"{row.get('trail', '–')} | {row.get('heard', '')[:50]} | {('; '.join(row['warnings']) or row['error'])[:80]} |")
    return _save(run_dir, rows, lines)


# -------------------------------------------------------------------- pacetags
def exp_pacetags(sv: Sarvam) -> Path:
    run_dir = _run_dir("pacetags")
    base = "That was the funniest thing I have heard all week."
    variants = [("plain", base), ("laugh", "That was the funniest thing [LAUGH] I have heard all week."),
                ("whisper", "<whisper>" + base), ("shout", "<shout>" + base)]
    rows = []
    lines = ["# Expressive tags at extreme pace\n",
             "Does a sound tag still add its sound (and an emotion still change pitch/voicing) at pace 0.5 and 2.0? "
             "'Tag effect' = this variant minus the plain sentence at the same pace.\n",
             "| Pace | Variant | Duration (s) | Tag effect on duration (s) | Pitch (Hz) | Voiced ratio | CER | Warnings |",
             "|---:|---|---:|---:|---:|---:|---:|---|"]
    for pace in (0.5, 1.0, 2.0):
        plain_dur = None
        for name, text in variants:
            r = sv.tts(text, "en-IN", speaker=EN, pace=pace)
            row = {"pace": pace, "variant": name, "status": r.status, "error": _red(sv, r.error),
                   "warnings": [_red(sv, str(w)) for w in r.warnings]}
            if r.ok:
                (run_dir / "audio" / f"pace{pace}_{name}.wav").write_bytes(r.audio)
                a = analyze(r.audio)
                row.update(duration_s=round(a.duration_s, 2), f0=a.f0_median_hz, voiced=round(a.voiced_ratio, 2))
                if name == "plain":
                    plain_dur = a.duration_s
                s = sv.stt(r.audio, "en-IN")
                if s.ok:
                    row["cer"] = round(metrics.cer(metrics.strip_tags(text), s.transcript), 3)
                    row["heard"] = s.transcript
            rows.append(row)
            eff = f"{row['duration_s'] - plain_dur:+.2f}" if plain_dur and name != "plain" and row.get("duration_s") else "–"
            lines.append(f"| {pace} | {name} | {row.get('duration_s', '–')} | {eff} | {row.get('f0') and round(row['f0'])} | "
                         f"{row.get('voiced', '–')} | {row.get('cer', '–')} | {('; '.join(row['warnings']) or row['error'])[:60]} |")
    return _save(run_dir, rows, lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("study", choices=["bandwidth", "realtime", "questions", "short", "pacetags", "all"])
    a = ap.parse_args()
    sv = Sarvam()
    studies = {"bandwidth": exp_bandwidth, "realtime": exp_realtime, "questions": exp_questions,
               "short": exp_short, "pacetags": exp_pacetags}
    for name in (studies if a.study == "all" else [a.study]):
        studies[name](sv)


if __name__ == "__main__":
    main()
