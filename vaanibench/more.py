"""More coverage: cross-language voices, tag placement/switching, extended normalisation, romanised Indic.

    uv run python -m vaanibench.more matrix      # voice × language intelligibility matrix
    uv run python -m vaanibench.more tagplace    # tag positions and emotion switching inside one request
    uv run python -m vaanibench.more norm2       # crore, negatives, fractions, roman numerals, Indian abbreviations, units
    uv run python -m vaanibench.more roman       # romanised Indian languages
    uv run python -m vaanibench.more all
"""

from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

from . import metrics
from .analysis import _f0_frame, analyze, load_wav
from .clients import Sarvam
from .config import ROOT
from .suites import LANG_SAMPLES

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


# ---------------------------------------------------------------------- matrix
MATRIX_VOICES = ["aparna_en_companion", "shubh_en_narration", "ritu_hi_conversation", "ratan_hi_documentary",
                 "gokul_ta_narration", "arnab_bn_conversation", "kavitha_te_narration", "mrunal_mr_narration"]


def exp_matrix(sv: Sarvam) -> Path:
    run_dir = _run_dir("matrix")
    langs = [(lang, text) for lang, _, text in LANG_SAMPLES]

    def job(args):
        spk, lang, text = args
        r = sv.tts(text, lang, speaker=spk)
        row = {"speaker": spk, "lang": lang, "status": r.status, "error": _red(sv, r.error),
               "warnings": [_red(sv, str(w)) for w in r.warnings]}
        if r.ok:
            (run_dir / "audio" / f"{spk}__{lang}.wav").write_bytes(r.audio)
            s = sv.stt(r.audio, lang)
            if s.ok:
                row["cer"] = round(metrics.cer(text, s.transcript), 3)
                row["transcript"] = s.transcript
            row["cps"] = round(metrics.chars_per_second(text, r.duration_s) or 0, 1)
        return row

    jobs = [(spk, lang, text) for spk in MATRIX_VOICES for lang, text in langs]
    print(f"matrix: {len(jobs)} calls", flush=True)
    with ThreadPoolExecutor(max_workers=3) as ex:
        rows = list(ex.map(job, jobs))
    lines = ["# Voice × language intelligibility matrix\n",
             "Each voice speaks a short sentence in every supported language (its own and others). Cells show the "
             "character error rate of the Saaras round trip (0 = word-perfect). ⚠️ marks CER > 0.10; a warning "
             "symbol † means the API returned a quality-check warning.\n",
             "| Voice | " + " | ".join(l for l, _ in langs) + " |", "|---|" + "---:|" * len(langs)]
    for spk in MATRIX_VOICES:
        cells = []
        for lang, _ in langs:
            r = next(x for x in rows if x["speaker"] == spk and x["lang"] == lang)
            if r["status"] != 200:
                cells.append(f"HTTP {r['status']}")
                continue
            c = r.get("cer")
            cell = "–" if c is None else (f"⚠️ {c:.2f}" if c > 0.10 else f"{c:.2f}")
            if r["warnings"]:
                cell += " †"
            cells.append(cell)
        lines.append(f"| `{spk}` | " + " | ".join(cells) + " |")
    bad = [r for r in rows if (r.get("cer") or 0) > 0.10]
    lines += ["", f"Cells above 0.10: **{len(bad)}/{len(rows)}**", ""]
    for r in bad:
        lines.append(f"- `{r['speaker']}` in {r['lang']}: CER {r['cer']} — heard “{r.get('transcript', '')[:80]}”")
    return _save(run_dir, rows, lines)


# -------------------------------------------------------------------- tagplace
def segment_pitch(audio: bytes, n_segments: int) -> list[float | None]:
    """Median F0 in each of n equal-duration segments of the speech."""
    x, sr = load_wav(audio)
    win, hop = int(0.04 * sr), int(0.01 * sr)
    f0 = []
    for i in range(0, len(x) - win, hop):
        fr = x[i:i + win]
        f0.append(_f0_frame(fr, sr) if np.sqrt((fr ** 2).mean()) > 10 ** (-40 / 20) else None)
    seg_len = max(1, len(f0) // n_segments)
    out = []
    for k in range(n_segments):
        v = [f for f in f0[k * seg_len:(k + 1) * seg_len] if f]
        out.append(round(float(np.median(v)), 1) if len(v) >= 5 else None)
    return out


def exp_tagplace(sv: Sarvam) -> Path:
    run_dir = _run_dir("tagplace")
    S = "We finally reached the top of the mountain."
    cases = [
        ("plain", S),
        ("emotion-at-end", S + " <happy>"),
        ("sound-at-start", "[LAUGH] " + S),
        ("sound-at-end", S + " [LAUGH]"),
        ("sound-mid-word", "We finally reac[LAUGH]hed the top of the mountain."),
        ("emotion-mid-word", "We finally rea<sad>ched the top of the mountain."),
        ("unclosed-close", S + " </happy>"),
        ("uppercase-emotion", "<HAPPY>" + S),
        ("spaced-tag", "< happy >" + S),
        ("spaced-sound", "[ LAUGH ] " + S),
        ("many-sounds-20", S + " " + " ".join(["[LAUGH]"] * 20)),
    ]
    rows = []
    lines = ["# Tag placement and malformed tags\n",
             "| Case | Text | Status | Duration (s) | Heard | Tags spoken | Warnings |", "|---|---|---:|---:|---|---|---|"]
    for name, text in cases:
        r = sv.tts(text, "en-IN", speaker=EN)
        row = {"case": name, "text": text, "status": r.status, "error": _red(sv, r.error),
               "warnings": [_red(sv, str(w)) for w in r.warnings]}
        if r.ok:
            (run_dir / "audio" / f"{name}.wav").write_bytes(r.audio)
            row["duration_s"] = r.duration_s
            s = sv.stt(r.audio, "en-IN")
            if s.ok:
                row["heard"] = s.transcript
                heard = metrics.normalize(s.transcript).split()
                row["spoken_tags"] = [w for w in ("happy", "sad", "laugh") if w in heard]
        rows.append(row)
        lines.append(f"| {name} | `{text[:50]}` | {row['status']} | {row.get('duration_s') and round(row['duration_s'], 2)} | "
                     f"{row.get('heard', row['error'])[:60]} | {', '.join(row.get('spoken_tags', [])) or '–'} | "
                     f"{'; '.join(row['warnings'])[:80]} |")

    # emotion switching inside one request: does pitch follow each sentence's tag?
    lines += ["\n## Emotion switching inside one request\n",
              "Four sentences with different tags in a single request vs. the same four untagged. Median pitch per "
              "quarter of the audio; if switching works, the tagged version should differ by quarter.\n",
              "| Version | Q1 | Q2 | Q3 | Q4 |", "|---|---:|---:|---:|---:|"]
    sents = ["I can't believe we won the trophy.", "But our captain got injured in the final.",
             "Tomorrow we will celebrate with everyone.", "Please keep it a secret for now."]
    for label, text in (("untagged", " ".join(sents)),
                        ("happy→sad→shout→whisper", f"<happy>{sents[0]} <sad>{sents[1]} <shout>{sents[2]} <whisper>{sents[3]}")):
        r = sv.tts(text, "en-IN", speaker=EN)
        row = {"case": f"switch-{label}", "status": r.status, "warnings": [_red(sv, str(w)) for w in r.warnings]}
        if r.ok:
            (run_dir / "audio" / f"switch_{label.replace('→', '-')}.wav").write_bytes(r.audio)
            q = segment_pitch(r.audio, 4)
            row["quarter_pitch"] = q
            lines.append(f"| {label} | " + " | ".join("–" if v is None else f"{v:.0f}" for v in q) + " |")
        rows.append(row)
    return _save(run_dir, rows, lines)


# ----------------------------------------------------------------------- norm2
NORM2 = [
    ("en-IN", "ishita_en_numbers", "The project costs ₹2,50,00,000, roughly 2.5 crore rupees."),
    ("en-IN", "ishita_en_numbers", "The temperature dropped to -5°C overnight, and it was 104°F yesterday."),
    ("en-IN", "ishita_en_numbers", "Add ½ cup of sugar and ¾ cup of milk; that's 1/4 of the total."),
    ("en-IN", EN, "Chapter IV covers Louis XIV and World War II."),
    ("en-IN", EN, "Smt. Lakshmi and Shri Ramesh of ABC Pvt. Ltd. paid Rs. 500 etc."),
    ("en-IN", EN, "e.g. trains run at 120 km/h vs. buses at 60 km/h."),
    ("en-IN", EN, "In 2026, 2026 people attended; the score was 3-1 and the ratio 3:1."),
    ("en-IN", EN, "Call 112 in an emergency, or 1800 180 1234 toll-free."),
    ("en-IN", EN, "The meeting is at 3pm IST on Mon, 5th Jan; RSVP by Fri."),
    ("en-IN", EN, "Version 2.0.1 was released; download size is 1.5GB, about 1536MB."),
    ("hi-IN", "ishita_hi_numbers", "परियोजना की लागत ₹2,50,00,000 है, यानी ढाई करोड़ रुपये।"),
    ("hi-IN", "ishita_hi_numbers", "तापमान -5°C तक गिर गया।"),
    ("hi-IN", "ishita_hi_numbers", "डॉ. शर्मा और श्री वर्मा 10:30 बजे आएँगे।"),
    ("hi-IN", HI, "आधा किलो आलू और ¼ किलो प्याज़ लाओ।"),
]


def exp_norm2(sv: Sarvam) -> Path:
    run_dir = _run_dir("norm2")
    rows = []
    lines = ["# Extended text normalisation\n",
             "Judged by Sarvam 105B: digits vs. spoken words count as equivalent; wrong values, wrong units or "
             "symbols read literally count as errors.\n",
             "| # | Lang | Text | Judge | Issues | Heard |", "|---:|---|---|---|---|---|"]
    for i, (lang, spk, text) in enumerate(NORM2):
        r = sv.tts(text, lang, speaker=spk)
        row = {"i": i, "lang": lang, "text": text, "status": r.status, "error": _red(sv, r.error),
               "warnings": [_red(sv, str(w)) for w in r.warnings]}
        if r.ok:
            (run_dir / "audio" / f"{i:02d}_{lang}.wav").write_bytes(r.audio)
            s = sv.stt(r.audio, lang)
            if s.ok:
                row["heard"] = s.transcript
                j = sv.judge_equivalence(text, s.transcript, lang)
                row["judge_equivalent"], row["judge_issues"] = j["equivalent"], j["issues"]
        rows.append(row)
        v = {True: "✅", False: "❌", None: "–"}[row.get("judge_equivalent")]
        lines.append(f"| {i} | {lang} | `{text[:55]}` | {v} | {'; '.join(row.get('judge_issues') or [])[:120]} | "
                     f"{row.get('heard', row['error'])[:90]} |")
    return _save(run_dir, rows, lines)


# ----------------------------------------------------------------------- roman
ROMAN = [
    ("hi-IN", HI, "Aaj mausam bahut accha hai, chalo bahar chalte hain.", "आज मौसम बहुत अच्छा है, चलो बाहर चलते हैं।"),
    ("ta-IN", "gokul_ta_narration", "Indru vaanilai romba nalla irukku, veliya polaam.", "இன்று வானிலை ரொம்ப நல்லா இருக்கு, வெளியே போலாம்."),
    ("te-IN", "kavitha_te_narration", "Ee roju vaatavaranam chala bagundi, bayataki veldam.", "ఈ రోజు వాతావరణం చాలా బాగుంది, బయటకి వెళ్దాం."),
    ("bn-IN", "arnab_bn_conversation", "Aaj abohawa khub bhalo, cholo baire jai.", "আজ আবহাওয়া খুব ভালো, চলো বাইরে যাই।"),
    ("mr-IN", "mrunal_mr_narration", "Aaj havaman khup chhan aahe, chala baher jauya.", "आज हवामान खूप छान आहे, चला बाहेर जाऊया."),
    ("gu-IN", "bhavik_gu_conversation", "Aaje havaman khub saras chhe, chalo bahar jaiye.", "આજે હવામાન ખૂબ સરસ છે, ચાલો બહાર જઈએ."),
]


def exp_roman(sv: Sarvam) -> Path:
    run_dir = _run_dir("roman")
    rows = []
    lines = ["# Romanised Indian languages vs. native script\n",
             "Same sentence written in Latin letters and in native script. The native-script version is the reference; "
             "the romanised audio is transcribed (in native script) and compared with it.\n",
             "| Lang | Native: CER | Romanised: CER vs native | Romanised heard | Warnings (romanised) |",
             "|---|---:|---:|---|---|"]
    for lang, spk, rom, native in ROMAN:
        res = {}
        for label, text in (("native", native), ("roman", rom)):
            r = sv.tts(text, lang, speaker=spk)
            row = {"lang": lang, "kind": label, "text": text, "status": r.status, "error": _red(sv, r.error),
                   "warnings": [_red(sv, str(w)) for w in r.warnings]}
            if r.ok:
                (run_dir / "audio" / f"{lang}_{label}.wav").write_bytes(r.audio)
                s = sv.stt(r.audio, lang)
                if s.ok:
                    row["heard"] = s.transcript
                    row["cer_vs_native"] = round(metrics.cer(native, s.transcript), 3)
            res[label] = row
            rows.append(row)
        n, ro = res["native"], res["roman"]
        lines.append(f"| {lang} | {n.get('cer_vs_native', n['status'])} | {ro.get('cer_vs_native', ro['status'])} | "
                     f"{ro.get('heard', ro['error'])[:70]} | {'; '.join(ro['warnings'])[:70]} |")
    return _save(run_dir, rows, lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("study", choices=["matrix", "tagplace", "norm2", "roman", "all"])
    a = ap.parse_args()
    sv = Sarvam()
    studies = {"matrix": exp_matrix, "tagplace": exp_tagplace, "norm2": exp_norm2, "roman": exp_roman}
    for name in (studies if a.study == "all" else [a.study]):
        studies[name](sv)


if __name__ == "__main__":
    main()
