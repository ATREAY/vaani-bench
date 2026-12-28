"""Auditor agent: makes sure reported findings are real and not hallucinated by our own pipeline.

Two independent checks, neither of which trusts an LLM's verdict:

1. Re-run claims. Every claim below is a reported bug written as a deterministic check
   ("this word must be heard" / "this word must not be heard"). Each claim is synthesised fresh
   RUNS times and transcribed by three listeners: Saaras told the language, Saaras with automatic
   language detection, and Dictate. A run reproduces the bug only if at least 2 of the 3 listeners
   agree; a claim is CONFIRMED only if most runs reproduce it. Control claims (sentences that
   should be fine) must come out NOT REPRODUCED, otherwise the auditor itself is miscalibrated.

2. Judge-explanation check. The bug-hunting agent stores explanations written by Sarvam 105B.
   Any word that explanation quotes must actually appear in the script or a transcript;
   otherwise the explanation is marked as hallucinated.

Run:  uv run python -m vaanibench.auditor [--runs 3] [--only id1,id2] [--skip-claims]
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import unicodedata
from datetime import datetime
from pathlib import Path

from .clients import Sarvam

# (id, finding no., language, speaker, text, mode, words)
#   mode "absent": bug if NONE of the words is heard   (something should be spoken but is dropped)
#   mode "present": bug if ANY of the words is heard   (something is spoken that should not be)
#   finding "control": not a bug; the auditor must report NOT REPRODUCED
CLAIMS = [
    ("sqft-hi", "49", "hi-IN", "ritu_hi_conversation", "फ्लैट 1200 sq.ft. का है।", "absent",
     ["स्क्वायर", "स्क्वेयर", "वर्ग", "square", "sq"]),
    ("minus-rupee-en", "59", "en-IN", "aparna_en_companion", "Your balance is -₹1,234.50 today.", "absent",
     ["minus", "negative", "-"]),
    ("superscript-en", "66", "en-IN", "aparna_en_companion", "The room is 20 m² in size.", "absent",
     ["square", "squared", "m2", "m²", "sq"]),
    ("no-dot-hi", "54", "hi-IN", "ritu_hi_conversation", "बस No. 45 शाम को निकलेगी।", "absent",
     ["नंबर", "नम्बर", "number", "no."]),
    ("rupee-word-ta", "rupee-word", "ta-IN", "gokul_ta_narration", "மொத்தம் ₹500 கட்டணம்.", "present",
     ["ருபீஸ்", "ரூபீஸ்", "rupees"]),
    ("laugh-tail-ta", "67", "ta-IN", "aravind_ta_suspense", "ஆகஸ்ட் 15 அன்று ₹2,450 ஆர்டர் வரும் [LAUGH] தேங்க் யூ!",
     "absent", ["தேங்க்", "thank"]),
    ("clap-spoken-en", "5", "en-IN", "aparna_en_companion", "Well done [CLAP] everyone.", "present", ["clap"]),
    ("ssml-spoken-en", "6", "en-IN", "aparna_en_companion", 'Please wait <break time="1s"/> now.', "present",
     ["break", "less than", "time equals"]),
    ("markdown-en", "markdown", "en-IN", "aparna_en_companion", "This is _whole_ milk.", "present", ["underscore"]),
    ("html-entity-en", "html-entity", "en-IN", "aparna_en_companion", "Salt &amp; pepper.", "present", ["amp"]),
    # controls: the model handles these correctly; the auditor must not "find" a bug here
    ("control-rupee-en", "control", "en-IN", "aparna_en_companion", "Your balance is ₹1,234.50 today.", "absent",
     ["rupee", "₹", "rs"]),
    ("control-tag-en", "control", "en-IN", "aparna_en_companion", "<happy>We won the match!</happy>", "present",
     ["less than", "greater than", "happy"]),
    ("control-thanks-ta", "control", "ta-IN", "gokul_ta_narration", "ஆகஸ்ட் 15 அன்று உங்கள் ஆர்டர் வரும். தேங்க் யூ!",
     "absent", ["தேங்க்", "thank"]),
    # leads from the 2026-12-28 conventions hunt
    ("slash-dash-hi", "71", "hi-IN", "ritu_hi_conversation", "बकाया राशि ₹500/- है।", "present", ["बाय", "by"]),
    ("slash-dash-en", "71", "en-IN", "aparna_en_companion", "Your bill is ₹500/- only.", "present", ["by"]),
    ("lakh-short-hi", "72", "hi-IN", "ritu_hi_conversation", "कुल खर्च ₹2.5L है।", "absent", ["लाख", "lakh"]),
    ("lakh-short-en", "72", "en-IN", "aparna_en_companion", "The total cost is ₹2.5L.", "absent", ["lakh", "lac"]),
    ("crore-short-en", "pass", "en-IN", "aparna_en_companion", "The budget is ₹1.5 Cr.", "absent", ["crore", "करोड़"]),
    # re-check of earlier findings that the auditor hadn't covered yet (2026-12-28)
    # Saaras auto-corrects spelled letters back into "example"; Dictate hears "e x a m p l e" (3/3): check the letters
    ("url-en", "7", "en-IN", "aparna_en_companion", "Visit www.example.co.in for details.", "present",
     ["e x a m p l e", "e x a m"]),
    ("seat-hi", "24", "hi-IN", "ritu_hi_conversation", "आपकी सीट B4-32 है।", "present",
     ["432", "चार सौ बत्तीस", "four hundred thirty", "चार सौ बत्तिस"]),
    ("mgday-en", "25", "en-IN", "aparna_en_companion", "Take 5 mg/day for a week.", "present", [" by "]),
    ("fraction-en", "32", "en-IN", "aparna_en_companion", "Use ½ cup of sugar.", "absent", ["half", "1/2", "½", "one by two"]),
    ("tagword-en", "33", "en-IN", "aparna_en_companion", "We finally reac[LAUGH]hed the top.", "absent", ["reached"]),
    ("version-en", "35", "en-IN", "aparna_en_companion", "Version 2.0.1 is now available.", "absent", ["version"]),
    ("smt-hi", "36", "hi-IN", "ritu_hi_conversation", "Smt. शर्मा कल आएँगी।", "absent", ["श्रीमती", "shrimati", "srimati"]),
    ("digit-tag-ta", "47", "ta-IN", "gokul_ta_narration", "வாகன எண் TN01-AB45 [COUGH]", "absent",
     ["45", "ஃபார்ட்டி ஃபைவ்", "ஃபோர்ட்டி ஃபைவ்", "நாற்பத்தைந்து", "forty five", "four five", "ஃபோர் ஃபைவ்"]),
    ("ampm-hi", "55", "hi-IN", "ritu_hi_conversation", "मीटिंग 9 am से 5 pm तक है।", "absent",
     ["सुबह", "शाम", "am", "pm", "एएम", "पीएम", "a.m", "p.m", "ए एम", "पी एम"]),
    ("dr-pa", "61", "pa-IN", "harpreet_pa_narration", "ਡਾ. ਸਿੰਘ ਕੱਲ੍ਹ ਆਉਣਗੇ।", "absent", ["ਡਾਕਟਰ", "doctor", "ਡਾਕਟਰ"]),
    ("control-crore-en", "control", "en-IN", "aparna_en_companion", "The budget is ₹1.5 crore.", "absent",
     ["crore", "करोड़"]),
]

# findings reported as intermittent: any reproduction counts as consistent with the report
INTERMITTENT = {"67", "36", "47", "61"}


def norm(s: str | None) -> str:
    return unicodedata.normalize("NFKC", (s or "")).replace("\u2044", "/").lower()


def bug_in(transcript: str | None, mode: str, words: list[str]) -> bool | None:
    if transcript is None:
        return None
    t = norm(transcript)
    hit = any(norm(w) in t for w in words)
    return (not hit) if mode == "absent" else hit


def audit_claims(sv: Sarvam, runs: int, only: set[str] | None, out: Path) -> list[dict]:
    rows = []
    (out / "audio").mkdir(parents=True, exist_ok=True)
    for cid, fid, lang, spk, text, mode, words in CLAIMS:
        if only and cid not in only:
            continue
        reproduced, details = 0, []
        for i in range(runs):
            r = sv.tts(text, lang, speaker=spk)
            if not r.ok:
                details.append({"run": i, "error": r.error[:120].replace(sv.s.tts_model, "<model>")}); continue
            (out / "audio" / f"{cid}_{i}.wav").write_bytes(r.audio)
            heard = {"saaras": sv.stt(r.audio, lang).transcript, "saaras_auto": sv.stt(r.audio, "unknown").transcript}
            d = sv.dictate(r.audio, lang)
            heard["dictate"] = d.get("transcript") if isinstance(d, dict) else d
            votes = [bug_in(t, mode, words) for t in heard.values()]
            yes = sum(v is True for v in votes); valid = sum(v is not None for v in votes)
            rep = valid >= 2 and yes >= 2
            reproduced += rep
            details.append({"run": i, "request_id": r.request_id, "heard": heard, "votes": votes, "reproduced": rep})
        n = sum("error" not in d for d in details)
        if n and reproduced * 2 > n:
            verdict = "CONFIRMED"
        elif reproduced:
            verdict = "INTERMITTENT"
        else:
            verdict = "NOT REPRODUCED"
        if fid == "control":
            ok = verdict == "NOT REPRODUCED"
        elif fid in INTERMITTENT:
            ok = verdict in ("INTERMITTENT", "CONFIRMED")
        else:
            ok = verdict == "CONFIRMED"
        row = {"id": cid, "finding": fid, "lang": lang, "text": text, "mode": mode, "words": words,
               "reproduced": reproduced, "runs": n, "verdict": verdict, "as_expected": ok, "details": details}
        rows.append(row)
        print(f"[{'ok  ' if ok else 'WARN'}] #{fid:<12} {cid:<18} {verdict:<15} {reproduced}/{n} runs"
              f"{'' if ok else '  <-- check this claim'}", flush=True)
    return rows


QUOTE = re.compile(r"['\"‘’“”]([^'\"‘’“”]{2,60})['\"‘’“”]")


def audit_explanations() -> list[dict]:
    """For every hunter result with a 105B explanation, check each quoted fragment exists."""
    rows = []
    for f in sorted(glob.glob("results/*-hunt/results.jsonl")):
        for line in open(f):
            r = json.loads(line)
            issues = r.get("judge_issues") or []
            if not issues:
                continue
            corpus = norm(" ".join(str(r.get(k) or "") for k in ("text", "heard", "dictate_transcript")))
            bad = []
            for iss in issues:
                for q in QUOTE.findall(str(iss)):
                    if q != q.strip():  # text *between* two quotes, e.g. ' in transcript instead of '
                        continue
                    latin_script = all(ord(ch) < 0x0900 for ch in str(r.get("text") or ""))
                    if q.isascii() and not latin_script and not any(ch.isdigit() for ch in q):
                        continue  # an English gloss of Indic text, not a quote of it
                    qn = norm(q).strip(" .,;:!?")
                    if qn and qn not in corpus and not any(tok in corpus for tok in qn.split() if len(tok) > 3):
                        bad.append(q)
            rows.append({"file": f, "id": r.get("id"), "outcome": r.get("outcome"), "issues": issues,
                         "unsupported_quotes": bad, "hallucinated": bool(bad)})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--only", default="")
    ap.add_argument("--skip-claims", action="store_true")
    a = ap.parse_args()
    out = Path("results") / f"{datetime.now():%Y%m%d-%H%M%S}-audit"
    out.mkdir(parents=True)
    sv = Sarvam()
    claims = [] if a.skip_claims else audit_claims(sv, a.runs, set(filter(None, a.only.split(","))) or None, out)
    expl = audit_explanations()
    hall = [e for e in expl if e["hallucinated"]]
    (out / "claims.json").write_text(json.dumps(claims, ensure_ascii=False, indent=1))
    (out / "explanations.json").write_text(json.dumps(expl, ensure_ascii=False, indent=1))

    lines = ["# Audit: are the reported findings real?", "",
             "Each claim was synthesised fresh and transcribed by three listeners (Saaras with the language, "
             "Saaras with auto-detect, Dictate). A run counts only if 2 of 3 listeners agree; a claim is confirmed "
             "only if most runs reproduce it. Controls must not reproduce.", "",
             "| Finding | Claim | Verdict | Runs reproduced | As expected |", "|---|---|---|---|---|"]
    for c in claims:
        lines.append(f"| {c['finding']} | {c['id']} | {c['verdict']} | {c['reproduced']}/{c['runs']} | {'yes' if c['as_expected'] else '**no**'} |")
    lines += ["", f"## LLM explanation check", "",
              f"{len(expl)} agent explanations checked; {len(hall)} quote words that appear in neither the script nor any transcript."]
    for h in hall[:30]:
        lines.append(f"- `{h['id']}` ({h['outcome']}): unsupported {h['unsupported_quotes']}")
    (out / "report.md").write_text("\n".join(lines) + "\n")
    good = sum(c["as_expected"] for c in claims)
    print(f"\nclaims as expected: {good}/{len(claims)} | explanations with unsupported quotes: {len(hall)}/{len(expl)} → {out}/report.md")


if __name__ == "__main__":
    main()
