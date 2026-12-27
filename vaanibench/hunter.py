"""Autonomous bug hunter: Sarvam 105B plans adversarial tests, the harness runs and judges them, 105B adapts.

Hand-written suites find the bugs their author thought of. This agent looks for the ones nobody wrote a test for:

  plan     Sarvam 105B, acting as a QA engineer, gets the model's documented features, the voices, the issues
           already known, and what earlier rounds found. It proposes new test cases, each with a hypothesis.
  run      every case is spoken by the model under test and transcribed back by Saaras.
  judge    Sarvam Prism decides whether the audio says the script; a mismatch is double-checked by a second
           listener (Sarvam Dictate). Tags read aloud, odd speaking rates, long silences and API warnings count too.
  confirm  every candidate is re-run once; only a failure that reproduces is reported as a finding.
  adapt    the results go back to 105B, which drills into confirmed weak spots in the next round.

A hard character budget caps spending: the agent stops before it can exceed it.

    uv run python -m vaanibench.hunter                         # 4 rounds x 6 cases, budget 2,000 characters
    uv run python -m vaanibench.hunter --rounds 6 --budget 3000 --focus "numbers in Tamil and Telugu"
"""
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path

from . import metrics
from .analysis import analyze
from .clients import Sarvam
from .config import ROOT

LANGS = ["hi-IN", "bn-IN", "ta-IN", "te-IN", "kn-IN", "ml-IN", "mr-IN", "gu-IN", "pa-IN", "od-IN", "en-IN"]
FEATURES = """Model under test: Sarvam's latest expressive TTS model (REST API).
- 11 languages: hi-IN bn-IN ta-IN te-IN kn-IN ml-IN mr-IN gu-IN pa-IN od-IN en-IN. Max 500 characters per request.
- Emotion tags wrap or precede text: <happy> <sad> <angry> <fear> <confused> <lust> <whisper> <shout>.
- Sound tags insert sounds: [LAUGH] [CRY] [SIGH] [COUGH].
- Parameters: pace 0.5-2.0, pitch -0.5-0.5, loudness 0.1-2.5.
- It normalises numbers, dates, currency, abbreviations itself; code-mixed text (Hinglish etc.) is supported."""

KNOWN = """Already known (do NOT re-test these exact things; variations that reveal something new are fine):
Assamese rejected; no native Malayalam/Odia voices; tags-only text returns 200; unknown sound tags like [CLAP] and
SSML read aloud; HTML entities and markdown read aloud; repeated punctuation adds filler sounds; currency symbol read
as English 'rupees' in ta/te/kn/gu; hyphenated codes like B4-32 merged; 'mg/day' read as 'by day'; numeric range dash
dropped; English non-inverted questions lack rising intonation; long trailing silence on very short replies;
one-word question spoken as statement; Unicode fractions dropped; sound tag inside a word breaks it; dangling end tag
ignored; 'Version' at sentence start misheard; 'Smt.' expanded inconsistently; URLs spelled letter by letter;
characters dropped from spelled-out codes (vehicle numbers, IFSC) when a sound tag ends the text; 'sq.ft.' inside
Hindi/Tamil sentences read as gibberish (find OTHER abbreviations/units that fail, in other languages); 'No.' read as 'no' (sounds like
'nau'=nine in hi/mr/gu); am/pm dropped in Indic sentences; minus sign dropped from negative currency (-₹); runs of
repeated letters like XXXX lose characters; Punjabi 'ਡਾ.' expanded inconsistently; pronunciation dictionary ignores 'No.'/'sq.ft.' entries;
place names, train/flight codes and PINs are fine (don't re-test); Unicode superscripts/subscripts
(m², H₂O) dropped; ASCII maths, hashtags, emoji, years, roman numerals fine;
some ta voices drop a short tail after [LAUGH]; ₹ read as English 'rupees' also in bn;
clone: deleted voice usable ~1 min; normalisation=false garbles Hindi digits; cross-lingual od/ml/pa/gu/kn/te/mr fine."""

PLAN_SYS = """You are a senior QA engineer hunting for NEW bugs in a text-to-speech model for Indian languages.
Propose test cases most likely to make the model say something different from the script (dropped, added,
repeated or wrong words, wrong numbers, wrong language, tags read aloud, garbled speech) or to fail (errors,
silence, absurd duration). Think about realistic inputs from apps in India: banking SMS, railway and medical
notices, addresses, PIN codes, vehicle numbers, IFSC/PAN/GST codes, time ranges, ordinals, mixed scripts, names,
abbreviations, poetry, very long words, punctuation edge cases, emotion and sound tags combined with these.
Each case must be self-contained and checkable from a transcript. Put pace/pitch/loudness ONLY in "params",
never inside "text". The text must be written in the script of its language_code (full codes like "ta-IN").
Reply with JSON only: {"cases": [{"id": "short-kebab-id", "hypothesis": "...", "language_code": "...",
"speaker": "...", "text": "... (max 220 characters)", "params": {"pace": 1.0}, "must_hear": "what a correct
reading must contain, in words"}]}"""


def load_voices() -> dict[str, list[str]]:
    p = ROOT / "private_notes" / "pro_voices.txt"
    voices: dict[str, list[str]] = {}
    for v in (p.read_text().split() if p.exists() else []):
        parts = v.split("_")
        if len(parts) >= 3:
            voices.setdefault(parts[1], []).append(v)
    return voices


def voice_for(lang: str, wanted: str | None, voices: dict[str, list[str]]) -> str:
    short = lang.split("-")[0]
    pool = voices.get(short) or voices.get("en") or ["aparna_en_companion"]
    all_voices = {v for vs in voices.values() for v in vs}
    if wanted in all_voices:
        return wanted
    return pool[0]


def parse_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    try:
        return json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        return {}



# Unicode blocks of each Indic script, for spotting text whose script does not match language_code.
_SCRIPTS = {"deva": (0x0900, 0x097F), "beng": (0x0980, 0x09FF), "guru": (0x0A00, 0x0A7F), "gujr": (0x0A80, 0x0AFF),
            "orya": (0x0B00, 0x0B7F), "taml": (0x0B80, 0x0BFF), "telu": (0x0C00, 0x0C7F), "knda": (0x0C80, 0x0CFF),
            "mlym": (0x0D00, 0x0D7F)}
_LANG_SCRIPT = {"hi": "deva", "mr": "deva", "bn": "beng", "as": "beng", "pa": "guru", "gu": "gujr", "od": "orya",
                "ta": "taml", "te": "telu", "kn": "knda", "ml": "mlym"}


def listen_language(text: str, language_code: str) -> str:
    """Saaras translates when told the wrong language, so mismatched or mixed-script text is
    transcribed with automatic language detection instead (found while checking agent reports)."""
    found = {name for ch in text if ch not in "\u0964\u0965"  # dandas are shared by several scripts
             for name, (lo, hi) in _SCRIPTS.items() if lo <= ord(ch) <= hi}
    want = _LANG_SCRIPT.get(language_code[:2])
    if found and (len(found) > 1 or (want and found != {want})):
        return "unknown"
    return language_code


class Hunter:
    def __init__(self, budget: int, out: Path, focus: str | None):
        self.sv = Sarvam()
        self.budget = budget
        self.spent = 0
        self.out = out
        self.focus = focus
        self.voices = load_voices()
        self.history: list[dict] = []
        (out / "audio").mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ plan
    def plan(self, n: int, round_no: int) -> list[dict]:
        voice_hint = {k: v[:3] for k, v in self.voices.items()}
        past = [{k: h.get(k) for k in ("id", "hypothesis", "language_code", "text", "outcome", "heard")}
                for h in self.history[-24:]]
        user = (f"{FEATURES}\n\n{KNOWN}\n\nVoices by language (pick one matching the language): "
                f"{json.dumps(voice_hint)}\n\nRound {round_no}. Results of earlier rounds (outcome = ok / candidate / "
                f"confirmed / error):\n{json.dumps(past, ensure_ascii=False)}\n\n"
                f"{'Focus area requested: ' + self.focus if self.focus else ''}\n"
                f"Propose {n} NEW cases. Where earlier rounds confirmed a failure, include minimal variations to find "
                f"its boundary (other languages, shorter text, different numbers). Spread the rest across untested areas. "
                f"Keep every text under 220 characters.")
        raw = self.sv.chat([{"role": "system", "content": PLAN_SYS}, {"role": "user", "content": user}],
                           max_tokens=2500, temperature=0.8, response_format={"type": "json_object"})
        cases = parse_json(raw).get("cases", [])
        clean = []
        for c in cases[:n]:
            text = re.sub(r"\s*\b(pace|pitch|loudness)\s*[=:]?\s*-?[0-9.]+\b", "", str(c.get("text", ""))).strip()[:220]
            lc = str(c.get("language_code", "")).strip()
            lc = {"or": "od", "or-in": "od-in"}.get(lc.lower(), lc)
            lang = next((l for l in LANGS if l.lower() == lc.lower() or l.split("-")[0] == lc.lower()), None)
            if lang is None:
                continue
            if not text.strip():
                continue
            params = {k: float(v) for k, v in (c.get("params") or {}).items()
                      if k in ("pace", "pitch", "loudness") and isinstance(v, (int, float))}
            params = {k: min(max(v, lo), hi) for k, v in params.items()
                      for lo, hi in [{"pace": (0.5, 2.0), "pitch": (-0.5, 0.5), "loudness": (0.1, 2.5)}[k]]}
            clean.append({"id": f"r{round_no}-{re.sub(r'[^a-z0-9-]', '', str(c.get('id', 'case')).lower())[:40]}",
                          "hypothesis": c.get("hypothesis", ""), "language_code": lang,
                          "speaker": voice_for(lang, c.get("speaker"), self.voices),
                          "text": text, "params": params, "must_hear": c.get("must_hear", "")})
        return clean

    # ------------------------------------------------------------------ run + judge
    def run_case(self, c: dict, attempt: int = 0) -> dict:
        r = self.sv.tts(c["text"], c["language_code"], speaker=c["speaker"], **c["params"])
        self.spent += len(c["text"])
        res = {"status": r.status, "warnings": r.warnings, "request_id": r.request_id}
        if not r.ok:
            res["outcome"] = "error"
            res["error"] = r.error.replace(self.sv.s.tts_model, "<model>")[:200]
            return res
        (self.out / "audio" / f"{c['id']}_{attempt}.wav").write_bytes(r.audio)
        listen = listen_language(c["text"], c["language_code"])
        res["listen_language"] = listen
        st = self.sv.stt(r.audio, listen)
        if not st.ok:
            res["outcome"] = "error"; res["error"] = f"stt: {st.error[:150]}"; return res
        ref = metrics.strip_tags(c["text"])
        res["heard"] = st.transcript
        res["cer"] = round(metrics.cer(ref, st.transcript), 3)
        res["tag_leaks"] = metrics.spoken_tag_leak(c["text"], st.transcript)
        a = analyze(r.audio)
        dur = r.duration_s or a.duration_s
        res["duration_s"] = round(dur, 2)
        res["chars_per_s"] = round(len(ref) / dur, 1) if dur else None
        res["trail_silence_s"] = round(a.trail_silence_s, 2)
        reasons = []
        if res["cer"] > 0.05:
            v = self.sv.verify(ref, st.transcript, listen if listen != "unknown" else c["language_code"], audio=r.audio)
            res.update({k: v.get(k) for k in ("prism_p_same", "judge_issues", "dictate_transcript", "second_listener_agrees")})
            if v.get("judge_equivalent") is False and v.get("second_listener_agrees") is not False:
                reasons.append("content mismatch: " + "; ".join(v.get("judge_issues") or [])[:160])
        if res["tag_leaks"]:
            reasons.append("tag read aloud: " + ", ".join(res["tag_leaks"]))
        cps = res["chars_per_s"] or 0
        if dur and len(ref) > 25 and not c["params"].get("pace") and (cps < 4 or cps > 30):
            reasons.append(f"odd speaking rate {cps} chars/s")
        if res["trail_silence_s"] > 1.2:
            reasons.append(f"{res['trail_silence_s']} s trailing silence")
        res["api_warnings"] = r.warnings
        other = [w for w in r.warnings if "quality-checked" not in str(w)]
        if other:
            reasons.append("API warning: " + "; ".join(map(str, other))[:120])
        res["reasons"] = reasons
        res["outcome"] = "candidate" if reasons else "ok"
        return res

    # ------------------------------------------------------------------ loop
    def hunt(self, rounds: int, per_round: int) -> None:
        for rn in range(1, rounds + 1):
            if self.spent >= self.budget:
                print(f"budget reached ({self.spent}/{self.budget} chars)"); break
            cases = self.plan(per_round, rn)
            print(f"\n=== round {rn}: {len(cases)} cases planned (spent {self.spent}/{self.budget}) ===")
            for c in cases:
                if self.spent + 2 * len(c["text"]) > self.budget:  # keep room to confirm
                    print("  (skipping: budget)"); continue
                res = self.run_case(c)
                if res["outcome"] == "candidate":  # reproduce before reporting
                    again = self.run_case(c, attempt=1)
                    res["repro"] = again.get("outcome") == "candidate"
                    res["heard_2"] = again.get("heard")
                    res["reasons_2"] = again.get("reasons")
                    res["outcome"] = "confirmed" if res["repro"] else "flaky"
                row = {**c, **res, "round": rn}
                self.history.append(row)
                with open(self.out / "results.jsonl", "a") as f:
                    f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
                mark = {"ok": "ok  ", "confirmed": "BUG ", "flaky": "flky", "error": "ERR ", "candidate": "cand"}[row["outcome"]]
                print(f"[{mark}] {c['id']:<36} {c['language_code']} | {(res.get('heard') or res.get('error') or '')[:70]}"
                      + (f"\n        -> {'; '.join(res.get('reasons') or [])[:150]}" if res.get("reasons") else ""))
        self.report()

    TRIAGE_SYS = ("You review automated TTS test failures. For each case decide: 'bug' (the model should have read the "
                  "script correctly and didn't, e.g. dropped/changed digits or words, wrong language, markup read aloud, "
                  "garbled speech), 'expected' (the model did something reasonable, e.g. read '>' as 'greater than', spelled "
                  "out a code, wrote digits as words, or the transcript differs only in formatting), or 'bad-test' (the input "
                  "was malformed or the language code did not match the script). Reply JSON only: "
                  "{\"verdicts\": [{\"id\": \"...\", \"verdict\": \"bug|expected|bad-test\", \"why\": \"one line\"}]}")

    def triage(self) -> None:
        found = [h for h in self.history if h["outcome"] == "confirmed"]
        if not found:
            return
        brief = [{k: h.get(k) for k in ("id", "language_code", "text", "heard", "heard_2", "reasons", "must_hear")} for h in found]
        verdicts = {}
        for _ in range(3):  # the reply is occasionally empty or truncated: retry
            try:
                raw = self.sv.chat([{"role": "system", "content": self.TRIAGE_SYS},
                                    {"role": "user", "content": json.dumps(brief, ensure_ascii=False)}],
                                   max_tokens=2500, response_format={"type": "json_object"})
            except Exception:
                continue
            verdicts = {v.get("id"): v for v in parse_json(raw).get("verdicts", [])}
            if verdicts:
                break
        for h in found:
            v = verdicts.get(h["id"], {})
            h["triage"], h["triage_why"] = v.get("verdict", "unreviewed"), v.get("why", "")

    def report(self) -> None:
        self.triage()
        found = [h for h in self.history if h["outcome"] == "confirmed" and h.get("triage") in ("bug", "unreviewed")]
        flaky = [h for h in self.history if h["outcome"] == "flaky"]
        summary = ""
        if found:
            brief = [{k: h.get(k) for k in ("id", "language_code", "text", "heard", "heard_2", "reasons")} for h in found]
            summary = self.sv.chat([{"role": "system", "content":
                                     "You write concise bug reports for a TTS team. Group the confirmed failures into distinct "
                                     "issues. For each: a one-line title, the pattern, the minimal example (script -> what was "
                                     "heard), and whether it looks like one of the already-known issues. Markdown, no preamble."},
                                    {"role": "user", "content": f"{KNOWN}\n\nConfirmed failures:\n{json.dumps(brief, ensure_ascii=False)}"}],
                                   max_tokens=1500)
        lines = [f"# Bug hunt — {self.out.name}", "",
                 f"{len(self.history)} cases planned by Sarvam 105B, {len(found)} confirmed failures (reproduced 2/2 and triaged as bugs), "
                 f"{len(flaky)} flaky (1/2), {self.spent} characters spent.", ""]
        if summary:
            lines += ["## Issues (grouped by Sarvam 105B — advisory; a human reviews every confirmed case)", "", summary.strip(), ""]
        lines += ["## All cases", "", "| Case | Lang | Outcome | Triage (105B) | Script | Heard | Why |", "|---|---|---|---|---|---|---|"]
        cell = lambda s: str(s or "").replace("|", "/").replace("\n", " ")[:110]
        for h in self.history:
            lines.append(f"| {h['id']} | {h['language_code']} | {h['outcome']} | {cell(h.get('triage', ''))}: {cell(h.get('triage_why', ''))[:80]} | {cell(h['text'])} | "
                         f"{cell(h.get('heard') or h.get('error'))} | {cell('; '.join(h.get('reasons') or []))} |")
        (self.out / "report.md").write_text("\n".join(lines) + "\n")
        print(f"\n{len(found)} confirmed, {len(flaky)} flaky, {self.spent} chars → {self.out / 'report.md'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--per-round", type=int, default=6)
    ap.add_argument("--budget", type=int, default=2000, help="max TTS characters to spend")
    ap.add_argument("--focus", default=None)
    a = ap.parse_args()
    out = ROOT / "results" / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-hunt")
    Hunter(a.budget, out, a.focus).hunt(a.rounds, a.per_round)


if __name__ == "__main__":
    main()
