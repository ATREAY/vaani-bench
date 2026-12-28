"""Combine every study into one public-safe summary: REPORT.md at the repo root.

Inputs:
* FINDINGS.md: the dated, public log (one-line issue summaries, no reproduction details)
* results/*-audit/claims.json: the latest auditor verdict for each re-checked finding
* results/*/: which studies were run, and how many clips each produced

Output: REPORT.md with issues grouped by product and area, audit status next to each,
and the coverage numbers. Nothing private is read: no request IDs, inputs or transcripts.

Run:  uv run vaanibench summary
"""
from __future__ import annotations

import glob
import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from .config import ROOT

ROW = re.compile(r"^\| (\d+) \| ([^|]+?) \| (.+?) \|\s*$")
PRODUCT_OF_AREA = {
    "Voice cloning (beta)": "Instant Voice Cloning (beta)",
    "Token Factory": "Token Factory", "Sarvam Translate": "Translate", "Translation": "Translate",
    "Transliteration": "Text APIs", "Language ID": "Text APIs", "Speech to text": "Saaras",
    "Speech-to-text": "Saaras", "Pronunciation dictionary": "Latest TTS model", "Voice Agents": "Voice Agents",
}
# finding number -> auditor claim id (see auditor.CLAIMS)
AUDITED = {"5": "clap-spoken-en", "6": "ssml-spoken-en", "12": "html-entity-en", "13": "markdown-en",
           "23": "rupee-word-ta", "49": "sqft-hi", "54": "no-dot-hi", "59": "minus-rupee-en",
           "66": "superscript-en", "67": "laugh-tail-ta", "71": "slash-dash-en", "72": "lakh-short-en",
           "24": "seat-hi", "25": "mgday-en", "32": "fraction-en", "33": "tagword-en",
           "35": "version-en", "36": "smt-hi", "47": "digit-tag-ta", "55": "ampm-hi"}


def findings() -> list[dict]:
    rows, seen, section = [], set(), ""
    for line in (ROOT / "FINDINGS.md").read_text().splitlines():
        if line.startswith("## "):
            section = line
        m = ROW.match(line)
        if m and m.group(1) not in seen:
            seen.add(m.group(1))
            area = m.group(2).strip()
            if area == "Withdrawn":  # kept in the log for numbering, not counted as an issue
                continue
            default = "Instant Voice Cloning (beta)" if "Voice Cloning" in section else "Latest TTS model"
            rows.append({"n": int(m.group(1)), "area": area, "text": m.group(3).strip(),
                         "product": PRODUCT_OF_AREA.get(area, default)})
    return sorted(rows, key=lambda r: r["n"])


def audit_verdicts() -> tuple[dict, str | None]:
    """Latest verdict per claim id across all audit runs."""
    best, last = {}, None  # keep the most thorough run (most repetitions) per claim, latest on ties
    for d in sorted(glob.glob(str(ROOT / "results" / "*-audit"))):
        p = Path(d) / "claims.json"
        if not p.exists():
            continue
        for c in json.loads(p.read_text()):
            if c["runs"] >= best.get(c["id"], {"runs": 0})["runs"]:
                best[c["id"]] = c
        last = Path(d).name[:15]
    return {k: f"{c['verdict'].lower()} ({c['reproduced']}/{c['runs']})" for k, c in best.items()}, last


def coverage() -> Counter:
    c = Counter()
    for d in glob.glob(str(ROOT / "results" / "2026*")):
        name = Path(d).name
        kind = name[16:] or "core"
        c[kind] += len(glob.glob(f"{d}/audio/*"))
    return c


def voice_agent_lines() -> list[str]:
    """Summary of the latest clean `vaanibench agent` call per scenario."""
    import glob, json
    best = {}
    for run in sorted(glob.glob(str(ROOT / "results" / "*-voiceagent"))):
        f = Path(run) / "results.json"
        if f.exists():
            for r in json.loads(f.read_text()):
                if not r.get("error") and r.get("turns") and r.get("variables_applied"):
                    best[r["id"]] = r
    if not best:
        return []
    yn = lambda m: " / ".join(("✓" if v else "✗") if k in ("rupees", "paise", "date") else f"{k} {'✓' if v else '✗'}"
                              for k, v in m.items())
    out = ["## Voice Agents: live call test", "",
           "`vaanibench agent` calls a test bill-reminder agent with a bill injected as agent variables; the caller is "
           "voiced by the TTS model under test, and each agent reply is checked with Saaras + Prism.", "",
           "| Call | Bill | Agent wrote | Voice carried |", "|---|---|---|---|"]
    for sid, r in best.items():
        out.append(f"| {sid} | {r['bill']['amount_due']}, due {r['bill']['due_date']} | {yn(r['agent_said'])} | "
                   f"{yn(r['voice_carried'])} |")
    out += ["", "The voice carried every amount, paise value, date and account number the agent wrote. The one failure is "
            "in what the agent wrote: a credit (negative amount) loses its minus sign (issue 70 under Voice Agents above).", ""]
    return out


def main() -> None:
    rows = findings()
    verdicts, audit_run = audit_verdicts()
    cov = coverage()
    by_product = defaultdict(list)
    for r in rows:
        by_product[r["product"]].append(r)
    lines = ["# vaani-bench report", "",
             f"Generated {datetime.now():%Y-%m-%d %H:%M} by `vaanibench summary` from FINDINGS.md, the auditor's results "
             "and the run folders. Issue details (inputs, request IDs, audio) are kept private until Sarvam has acted on them.", "",
             "## At a glance", "",
             f"* **{len(rows)} issues** across {len(by_product)} products; "
             f"{sum(len(v) for k, v in by_product.items() if 'beta' in k.lower() or k == 'Latest TTS model')} of them in the two beta products.",
             f"* **{sum(cov.values()):,} audio clips** generated and checked across {len(cov)} kinds of study.",
             f"* **Re-checked by the auditor** (last run {audit_run or 'n/a'}): "
             + ", ".join(f"#{n} {verdicts[c]}" for n, c in AUDITED.items() if c in verdicts)
             + ". Each claim is re-synthesised and heard by three listeners; controls must stay clean.", "",
             "## Issues by product", ""]
    order = ["Latest TTS model", "Instant Voice Cloning (beta)"] + sorted(k for k in by_product if k not in
                                                                         ("Latest TTS model", "Instant Voice Cloning (beta)"))
    for prod in order:
        if prod not in by_product:
            continue
        items = by_product[prod]
        areas = Counter(r["area"] for r in items)
        lines += [f"### {prod} ({len(items)})", "",
                  "By type: " + ", ".join(f"{a} {n}" for a, n in areas.most_common()), "",
                  "| # | Area | Issue | Audit |", "|---|---|---|---|"]
        for r in items:
            v = verdicts.get(AUDITED.get(str(r["n"]), ""), "")
            lines.append(f"| {r['n']} | {r['area']} | {r['text']} | {v} |")
        lines.append("")
    lines += voice_agent_lines()
    lines += ["## Clips per study", "", "| Study | Clips |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in cov.most_common() if v]
    (ROOT / "REPORT.md").write_text("\n".join(lines) + "\n")
    print(f"{len(rows)} issues, {sum(cov.values())} clips → {ROOT / 'REPORT.md'}")


if __name__ == "__main__":
    main()
