"""Turn a run's results.jsonl into a Markdown report."""

from __future__ import annotations

import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path


def _fmt(x, nd=2):
    return "–" if x is None else f"{x:.{nd}f}"


def _pct(xs, q):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    k = min(len(xs) - 1, max(0, round(q * (len(xs) - 1))))
    return xs[k]


def write_report(run_dir: Path) -> Path:
    rows = [json.loads(l) for l in (run_dir / "results.jsonl").read_text().splitlines() if l.strip()]
    meta = json.loads((run_dir / "meta.json").read_text())
    test = [r for r in rows if r["model_label"] == "test"]
    base = {r["case_id"]: r for r in rows if r["model_label"] == "baseline"}

    out: list[str] = []
    w = out.append
    w(f"# TTS stress-test report — run `{meta['run_id']}`\n")
    w(f"Suite **{meta['suite']}** · {len(test)} cases · {meta['tts_calls']} TTS calls · "
      f"{meta['characters']} characters · intelligibility measured with Saaras round-trip · "
      f"{meta['elapsed_s']}s\n")

    flagged = [r for r in test if r.get("flags")]
    status_ok = sum(r["status_ok"] for r in test)
    cers = [r["cer"] for r in test if r.get("cer") is not None]
    w("## Summary\n")
    w(f"- Behaved as documented (status matched expectation): **{status_ok}/{len(test)}**")
    if cers:
        w(f"- Median CER (script vs. what STT heard): **{_fmt(st.median(cers), 3)}** "
          f"over {len(cers)} clips (lower is better; includes STT error)")
    lat = [r["latency_s"] for r in test if r.get("status") == 200 and not r.get("ttfb_s")]
    if lat:
        w(f"- REST latency p50 / p95: **{_fmt(_pct(lat, .5))}s / {_fmt(_pct(lat, .95))}s**")
    ttfb = [r["ttfb_s"] for r in test if r.get("ttfb_s")]
    if ttfb:
        w(f"- Streaming time-to-first-byte p50: **{_fmt(_pct(ttfb, .5))}s**")
    w(f"- Cases flagged for review: **{len(flagged)}**\n")

    # per-category table
    w("## By category\n")
    w("| Category | Cases | As expected | Median CER | p50 latency (s) | Median RTF |")
    w("|---|---:|---:|---:|---:|---:|")
    by = defaultdict(list)
    for r in test:
        by[r["category"]].append(r)
    for cat, rs in by.items():
        c = [r["cer"] for r in rs if r.get("cer") is not None]
        l = [r["latency_s"] for r in rs if r.get("status") == 200]
        rtf = [r["rtf"] for r in rs if r.get("rtf")]
        w(f"| {cat} | {len(rs)} | {sum(r['status_ok'] for r in rs)} | "
          f"{_fmt(st.median(c), 3) if c else '–'} | {_fmt(_pct(l, .5))} | {_fmt(st.median(rtf)) if rtf else '–'} |")
    w("")

    if base:
        w("## Model under test vs. baseline (same text, same voice)\n")
        w("| Case | CER test | CER baseline | Latency test | Latency baseline |")
        w("|---|---:|---:|---:|---:|")
        for r in test:
            b = base.get(r["case_id"])
            if b and r.get("cer") is not None and b.get("cer") is not None:
                w(f"| {r['case_id']} | {_fmt(r['cer'], 3)} | {_fmt(b['cer'], 3)} | "
                  f"{_fmt(r['latency_s'])} | {_fmt(b['latency_s'])} |")
        w("")

    w("## Flagged cases\n")
    if not flagged:
        w("None.\n")
    for r in flagged:
        w(f"### `{r['case_id']}` ({r['category']})")
        for f in r["flags"]:
            w(f"- {f}")
        if r.get("note"):
            w(f"- note: {r['note']}")
        if r.get("error"):
            w(f"- API said: `{r['error'][:300]}`")
        if r.get("missing_words"):
            w(f"- words not heard: {' '.join(r['missing_words'][:20])}")
        if r.get("transcript"):
            w(f"- heard: “{r['transcript'][:300]}”")
        if r.get("audio_path"):
            w(f"- audio: `{r['audio_path']}`")
        if r.get("request_id"):
            w(f"- request id: `{r['request_id']}`")
        w("")

    judged_ok = [r for r in test if r.get("judge_equivalent") is True]
    if judged_ok:
        w("## High CER but judged equivalent (listen to confirm)\n")
        w("Character error rate was high, but Sarvam 105B judged the transcript to say the same thing "
          "(e.g. digits vs. spoken numbers, transliteration). Worth a human listen.\n")
        w("| Case | CER | Heard |")
        w("|---|---:|---|")
        for r in judged_ok:
            w(f"| {r['case_id']} | {_fmt(r['cer'], 3)} | {r.get('transcript', '')[:120]} |")
        w("")

    w("## All cases\n")
    w("| Case | Status | CER | Dur (s) | Latency (s) | Chars/s | Flags |")
    w("|---|---:|---:|---:|---:|---:|---|")
    for r in test:
        w(f"| {r['case_id']} | {r['status']} | {_fmt(r.get('cer'), 3)} | {_fmt(r.get('duration_s'))} | "
          f"{_fmt(r.get('latency_s'))} | {_fmt(r.get('chars_per_s'), 1)} | {len(r.get('flags', []))} |")

    path = run_dir / "report.md"
    path.write_text("\n".join(out) + "\n")
    return path


if __name__ == "__main__":
    print(write_report(Path(sys.argv[1])))
