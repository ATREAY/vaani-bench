"""Limits and failure behaviour: rate limiting, concurrency slots, cancellation, latency vs. length.

    uv run python -m vaanibench.limits ttfb-length   # does time-to-first-audio grow with text length?
    uv run python -m vaanibench.limits cancel        # do cancelled streams free their concurrency slot?
    uv run python -m vaanibench.limits mixed         # is the concurrency limit shared between REST and stream?
    uv run python -m vaanibench.limits ratelimit     # how is the documented 150 req/min enforced?
    uv run python -m vaanibench.limits all
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import httpx

from .clients import STREAM_URL, Sarvam
from .config import ROOT

REST_URL = "https://api.sarvam.ai/text-to-speech"
EN = "aparna_en_companion"


def _run_dir(name: str) -> Path:
    d = ROOT / "results" / f"{datetime.now():%Y%m%d-%H%M%S}-{name}"
    d.mkdir(parents=True)
    return d


def _save(run_dir: Path, rows, lines: list[str]) -> Path:
    (run_dir / "results.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False, default=str))
    p = run_dir / "report.md"
    p.write_text("\n".join(lines) + "\n")
    print(f"→ {p.relative_to(ROOT)}", flush=True)
    return p


def _hdr(sv):
    return {"api-subscription-key": sv.s.api_key, "Content-Type": "application/json"}


def _body(sv, text, **kw):
    return {"text": text, "language_code": "en-IN", "model": sv.s.tts_model, "speaker": EN, **kw}


def _red(sv, s: str) -> str:
    return s.replace(sv.s.tts_model, "<model>") if s else s


# ---------------------------------------------------------------- TTFB vs length
def exp_ttfb_length(sv: Sarvam, repeats: int = 3) -> Path:
    run_dir = _run_dir("ttfb-length")
    sentence = "This sentence is here to make the request longer, one clause at a time. "
    rows, lines = [], ["# Time to first audio vs. text length (HTTP stream)\n",
                       "If the model streams incrementally, time-to-first-byte should stay roughly flat as text grows; "
                       f"if it synthesises everything first, TTFB grows with length. Median of {repeats} runs.\n",
                       "| Chars | TTFB median (s) | TTFB min–max (s) | Total median (s) |", "|---:|---:|---|---:|"]
    for n in (40, 120, 250, 380, 500):
        text = (sentence * 10)[:n].rsplit(" ", 1)[0] + "."
        tt, tot = [], []
        for _ in range(repeats):
            r = sv.tts_stream(text, "en-IN", speaker=EN)
            if r.ok and r.ttfb_s:
                tt.append(r.ttfb_s); tot.append(r.latency_s)
            rows.append({"chars": len(text), "status": r.status, "ttfb_s": r.ttfb_s, "total_s": r.latency_s,
                         "error": _red(sv, r.error)})
            time.sleep(0.5)
        if tt:
            lines.append(f"| {len(text)} | {st.median(tt):.2f} | {min(tt):.2f}–{max(tt):.2f} | {st.median(tot):.2f} |")
    return _save(run_dir, rows, lines)


# --------------------------------------------------------------------- cancel
def _open_and_abort(sv, after_bytes: int, results: list, idx: int):
    t0 = time.perf_counter()
    try:
        with httpx.stream("POST", STREAM_URL, json=_body(sv, "This stream will be cancelled by the client shortly "
                                                         "after the first audio arrives, to test slot release. " * 3),
                          headers=_hdr(sv), timeout=60) as r:
            got = 0
            if r.status_code != 200:
                results[idx] = {"phase": "abort", "status": r.status_code, "error": _red(sv, r.read().decode()[:150])}
                return
            for chunk in r.iter_bytes():
                got += len(chunk)
                if got >= after_bytes:
                    break  # leaving the context manager closes the connection mid-stream
        results[idx] = {"phase": "abort", "status": 200, "aborted_after_bytes": got,
                        "t": round(time.perf_counter() - t0, 3)}
    except Exception as e:
        results[idx] = {"phase": "abort", "status": -1, "error": f"{type(e).__name__}: {e}"}


def _full_stream(sv, results: list, idx: int, phase: str):
    r = sv.tts_stream("Fresh stream after the cancelled ones.", "en-IN", speaker=EN)
    results[idx] = {"phase": phase, "status": r.status, "error": _red(sv, r.error)[:150],
                    "ttfb_s": r.ttfb_s}


def exp_cancel(sv: Sarvam) -> Path:
    """Open 4 streams (the observed limit), abort each right after the first audio, then immediately open 4 new
    ones. If aborted streams keep their slot until generation finishes, the new ones get 429."""
    run_dir = _run_dir("cancel")
    rows, lines = [], ["# Do cancelled streams free their concurrency slot?\n",
                       "Phase 1: 4 concurrent streams, each closed by the client right after its first audio bytes. "
                       "Phase 2: 4 new concurrent streams at increasing delays after the aborts.\n",
                       "| Delay after aborts (s) | New streams OK | 429s | Error sample |", "|---:|---:|---:|---|"]
    for delay in (0.0, 1.0, 3.0, 8.0):
        res = [None] * 4
        ts = [threading.Thread(target=_open_and_abort, args=(sv, 4096, res, i)) for i in range(4)]
        [t.start() for t in ts]; [t.join() for t in ts]
        time.sleep(delay)
        res2 = [None] * 4
        ts = [threading.Thread(target=_full_stream, args=(sv, res2, i, f"after+{delay}s")) for i in range(4)]
        [t.start() for t in ts]; [t.join() for t in ts]
        rows.append({"delay": delay, "aborts": res, "new": res2})
        ok = sum(1 for r in res2 if r["status"] == 200)
        bad = sum(1 for r in res2 if r["status"] == 429)
        err = next((r["error"] for r in res2 if r["status"] != 200), "")
        lines.append(f"| {delay} | {ok}/4 | {bad} | {err[:90]} |")
        time.sleep(10)  # let everything drain before the next trial
    lines.append("\nControl: the load test showed 4 concurrent streams succeed when nothing else is in flight.")
    return _save(run_dir, rows, lines)


# ---------------------------------------------------------------------- mixed
def exp_mixed(sv: Sarvam) -> Path:
    """4 streams + N REST at once: is the in-flight limit one pool or separate per endpoint?"""
    run_dir = _run_dir("mixed")
    rows, lines = [], ["# Is the concurrency limit shared between REST and streaming?\n",
                       "| Streams | REST | Stream OK | REST OK | 429s | Error sample |", "|---:|---:|---:|---:|---:|---|"]
    long_text = "Mixed concurrency test with a sentence long enough to keep the request busy for a moment. " * 3
    for n_stream, n_rest in ((4, 0), (0, 12), (4, 8), (4, 12), (2, 14)):
        jobs = [("stream", i) for i in range(n_stream)] + [("rest", i) for i in range(n_rest)]

        def run(job):
            kind, _ = job
            r = (sv.tts_stream if kind == "stream" else sv.tts)(long_text, "en-IN", speaker=EN)
            return {"kind": kind, "status": r.status, "error": _red(sv, r.error)[:150]}

        # bypass client-side retries for REST so we see raw 429s
        saved = sv.max_retries
        sv.max_retries = 0
        with ThreadPoolExecutor(max_workers=len(jobs)) as ex:
            res = list(ex.map(run, jobs))
        sv.max_retries = saved
        rows.append({"streams": n_stream, "rest": n_rest, "results": res})
        so = sum(1 for r in res if r["kind"] == "stream" and r["status"] == 200)
        ro = sum(1 for r in res if r["kind"] == "rest" and r["status"] == 200)
        n429 = sum(1 for r in res if r["status"] == 429)
        err = next((r["error"] for r in res if r["status"] != 200), "")
        lines.append(f"| {n_stream} | {n_rest} | {so}/{n_stream} | {ro}/{n_rest} | {n429} | {err[:80]} |")
        time.sleep(8)
    return _save(run_dir, rows, lines)


# ------------------------------------------------------------------ ratelimit
def exp_ratelimit(sv: Sarvam, total: int = 170, workers: int = 3) -> Path:
    """Send `total` tiny REST requests as fast as `workers` allow (under the concurrency cap) and record
    when 429 'rate limit' (not 'in flight') responses start. Also captures rate-limit headers if any."""
    run_dir = _run_dir("ratelimit")
    t0 = time.time()
    hdrs_seen: dict[str, str] = {}
    lock = threading.Lock()

    def one(i):
        try:
            r = httpx.post(REST_URL, json=_body(sv, f"Ping {i}."), headers=_hdr(sv), timeout=60)
            h = {k: v for k, v in r.headers.items() if "rate" in k.lower() or "retry" in k.lower() or "limit" in k.lower()}
            with lock:
                hdrs_seen.update(h)
            msg = ""
            if r.status_code != 200:
                try:
                    msg = r.json().get("error", {}).get("message", "")
                except Exception:
                    msg = r.text[:100]
            return {"i": i, "t": round(time.time() - t0, 2), "status": r.status_code, "error": _red(sv, msg)[:120],
                    "retry_after": r.headers.get("retry-after")}
        except Exception as e:
            return {"i": i, "t": round(time.time() - t0, 2), "status": -1, "error": f"{type(e).__name__}"}

    with ThreadPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(one, range(total)))
    ok = [r for r in rows if r["status"] == 200]
    bad = [r for r in rows if r["status"] != 200]
    first_bad = min(bad, key=lambda r: r["t"]) if bad else None
    in_60 = sum(1 for r in ok if r["t"] <= 60)
    lines = ["# How is the documented 150 requests/minute limit enforced?\n",
             f"{total} tiny REST requests, {workers} in flight at a time (below the concurrency cap).\n",
             f"- Elapsed: **{rows[-1]['t'] if rows else 0:.1f} s**; succeeded: **{len(ok)}**; rejected: **{len(bad)}**",
             f"- Successful requests within the first 60 s: **{in_60}**",
             f"- First rejection: " + (f"request #{first_bad['i']} at {first_bad['t']} s — HTTP {first_bad['status']}: "
                                       f"{first_bad['error']}" if first_bad else "none"),
             f"- Retry-After on rejections: {sorted({str(r['retry_after']) for r in bad}) if bad else '–'}",
             f"- Rate-limit-related headers seen: {hdrs_seen or 'none'}",
             "", "| Status | Count | Message |", "|---:|---:|---|"]
    by = {}
    for r in rows:
        by.setdefault((r["status"], r["error"]), 0)
        by[(r["status"], r["error"])] += 1
    lines += [f"| {s} | {n} | {m} |" for (s, m), n in sorted(by.items(), key=lambda x: -x[1])]
    return _save(run_dir, rows, lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("study", choices=["ttfb-length", "cancel", "mixed", "ratelimit", "all"])
    a = ap.parse_args()
    sv = Sarvam()
    studies = {"ttfb-length": exp_ttfb_length, "cancel": exp_cancel, "mixed": exp_mixed, "ratelimit": exp_ratelimit}
    for name in (studies if a.study == "all" else [a.study]):
        studies[name](sv)
        time.sleep(10)


if __name__ == "__main__":
    main()
