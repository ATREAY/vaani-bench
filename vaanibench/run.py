"""Run a test suite against the TTS model under test (and optionally a baseline), with a Saaras
speech-to-text round trip to measure intelligibility.

    uv run python -m vaanibench.run --suite core
    uv run python -m vaanibench.run --suite core --baseline --only emotion_tag,language
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from . import metrics
from .clients import Sarvam, TTSResult
from .config import ROOT
from .suites import SUITES, Case

CER_FLAG = 0.20  # above this, the audio probably doesn't say what the script says
JUDGE_CER = 0.05  # above this, ask the judges (Prism is cheap, so check even small differences)


def redact(text: str, model: str) -> str:
    """API error messages echo the model ID; keep unreleased model names out of published results."""
    return text.replace(model, "<model>") if text and model else text


def evaluate(sv: Sarvam, case: Case, model: str, audio_dir: Path, label: str) -> dict:
    params = dict(case.params)
    if case.speaker:
        params["speaker"] = case.speaker
    call = sv.tts_stream if case.stream else sv.tts
    r: TTSResult = call(case.text, case.language_code, model=model, **params)

    row: dict = {
        "case_id": case.id, "category": case.category, "model_label": label,
        "status": r.status, "expected_status": case.expect_status,
        "status_ok": r.status == case.expect_status,
        "latency_s": round(r.latency_s, 3),
        "ttfb_s": round(r.ttfb_s, 3) if r.ttfb_s is not None else None,
        "warnings": [redact(str(x), model) for x in r.warnings], "error": redact(r.error, model),
        "request_id": r.request_id,
        "chars": len(case.text),
    }
    if not r.ok:
        return row

    ext = r.codec if r.codec != "linear16" else "raw"
    path = audio_dir / f"{case.id}__{label}.{ext}"
    path.write_bytes(r.audio)
    dur = r.duration_s
    row.update({
        "audio_path": str(path.relative_to(ROOT)),
        "audio_bytes": len(r.audio),
        "duration_s": round(dur, 3) if dur else None,
        "rtf": round(r.latency_s / dur, 3) if dur else None,
        "chars_per_s": round(metrics.chars_per_second(case.text, dur), 2) if dur else None,
    })

    if case.stt:
        st = sv.stt(r.audio, case.language_code if case.language_code != "as-IN" else None, codec=r.codec)
        row["stt_ok"] = st.ok
        if st.ok:
            ref = metrics.strip_tags(case.text)
            diff = metrics.word_diff(ref, st.transcript)
            row.update({
                "transcript": st.transcript,
                "stt_language": st.language_code,
                "wer": round(metrics.wer(ref, st.transcript), 3),
                "cer": round(metrics.cer(ref, st.transcript), 3),
                "missing_words": diff["missing"],
                "extra_words": diff["extra"],
                "tag_leaks": metrics.spoken_tag_leak(case.text, st.transcript),
            })
            # CER can't tell "₹1,24,500" from "one lakh twenty four thousand..." — Sarvam Prism decides
            # (calibrated P(same)); Sarvam 105B explains what differs when Prism says it isn't the same.
            if row["cer"] > JUDGE_CER:
                row.update(sv.verify(case.text, st.transcript, case.language_code, audio=r.audio if r.codec == "wav" else None))
        else:
            row["stt_error"] = st.error
    return row


def flags_for(row: dict) -> list[str]:
    f = []
    if not row["status_ok"]:
        f.append(f"status {row['status']} (expected {row['expected_status']})")
    cer, verdict = row.get("cer"), row.get("judge_equivalent")
    judged_wrong = cer is not None and cer > JUDGE_CER and verdict is False
    unjudged_high = cer is not None and cer > CER_FLAG and verdict is None
    if judged_wrong and row.get("second_listener_agrees") is False:
        f.append(f"listeners disagree (Saaras heard a difference, Dictate didn't): check by ear")
    elif judged_wrong or unjudged_high:
        issues = "; ".join(row.get("judge_issues") or [])[:200]
        p = row.get("prism_p_same")
        f.append(f"content mismatch (CER {row['cer']:.2f}{f', Prism P(same) {p:.2f}' if p is not None else ''})"
                 f"{': ' + issues if issues else ''}")
    if row.get("tag_leaks"):
        f.append(f"tag spoken aloud: {', '.join(row['tag_leaks'])}")
    if row.get("warnings"):
        f.append("API warning: " + "; ".join(map(str, row["warnings"])))
    return f


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", default="core", choices=sorted(SUITES))
    ap.add_argument("--only", help="comma-separated categories or case ids")
    ap.add_argument("--baseline", action="store_true", help="also run the baseline model for comparison")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    sv = Sarvam()
    cases = SUITES[args.suite]()
    if args.only:
        keep = {x.strip() for x in args.only.split(",")}
        cases = [c for c in cases if c.category in keep or c.id in keep]

    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = ROOT / args.out / run_id
    audio_dir = run_dir / "audio"
    audio_dir.mkdir(parents=True)

    jobs = [(c, sv.s.tts_model, "test") for c in cases]
    if args.baseline:
        jobs += [(c, sv.s.baseline_tts_model, "baseline") for c in cases
                 if c.expect_status == 200 and c.category not in ("errors",)]

    total_chars = sum(len(c.text) for c, _, _ in jobs)
    print(f"Run {run_id}: {len(jobs)} TTS calls, {total_chars} characters")

    rows: list[dict] = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(evaluate, sv, c, m, audio_dir, lbl): (c, lbl) for c, m, lbl in jobs}
        for fut in as_completed(futs):
            c, lbl = futs[fut]
            try:
                row = fut.result()
            except Exception as e:  # never lose a whole run to one case
                row = {"case_id": c.id, "category": c.category, "model_label": lbl, "status": -1,
                       "expected_status": c.expect_status, "status_ok": False, "error": repr(e)}
            row["flags"] = flags_for(row)
            row["note"] = c.note
            rows.append(row)
            mark = "FLAG" if row["flags"] else " ok "
            print(f"[{mark}] {lbl:8} {c.id:28} {row['status']}  {' | '.join(row['flags'])[:110]}")

    order = {c.id: i for i, c in enumerate(cases)}
    rows.sort(key=lambda r: (order.get(r["case_id"], 0), r["model_label"]))
    meta = {"run_id": run_id, "suite": args.suite, "baseline": args.baseline,
            "stt_model": sv.s.stt_model, "elapsed_s": round(time.time() - t0, 1),
            "tts_calls": len(jobs), "characters": total_chars}
    # Model IDs are deliberately NOT written to results (keeps the beta model name out of the repo).
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    with open(run_dir / "results.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    from .report import write_report
    report_path = write_report(run_dir)
    print(f"\nDone in {meta['elapsed_s']}s → {report_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
