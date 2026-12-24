"""Controlled experiments that measure whether controls *actually* change the audio.

    uv run python -m vaanibench.experiments tags      # do emotion / sound tags change the voice?
    uv run python -m vaanibench.experiments params    # do pace / pitch / loudness do what they say?

Method: same sentence + same voice, a neutral reference repeated N times (to measure the model's
natural run-to-run variation), then each variant. An effect only counts as *detectable* when it is
larger than 2x the neutral run-to-run standard deviation.
"""

from __future__ import annotations

import argparse
import json
import statistics as st
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from . import metrics
from .analysis import analyze
from .clients import Sarvam
from .config import ROOT

VOICES = [  # (speaker, language, sentence)
    ("aparna_en_companion", "en-IN", "I never thought you would come all this way just to see me."),
    ("shubh_en_narration", "en-IN", "I never thought you would come all this way just to see me."),
    ("ritu_hi_conversation", "hi-IN", "मैंने कभी नहीं सोचा था कि तुम सिर्फ़ मुझसे मिलने इतनी दूर आओगे।"),
    ("ratan_hi_documentary", "hi-IN", "मैंने कभी नहीं सोचा था कि तुम सिर्फ़ मुझसे मिलने इतनी दूर आओगे।"),
]

# Expected acoustic direction of each tag relative to neutral (a hypothesis, tested — not assumed).
# metric: +1 should increase, -1 should decrease
EXPECT = {
    "whisper": {"voiced_ratio": -1, "rms_dbfs": -1},
    "shout": {"rms_dbfs": +1, "f0_median_hz": +1},
    "sad": {"f0_median_hz": -1, "duration_s": +1},
    "happy": {"f0_median_hz": +1, "f0_iqr_hz": +1},
    "angry": {"rms_dbfs": +1, "f0_iqr_hz": +1},
    "fear": {"f0_median_hz": +1},
    "confused": {"f0_iqr_hz": +1},
    "lust": {"f0_median_hz": -1, "duration_s": +1},
    "LAUGH": {"duration_s": +1},
    "CRY": {"duration_s": +1},
    "SIGH": {"duration_s": +1},
    "COUGH": {"duration_s": +1},
}
METRICS = ["duration_s", "rms_dbfs", "f0_median_hz", "f0_iqr_hz", "voiced_ratio", "pause_ratio"]


def _synth(sv: Sarvam, text: str, lang: str, speaker: str, out: Path, check_stt: bool = True, **params) -> dict:
    r = sv.tts(text, lang, speaker=speaker, **params)
    m = sv.s.tts_model
    row = {"text": text, "speaker": speaker, "params": params, "status": r.status,
           "latency_s": round(r.latency_s, 3),
           "warnings": [str(w).replace(m, "<model>") for w in r.warnings], "error": r.error.replace(m, "<model>")}
    if not r.ok:
        return row
    out.write_bytes(r.audio)
    row["audio_path"] = str(out.relative_to(ROOT))
    row.update(analyze(r.audio).to_dict())
    if check_stt:
        s = sv.stt(r.audio, lang)
        if s.ok:
            row["transcript"] = s.transcript
            row["cer"] = round(metrics.cer(metrics.strip_tags(text), s.transcript), 3)
    return row


def _run_jobs(jobs, workers=6):
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(lambda j: j[0](*j[1], **j[2]), jobs))


def _new_run(name: str) -> tuple[Path, Path]:
    run_dir = ROOT / "results" / f"{datetime.now():%Y%m%d-%H%M%S}-{name}"
    (run_dir / "audio").mkdir(parents=True)
    return run_dir, run_dir / "audio"


def _fmt(v, nd=1):
    return "–" if v is None else f"{v:+.{nd}f}" if isinstance(v, float) else str(v)


# --------------------------------------------------------------------------- tags
def exp_tags(sv: Sarvam, repeats: int) -> Path:
    run_dir, audio = _new_run("tags")
    jobs, keys = [], []
    for spk, lang, sent in VOICES:
        for i in range(repeats):
            keys.append((spk, "neutral", i))
            jobs.append((_synth, (sv, sent, lang, spk, audio / f"{spk}__neutral_{i}.wav"), {}))
        for tag in EXPECT:
            text = f"<{tag}>{sent}" if tag.islower() else _with_sound(sent, tag)
            keys.append((spk, tag, 0))
            jobs.append((_synth, (sv, text, lang, spk, audio / f"{spk}__{tag}.wav"), {}))
    print(f"tags experiment: {len(jobs)} TTS calls")
    rows = _run_jobs(jobs)
    for (spk, tag, i), row in zip(keys, rows):
        row.update({"variant": tag, "repeat": i})
    (run_dir / "results.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
    return _report_tags(run_dir, rows)


def _with_sound(sent: str, tag: str) -> str:
    """Put a sound tag in the middle of the sentence, at a word boundary."""
    words = sent.split()
    mid = len(words) // 2
    return " ".join(words[:mid] + [f"[{tag}]"] + words[mid:])


def _report_tags(run_dir: Path, rows: list[dict]) -> Path:
    by_voice: dict[str, dict] = {}
    for r in rows:
        if r.get("status") != 200:
            continue
        v = by_voice.setdefault(r["speaker"], {"neutral": [], "tags": {}})
        (v["neutral"].append(r) if r["variant"] == "neutral" else v["tags"].__setitem__(r["variant"], r))

    lines = ["# Do expressive tags measurably change the voice?\n",
             "Same sentence and voice; each tag compared with a neutral reference generated "
             f"{len(next(iter(by_voice.values()))['neutral'])}× to measure natural variation. "
             "A change counts as **detectable** if it exceeds 2× the neutral standard deviation. "
             "✅ = detectable change in the expected direction, ❌ = expected change not detected, "
             "⚠️ = detectable change in the *opposite* direction.\n"]

    summary: dict[str, list[int]] = {t: [0, 0] for t in EXPECT}  # passes, checks
    detail = []
    for spk, v in by_voice.items():
        neu = v["neutral"]
        base = {m: st.mean([r[m] for r in neu if r.get(m) is not None]) for m in METRICS
                if any(r.get(m) is not None for r in neu)}
        noise = {m: (st.stdev([r[m] for r in neu if r.get(m) is not None]) if len(neu) > 1 else 0.0)
                 for m in base}
        detail.append(f"\n### `{spk}`\n")
        detail.append("Neutral: " + ", ".join(f"{m} {base[m]:.2f} (±{noise[m]:.2f})" for m in base) + "\n")
        detail.append("| Tag | Δ duration (s) | Δ loudness (dB) | Δ pitch (Hz) | Δ pitch spread (Hz) | Δ voiced | CER | Verdict |")
        detail.append("|---|---:|---:|---:|---:|---:|---:|---|")
        for tag, r in v["tags"].items():
            d = {m: (r[m] - base[m]) if r.get(m) is not None and m in base else None for m in METRICS}
            verdicts = []
            for m, sign in EXPECT[tag].items():
                if d.get(m) is None:
                    continue
                thr = max(2 * noise.get(m, 0), {"duration_s": .15, "rms_dbfs": 1.0, "f0_median_hz": 8,
                                                "f0_iqr_hz": 8, "voiced_ratio": .05}.get(m, 0))
                summary[tag][1] += 1
                if d[m] * sign > thr:
                    summary[tag][0] += 1
                    verdicts.append(f"✅ {m}")
                elif d[m] * sign < -thr:
                    verdicts.append(f"⚠️ {m}")
                else:
                    verdicts.append(f"❌ {m}")
            detail.append(f"| {tag} | {_fmt(d['duration_s'], 2)} | {_fmt(d['rms_dbfs'])} | {_fmt(d['f0_median_hz'], 0)} | "
                          f"{_fmt(d['f0_iqr_hz'], 0)} | {_fmt(d['voiced_ratio'], 2)} | {r.get('cer', '–')} | "
                          f"{' '.join(verdicts)} |")

    lines.append("## Summary (all voices)\n")
    lines.append("| Tag | Expected | Checks passed |")
    lines.append("|---|---|---:|")
    for tag, (p, n) in summary.items():
        exp = ", ".join(f"{m.replace('_', ' ')} {'↑' if s > 0 else '↓'}" for m, s in EXPECT[tag].items())
        lines.append(f"| {tag} | {exp} | {p}/{n} |")
    lines += ["\n## Per voice"] + detail
    path = run_dir / "report.md"
    path.write_text("\n".join(lines) + "\n")
    return path


# ------------------------------------------------------------------------- params
PARAM_GRID = {
    "pace": [0.5, 0.75, 1.0, 1.5, 2.0],
    "pitch": [-0.5, -0.25, 0.0, 0.25, 0.5],
    "loudness": [0.5, 1.0, 1.5, 2.0, 2.5],
}


def exp_params(sv: Sarvam) -> Path:
    run_dir, audio = _new_run("params")
    jobs, keys = [], []
    for spk, lang, sent in VOICES[:2] + VOICES[2:3]:
        for p, vals in PARAM_GRID.items():
            for val in vals:
                keys.append((spk, p, val))
                jobs.append((_synth, (sv, sent, lang, spk, audio / f"{spk}__{p}_{val}.wav"), {p: val}))
    print(f"params experiment: {len(jobs)} TTS calls")
    rows = _run_jobs(jobs)
    for (spk, p, val), row in zip(keys, rows):
        row.update({"param": p, "value": val})
    (run_dir / "results.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")

    lines = ["# Do audio parameters do what they say?\n",
             "Expected: duration ∝ 1/pace; pitch shifts F0; loudness scales amplitude "
             "(×2.5 ≈ +8 dB). Ratios are relative to the default value (1.0 / 0.0 / 1.0).\n"]
    for spk in dict.fromkeys(k[0] for k in keys):
        lines.append(f"\n### `{spk}`\n")
        lines.append("| Param | Value | Duration (s) | ×dur vs default | Expected ×dur | Pitch (Hz) | Loudness (dB) | Peak (dB) | Clipping % | CER |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for p in PARAM_GRID:
            rs = {r["value"]: r for (s, pp, _), r in zip(keys, rows) if s == spk and pp == p and r.get("status") == 200}
            ref = rs.get(1.0 if p != "pitch" else 0.0)
            for val, r in sorted(rs.items()):
                ratio = r["duration_s"] / ref["duration_s"] if ref else None
                expd = f"{1 / val:.2f}" if p == "pace" else "1.00"
                f0 = r.get("f0_median_hz")
                lines.append(f"| {p} | {val} | {r['duration_s']:.2f} | {ratio:.2f} | {expd} | "
                             f"{f0:.0f} | {r['rms_dbfs']:.1f} | {r['peak_dbfs']:.1f} | {r['clipping_pct']:.2f} | "
                             f"{r.get('cer', '–')} |" if f0 else
                             f"| {p} | {val} | {r['duration_s']:.2f} | {ratio:.2f} | {expd} | – | {r['rms_dbfs']:.1f} | "
                             f"{r['peak_dbfs']:.1f} | {r['clipping_pct']:.2f} | {r.get('cer', '–')} |")
    path = run_dir / "report.md"
    path.write_text("\n".join(lines) + "\n")
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", choices=["tags", "params"])
    ap.add_argument("--repeats", type=int, default=3, help="neutral repeats per voice (tags)")
    args = ap.parse_args()
    sv = Sarvam()
    path = exp_tags(sv, args.repeats) if args.experiment == "tags" else exp_params(sv)
    print(f"→ {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
