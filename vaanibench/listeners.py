"""Two-listener confirmation: re-check suspicious clips with Saaras AND Sarvam Dictate.

A finding like "the model added words that aren't in the script" is only as strong as the listener that heard it.
This study re-transcribes every saved clip from a set of folders with two independent Sarvam speech models and
asks Sarvam Prism whether each transcript means the same as the script. No new speech is generated.

    uv run python -m vaanibench.listeners                       # default folders (cloning babble, WebSocket, flagged core cases)
    uv run python -m vaanibench.listeners results/<run>/        # any run folder with results.jsonl + audio/

Verdict per clip
  both-ok         both listeners heard the script            -> no problem
  both-different  both heard something else                  -> confirmed TTS problem
  split           only one heard something else              -> listener noise, check by ear
"""
from __future__ import annotations

import glob
import json
import sys
from datetime import datetime
from pathlib import Path

from . import metrics
from .clients import Sarvam
from .config import ROOT

# scripts for the clips recorded outside the main runner
CLONE_TEXTS = {
    "Please_kee": ("en-IN", "Please keep your tickets ready."),
    "Your_order": ("en-IN", "Your order has been shipped."),
}
WS_TEXTS = {
    "inline-en_0": ("en-IN", "Your order has been shipped and will arrive on Friday."),
    "inline-en_1": ("en-IN", "Thank you for shopping with us today."),
    "lang-lock_0": ("en-IN", "Good evening, this is your reminder."),
    "lang-lock_1": ("hi-IN", "आपकी अपॉइंटमेंट कल सुबह दस बजे है।"),
}


def clips_from_run(run: Path) -> list[tuple[str, str, str, Path]]:
    """Flagged or high-CER clips from a run folder written by run.py."""
    from .suites import core_suite
    cases = {c.id: c for c in core_suite()}
    out = []
    f = run / "results.jsonl"
    if not f.exists():
        return out
    for line in f.open():
        r = json.loads(line)
        p = r.get("audio_path")
        if not p or not p.endswith(".wav") or r.get("cer") is None:
            continue
        case = cases.get(r.get("case_id"))
        if r["cer"] > 0.05 and case and r.get("model_label", "test") == "test":
            out.append((case.id, case.language_code, case.text, ROOT / p))
    return out


def default_clips() -> list[tuple[str, str, str, Path]]:
    clips = []
    for p in sorted((ROOT / "results/_clone_refs/babble").glob("*.wav")):
        lang, text = CLONE_TEXTS[p.name[:10]]
        clips.append((f"clone-rest/{p.stem}", lang, text, p))
    for p in sorted((ROOT / "results/_clone_refs/ws").glob("*.wav")):
        if p.stem in WS_TEXTS:
            lang, text = WS_TEXTS[p.stem]
            clips.append((f"clone-ws/{p.stem}", lang, text, p))
    core = sorted(glob.glob(str(ROOT / "results/2026*")))
    core = [Path(c) for c in core if (Path(c) / "results.jsonl").exists() and Path(c).name.count("-") == 1]
    if core:
        clips += [(f"core/{cid}", lang, text, p) for cid, lang, text, p in clips_from_run(core[0])]
    return clips


def main() -> None:
    sv = Sarvam()
    clips = []
    for a in sys.argv[1:]:
        clips += clips_from_run(Path(a))
    if not sys.argv[1:]:
        clips = default_clips()
    out = ROOT / "results" / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-listeners")
    out.mkdir(parents=True)
    rows, tally = [], {"both-ok": 0, "both-different": 0, "split": 0}
    for cid, lang, text, path in clips:
        audio = path.read_bytes()
        ref = metrics.strip_tags(text)
        s1 = sv.stt(audio, lang)
        d = sv.dictate(audio, lang)
        row = {"id": cid, "language_code": lang, "text": text,
               "saaras": s1.transcript if s1.ok else None, "dictate": d.get("transcript")}
        verdicts = []
        for who in ("saaras", "dictate"):
            heard = row[who]
            if not heard:
                verdicts.append(None); continue
            c = metrics.cer(ref, heard)
            row[f"{who}_cer"] = round(c, 3)
            p = 1.0 if c <= 0.02 else sv.judge_prism(text, heard, lang).get("p_same")
            row[f"{who}_p_same"] = round(p, 3) if p is not None else None
            verdicts.append(None if p is None else p >= sv.PRISM_THRESHOLD)
        if None in verdicts:
            row["verdict"] = "incomplete"
        else:
            row["verdict"] = "both-ok" if all(verdicts) else ("both-different" if not any(verdicts) else "split")
            tally[row["verdict"]] += 1
        rows.append(row)
        print(f"{row['verdict']:<15} {cid:<34} S:{(row['saaras'] or '')[:55]!r:<58} D:{(row['dictate'] or '')[:55]!r}")
        with open(out / "results.jsonl", "a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    lines = [f"# Two-listener confirmation — {out.name}", "",
             f"{len(rows)} clips: {tally['both-different']} confirmed by both listeners, {tally['split']} split, "
             f"{tally['both-ok']} fine.", "",
             "| Clip | Verdict | Script | Saaras heard | Dictate heard |", "|---|---|---|---|---|"]
    for r in rows:
        cell = lambda s: str(s or "").replace("|", "/")[:90]
        lines.append(f"| {r['id']} | {r['verdict']} | {cell(r['text'])} | {cell(r['saaras'])} | {cell(r['dictate'])} |")
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print(f"\n{tally} → {out / 'report.md'}")


if __name__ == "__main__":
    main()
