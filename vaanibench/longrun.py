"""Longer-running studies, safe to run unattended.

    uv run python -m vaanibench.longrun longform      # >500-char stories: chunk, synthesise, stitch, inspect seams
    uv run python -m vaanibench.longrun determinism   # same request N times: variation, byte-identical outputs
    uv run python -m vaanibench.longrun indic-norm    # numbers/dates/currency read in Indian languages
    uv run python -m vaanibench.longrun soak --hours 3 --every-min 10   # latency & errors over time
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import statistics as st
import time
import wave
from datetime import datetime
from pathlib import Path

import numpy as np

from . import metrics
from .analysis import analyze, load_wav
from .clients import Sarvam
from .config import ROOT

LIMIT = 500


def _run_dir(name: str) -> Path:
    d = ROOT / "results" / f"{datetime.now():%Y%m%d-%H%M%S}-{name}"
    (d / "audio").mkdir(parents=True)
    return d


def _redact(sv: Sarvam, s: str) -> str:
    return s.replace(sv.s.tts_model, "<model>") if s else s


def _write(run_dir: Path, rows: list[dict], lines: list[str]) -> Path:
    default = lambda o: o.item() if hasattr(o, "item") else str(o)  # numpy scalars
    (run_dir / "results.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False, default=default) for r in rows) + "\n")
    p = run_dir / "report.md"
    p.write_text("\n".join(lines) + "\n")
    print(f"→ {p.relative_to(ROOT)}", flush=True)
    return p


# ----------------------------------------------------------------------- long-form
STORIES = [
    ("en-IN", "shubh_en_audiobook", (
        "<happy>It was the first day of the monsoon, and the whole village had gathered by the river. "
        "Children ran between the stalls, laughing, while the old banyan tree swayed in the wind. [LAUGH] "
        "Meera had waited all year for this festival. She held her grandmother's hand and pointed at the boats. "
        "<sad>But her grandmother was quiet. This would be her last festival in the village, because the family "
        "was moving to the city next week. Meera did not understand why people had to leave places they loved. [SIGH] "
        "<fear>Suddenly, thunder cracked across the sky. The river began to rise, faster than anyone expected. "
        "People shouted and grabbed their children. Meera felt her grandmother's grip tighten. "
        "<whisper>Stay close to me, her grandmother said softly. Whatever happens, do not let go. "
        "<happy>An hour later, the rain stopped as quickly as it had started. The boats were safe, the stalls were "
        "wet, and everyone was laughing again. [LAUGH] Meera looked up at her grandmother and smiled. "
        "Some places, she thought, stay with you even after you leave them.")),
    ("hi-IN", "shubh_hi_stories_dramatic", (
        "<happy>गाँव में आज मेले का दिन था। चारों तरफ़ रंग-बिरंगी दुकानें सजी थीं और बच्चे झूलों पर खिलखिला रहे थे। [LAUGH] "
        "रामू अपनी दादी के साथ मेले में घूम रहा था। उसने जलेबी खाई, गुब्बारे ख़रीदे और जादूगर का खेल देखा। "
        "<sad>लेकिन दादी आज कुछ चुप-चुप थीं। अगले हफ़्ते पूरा परिवार शहर जाने वाला था, और यह उनका गाँव में आख़िरी मेला था। "
        "रामू समझ नहीं पा रहा था कि लोग अपनी प्यारी जगह क्यों छोड़ देते हैं। [SIGH] "
        "<fear>तभी अचानक आसमान में ज़ोर से बिजली कड़की। तेज़ हवा चलने लगी और दुकानों के तंबू उड़ने लगे। "
        "लोग इधर-उधर भागने लगे। रामू ने दादी का हाथ कसकर पकड़ लिया। "
        "<whisper>दादी ने धीरे से कहा, डरो मत बेटा, मैं तुम्हारे साथ हूँ। "
        "<happy>थोड़ी देर बाद बारिश रुक गई और आसमान में इंद्रधनुष निकल आया। सब फिर से हँसने लगे। [LAUGH] "
        "रामू ने सोचा, कुछ जगहें दिल में हमेशा रहती हैं, चाहे हम कहीं भी चले जाएँ।")),
]

EMO_RE = re.compile(r"<(happy|sad|angry|fear|confused|lust|whisper|shout)>")


def chunk_text(text: str, limit: int = LIMIT) -> list[str]:
    """Split at sentence boundaries; re-apply the active emotion tag at the start of each chunk (per docs)."""
    sents = re.split(r"(?<=[.!?।])\s+", text.strip())
    own_tag = re.compile(r"^(?:\[[A-Za-z]+\]\s*)*<")  # sentence opens with its own emotion tag

    def lead(s: str) -> str:
        return s if not active or own_tag.match(s) else f"<{active}>" + s

    chunks, cur, active = [], "", ""
    for s in sents:
        m = EMO_RE.findall(s)
        candidate = (cur + " " + s).strip() if cur else lead(s)
        if len(candidate) > limit and cur:
            chunks.append(cur)
            cur = lead(s)
        else:
            cur = candidate
        if m:
            active = m[-1]
    if cur:
        chunks.append(cur)
    return chunks


def _seam(a: np.ndarray, b: np.ndarray, sr: int, win: float = 0.3) -> dict:
    """Compare the speech just before and just after a join (skipping silence)."""
    def edge(x, from_end):
        thr = 10 ** (-45 / 20)
        idx = np.flatnonzero(np.abs(x) > thr)
        if not len(idx):
            return x[:0], 0.0
        if from_end:
            end = idx[-1]
            sil = (len(x) - 1 - end) / sr
            return x[max(0, end - int(win * sr)):end], sil
        start = idx[0]
        return x[start:start + int(win * sr)], start / sr
    ea, sil_a = edge(a, True)
    eb, sil_b = edge(b, False)
    rms = lambda x: float(20 * np.log10(np.sqrt((x ** 2).mean()) + 1e-9)) if len(x) else None
    ra, rb = rms(ea), rms(eb)
    return {"gap_s": round(float(sil_a + sil_b), 3), "loud_before_db": ra and round(ra, 1), "loud_after_db": rb and round(rb, 1),
            "loud_jump_db": round(rb - ra, 1) if ra is not None and rb is not None else None}


def exp_longform(sv: Sarvam) -> Path:
    run_dir = _run_dir("longform")
    rows, lines = [], ["# Long-form: chunk → synthesise → stitch\n",
                       f"Stories longer than the {LIMIT}-character limit, split at sentence boundaries "
                       "(emotion tag re-applied per chunk, as the docs recommend), synthesised chunk by chunk and joined. "
                       "Each join is checked for silence gaps and loudness jumps.\n"]
    for lang, spk, story in STORIES:
        chunks = chunk_text(story)
        pcm, sr, chunk_rows = [], None, []
        for i, c in enumerate(chunks):
            r = sv.tts(c, lang, speaker=spk)
            row = {"lang": lang, "speaker": spk, "chunk": i, "chars": len(c), "status": r.status,
                   "error": _redact(sv, r.error), "warnings": [_redact(sv, str(w)) for w in r.warnings]}
            if r.ok:
                x, sr = load_wav(r.audio)
                pcm.append(x)
                (run_dir / "audio" / f"{lang}_chunk{i}.wav").write_bytes(r.audio)
                row.update(analyze(r.audio).to_dict())
                s = sv.stt(r.audio, lang)
                if s.ok:
                    row["cer"] = round(metrics.cer(metrics.strip_tags(c), s.transcript), 3)
                    row["missing_words"] = metrics.word_diff(metrics.strip_tags(c), s.transcript)["missing"][:15]
            chunk_rows.append(row)
        seams = [_seam(pcm[i], pcm[i + 1], sr) for i in range(len(pcm) - 1)] if sr else []
        if pcm:
            joined = np.concatenate(pcm)
            buf = io.BytesIO()
            with wave.open(buf, "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
                w.writeframes((np.clip(joined, -1, 1) * 32767).astype("<i2").tobytes())
            (run_dir / "audio" / f"{lang}_full.wav").write_bytes(buf.getvalue())
        rows += chunk_rows + [{"lang": lang, "seam": i, **s} for i, s in enumerate(seams)]
        lines += [f"\n## {lang} · `{spk}` · {len(story)} chars → {len(chunks)} chunks\n",
                  "| Chunk | Chars | Status | Duration (s) | Loudness (dB) | Pitch (Hz) | CER | Words not heard | Warnings |",
                  "|---:|---:|---:|---:|---:|---:|---:|---|---|"]
        for r in chunk_rows:
            lines.append(f"| {r['chunk']} | {r['chars']} | {r['status']} | {r.get('duration_s', '–')} | "
                         f"{r.get('rms_dbfs', '–')} | {r.get('f0_median_hz', '–')} | {r.get('cer', '–')} | "
                         f"{' '.join(r.get('missing_words', []))[:60]} | {'; '.join(r['warnings'])[:60]} |")
        # Sentence endings are naturally softer than beginnings, so edge loudness is shown for reference only;
        # voice drift is judged on whole-chunk loudness and pitch.
        ok_rows = [r for r in chunk_rows if r.get("rms_dbfs") is not None]
        lines += ["", "| Join | Gap (s) | Edge loudness before → after (dB) | Chunk loudness drift (dB) | Chunk pitch drift (%) | Flag |",
                  "|---:|---:|---|---:|---:|---|"]
        for i, s in enumerate(seams):
            a, b = (ok_rows[i], ok_rows[i + 1]) if i + 1 < len(ok_rows) else (None, None)
            dl = round(b["rms_dbfs"] - a["rms_dbfs"], 1) if a else None
            dp = (round(100 * (b["f0_median_hz"] - a["f0_median_hz"]) / a["f0_median_hz"], 1)
                  if a and a.get("f0_median_hz") and b.get("f0_median_hz") else None)
            s.update(chunk_loud_drift_db=dl, chunk_pitch_drift_pct=dp)
            flag = []
            if s["gap_s"] > 1.2:
                flag.append("long pause")
            if s["gap_s"] < 0.05:
                flag.append("no pause (words may run together)")
            if dl is not None and abs(dl) > 3:
                flag.append("loudness drift")
            if dp is not None and abs(dp) > 15:
                flag.append("pitch drift (voice may sound different)")
            lines.append(f"| {i}→{i + 1} | {s['gap_s']} | {s['loud_before_db']} → {s['loud_after_db']} | "
                         f"{dl} | {dp} | {', '.join(flag) or 'ok'} |")
        lines.append(f"\nStitched audio: `results/{run_dir.name}/audio/{lang}_full.wav`")
    return _write(run_dir, rows, lines)


# --------------------------------------------------------------------- determinism
DET_CASES = [
    ("en-IN", "aparna_en_companion", "The quick brown fox jumps over the lazy dog near the riverbank."),
    ("hi-IN", "ritu_hi_conversation", "आज शाम को हम सब मिलकर खाना खाएँगे और पुरानी बातें याद करेंगे।"),
    ("ta-IN", "gokul_ta_narration", "இன்று மாலை நாம் அனைவரும் சேர்ந்து உணவு சாப்பிடுவோம்."),
    ("en-IN", "aparna_en_companion", "<happy>I got the job! [LAUGH] I still can't believe it."),
]


def exp_determinism(sv: Sarvam, n: int) -> Path:
    run_dir = _run_dir("determinism")
    rows = []
    lines = ["# Determinism: identical requests repeated\n",
             f"Each request sent {n}× with identical parameters (sequentially, a few seconds apart).\n",
             "| Case | Lang | Runs OK | Duration mean (s) | SD (s) | CV % | Min–max (s) | Unique audio hashes | CER mean | CER max |",
             "|---|---|---:|---:|---:|---:|---|---:|---:|---:|"]
    for ci, (lang, spk, text) in enumerate(DET_CASES):
        durs, hashes, cers = [], [], []
        for k in range(n):
            r = sv.tts(text, lang, speaker=spk)
            row = {"case": ci, "lang": lang, "speaker": spk, "run": k, "status": r.status,
                   "error": _redact(sv, r.error), "latency_s": round(r.latency_s, 3)}
            if r.ok:
                h = hashlib.sha256(r.audio).hexdigest()[:16]
                row.update(sha=h, duration_s=r.duration_s)
                durs.append(r.duration_s); hashes.append(h)
                s = sv.stt(r.audio, lang)
                if s.ok:
                    row["cer"] = round(metrics.cer(metrics.strip_tags(text), s.transcript), 3)
                    cers.append(row["cer"])
                if k < 3:
                    (run_dir / "audio" / f"case{ci}_run{k}.wav").write_bytes(r.audio)
            rows.append(row)
            time.sleep(2)
        if durs:
            sd = st.stdev(durs) if len(durs) > 1 else 0
            lines.append(f"| {ci} `{text[:40]}…` | {lang} | {len(durs)}/{n} | {st.mean(durs):.2f} | {sd:.2f} | "
                         f"{100 * sd / st.mean(durs):.1f} | {min(durs):.2f}–{max(durs):.2f} | {len(set(hashes))}/{len(hashes)} | "
                         f"{st.mean(cers) if cers else float('nan'):.3f} | {max(cers) if cers else float('nan'):.3f} |")
    lines.append("\nUnique hashes < runs would mean byte-identical outputs (caching). CV = coefficient of variation.")
    return _write(run_dir, rows, lines)


# ---------------------------------------------------------------- Indic normalisation
INDIC_NORM = [
    ("hi-IN", "ishita_hi_numbers", "कुल राशि ₹12,45,678.50 है, जो 15 मार्च 2027 तक जमा करनी होगी।"),
    ("hi-IN", "ishita_hi_numbers", "मीटिंग सुबह 9:30 बजे है और 45% लोग आएँगे।"),
    ("hi-IN", "ishita_hi_numbers", "उसका जन्म 1999 में हुआ और वह 3rd क्लास में 1st आया।"),
    ("ta-IN", "gokul_ta_narration", "மொத்தத் தொகை ₹2,500 ஆகும், கடைசி தேதி 10/01/2027."),
    ("ta-IN", "gokul_ta_narration", "கூட்டம் காலை 10:15 மணிக்கு, 80% பேர் வருவார்கள்."),
    ("te-IN", "kavitha_te_narration", "మొత్తం ₹3,750 చెల్లించాలి, చివరి తేదీ 05/02/2027."),
    ("te-IN", "kavitha_te_narration", "సమావేశం ఉదయం 11:45 కి, 60% మంది వస్తారు."),
    ("bn-IN", "arnab_bn_conversation", "মোট টাকা ₹১,২০০ এবং শেষ তারিখ ২০/০১/২০২৭।"),
    ("bn-IN", "arnab_bn_conversation", "মিটিং সকাল ৯:৩০-এ, ৭৫% লোক আসবে।"),
    ("mr-IN", "mrunal_mr_narration", "एकूण रक्कम ₹8,999 आहे, शेवटची तारीख 31/03/2027."),
    ("kn-IN", "suchitra_kn_narration", "ಒಟ್ಟು ಮೊತ್ತ ₹4,321, ಕೊನೆಯ ದಿನಾಂಕ 12/12/2027."),
    ("gu-IN", "bhavik_gu_conversation", "કુલ રકમ ₹6,540 છે, છેલ્લી તારીખ 01/04/2027."),
    ("pa-IN", "harpreet_pa_narration", "ਕੁੱਲ ਰਕਮ ₹7,200 ਹੈ, ਆਖਰੀ ਤਾਰੀਖ 15/05/2027."),
    ("hi-IN", "ishita_hi_numbers", "PNR 4521873690, ट्रेन 12951, सीट B4-32, प्लेटफ़ॉर्म 5."),
    ("en-IN", "ishita_en_numbers", "Flight AI-202 departs at 06:05 from T3; PNR XK7Q2M; fare ₹14,999 incl. 18% GST."),
    ("en-IN", "ishita_en_numbers", "The patient needs 2.5 mg twice daily, i.e. 5 mg/day, for 7–10 days."),
]


def exp_indic_norm(sv: Sarvam) -> Path:
    run_dir = _run_dir("indic-norm")
    rows = []
    lines = ["# Numbers, dates, currency and codes in Indian languages\n",
             "Each sentence is synthesised, transcribed back with Saaras, and judged by Sarvam 105B "
             "(digits vs. spoken numbers count as equivalent; wrong or missing numbers don't).\n",
             "| # | Lang | Status | CER | Judge | Issues | Heard |", "|---:|---|---:|---:|---|---|---|"]
    for i, (lang, spk, text) in enumerate(INDIC_NORM):
        r = sv.tts(text, lang, speaker=spk)
        row = {"i": i, "lang": lang, "text": text, "status": r.status, "error": _redact(sv, r.error),
               "warnings": [_redact(sv, str(w)) for w in r.warnings]}
        if r.ok:
            (run_dir / "audio" / f"{i:02d}_{lang}.wav").write_bytes(r.audio)
            row["duration_s"] = r.duration_s
            s = sv.stt(r.audio, lang)
            if s.ok:
                row["transcript"] = s.transcript
                row["cer"] = round(metrics.cer(text, s.transcript), 3)
                j = sv.judge_equivalence(text, s.transcript, lang)
                row["judge_equivalent"], row["judge_issues"] = j["equivalent"], j["issues"]
        rows.append(row)
        verdict = {True: "✅ same", False: "❌ differs", None: "–"}[row.get("judge_equivalent")]
        lines.append(f"| {i} | {lang} | {row['status']} | {row.get('cer', '–')} | {verdict} | "
                     f"{'; '.join(row.get('judge_issues') or [])[:110]} | {row.get('transcript', row.get('error', ''))[:90]} |")
    return _write(run_dir, rows, lines)


# --------------------------------------------------------------------------- soak
SOAK = [("en-IN", "aparna_en_companion", "Checking latency and reliability over time."),
        ("hi-IN", "ritu_hi_conversation", "समय के साथ गति और विश्वसनीयता की जाँच।")]


def exp_soak(sv: Sarvam, hours: float, every_min: float) -> Path:
    run_dir = _run_dir("soak")
    rows = []
    end = time.time() + hours * 3600
    rounds = 0
    while time.time() < end:
        t_round = time.time()
        for lang, spk, text in SOAK:
            for mode in ("rest", "stream"):
                fn = sv.tts if mode == "rest" else sv.tts_stream
                kw = {} if mode == "rest" else {"output_audio_codec": "wav"}
                r = fn(text, lang, speaker=spk, **kw)
                rows.append({"t": datetime.now().isoformat(timespec="seconds"), "lang": lang, "mode": mode,
                             "status": r.status, "latency_s": round(r.latency_s, 3),
                             "ttfb_s": round(r.ttfb_s, 3) if r.ttfb_s else None,
                             "error": _redact(sv, r.error)[:150]})
        rounds += 1
        (run_dir / "results.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")  # save progress
        print(f"soak round {rounds} done", flush=True)
        time.sleep(max(0, every_min * 60 - (time.time() - t_round)))

    lines = ["# Soak test: latency and errors over time\n",
             f"{rounds} rounds, every {every_min:g} min for {hours:g} h; each round = 2 languages × (REST + stream).\n",
             "| Round start | REST en (s) | REST hi (s) | Stream TTFB en (s) | Stream TTFB hi (s) | Errors |",
             "|---|---:|---:|---:|---:|---|"]
    for k in range(rounds):
        rs = rows[k * 4:(k + 1) * 4]
        get = lambda lang, mode, key: next((r[key] for r in rs if r["lang"] == lang and r["mode"] == mode), None)
        errs = [f"{r['mode']}/{r['lang']} {r['status']}" for r in rs if r["status"] != 200]
        fmt = lambda v: "–" if v is None else f"{v:.2f}"
        lines.append(f"| {rs[0]['t'] if rs else '–'} | {fmt(get('en-IN', 'rest', 'latency_s'))} | {fmt(get('hi-IN', 'rest', 'latency_s'))} | "
                     f"{fmt(get('en-IN', 'stream', 'ttfb_s'))} | {fmt(get('hi-IN', 'stream', 'ttfb_s'))} | {', '.join(errs) or '–'} |")
    ok = [r for r in rows if r["status"] == 200]
    rest = [r["latency_s"] for r in ok if r["mode"] == "rest"]
    tt = [r["ttfb_s"] for r in ok if r["ttfb_s"]]
    lines += ["", f"- Success rate: **{len(ok)}/{len(rows)}**",
              f"- REST latency median / max: **{st.median(rest):.2f} / {max(rest):.2f} s**" if rest else "",
              f"- Stream TTFB median / max: **{st.median(tt):.2f} / {max(tt):.2f} s**" if tt else ""]
    return _write(run_dir, rows, lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("study", choices=["longform", "determinism", "indic-norm", "soak"])
    ap.add_argument("--n", type=int, default=8, help="repeats (determinism)")
    ap.add_argument("--hours", type=float, default=3)
    ap.add_argument("--every-min", type=float, default=10)
    a = ap.parse_args()
    sv = Sarvam()
    {"longform": lambda: exp_longform(sv), "determinism": lambda: exp_determinism(sv, a.n),
     "indic-norm": lambda: exp_indic_norm(sv), "soak": lambda: exp_soak(sv, a.hours, a.every_min)}[a.study]()


if __name__ == "__main__":
    main()
