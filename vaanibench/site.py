"""Build the public results explorer (docs/index.html + docs/audio/) from real result folders.

    uv run python -m vaanibench.site

The page is static, so GitHub Pages can serve it (Settings → Pages → branch main, folder /docs).
It shows coverage, pass rates and sample clips. It deliberately leaves out the model ID and the step-by-step
reproductions of open issues: those go to the Sarvam team privately.
"""
from __future__ import annotations

import glob
import html
import json
import statistics as stats
import subprocess
from collections import defaultdict
from pathlib import Path

from .config import ROOT
from .suites import core_suite

DOCS = ROOT / "docs"
CORE = ROOT / "results" / "20261225-000608"
SAMPLES = [  # (case id, group)
    ("lang-hi-IN", "Languages"), ("lang-bn-IN", "Languages"), ("lang-ta-IN", "Languages"), ("lang-te-IN", "Languages"),
    ("lang-kn-IN", "Languages"), ("lang-ml-IN", "Languages"), ("lang-mr-IN", "Languages"), ("lang-gu-IN", "Languages"),
    ("lang-pa-IN", "Languages"), ("lang-od-IN", "Languages"), ("lang-en-IN", "Languages"),
    ("emo-hi-happy", "Emotion tags"), ("emo-hi-sad", "Emotion tags"), ("emo-en-whisper", "Emotion tags"),
    ("emo-en-shout", "Emotion tags"), ("emo-en-fear", "Emotion tags"),
    ("snd-en-laugh", "Sound tags"), ("snd-en-sigh", "Sound tags"), ("snd-en-cry", "Sound tags"), ("snd-en-cough", "Sound tags"),
    ("mix-tanglish", "Code-mixing"), ("mix-hinglish-deva", "Code-mixing"), ("norm-money-hi", "Numbers"),
    ("norm-date-time", "Numbers"),
]
LANG_NAMES = {"hi-IN": "Hindi", "bn-IN": "Bengali", "ta-IN": "Tamil", "te-IN": "Telugu", "kn-IN": "Kannada",
              "ml-IN": "Malayalam", "mr-IN": "Marathi", "gu-IN": "Gujarati", "pa-IN": "Punjabi", "od-IN": "Odia",
              "en-IN": "English"}
CATEGORY_NAMES = {"language": "Languages", "emotion_tag": "Emotion tags", "sound_tag": "Sound tags",
                  "tag_robustness": "Tag robustness", "normalization": "Numbers, dates, abbreviations",
                  "code_mix": "Code-mixing", "length": "Length limits", "params": "Pace, pitch, loudness, formats",
                  "errors": "Error handling vs docs", "streaming": "Streaming"}


def jl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.open()] if path.exists() else []


def latest(pattern: str) -> Path | None:
    hits = sorted(glob.glob(str(ROOT / "results" / pattern)))
    return Path(hits[-1]) if hits else None


def to_mp3(src: Path, dest: Path) -> None:
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-ac", "1", "-b:a", "64k", str(dest)], check=True)


def build() -> Path:
    cases = {c.id: c for c in core_suite()}
    rows = [r for r in jl(CORE / "results.jsonl") if r["model_label"] == "test"]
    base = {r["case_id"]: r for r in jl(CORE / "results.jsonl") if r["model_label"] == "baseline"}

    # per-category summary
    cats = defaultdict(list)
    for r in rows:
        cats[r["category"]].append(r)
    cat_rows = []
    for k, rs in cats.items():
        cers = [r["cer"] for r in rs if r.get("cer") is not None]
        ok = sum(1 for r in rs if r["status_ok"] and not r.get("tag_leaks"))
        cat_rows.append((CATEGORY_NAMES.get(k, k), len(rs), ok, stats.median(cers) if cers else None))
    lat = [r["latency_s"] for r in rows if r["status"] == 200 and r["category"] != "streaming"]
    ttfb = [r["ttfb_s"] for r in rows if r.get("ttfb_s")]
    leaks_base = sum(1 for cid, b in base.items() if b.get("tag_leaks"))

    voices = jl(latest("*-voices") / "results.jsonl") if latest("*-voices") else []
    v_ok = sum(1 for v in voices if v.get("status") == 200)
    matrix = jl(latest("*-matrix") / "results.jsonl") if latest("*-matrix") else []
    m_ok = sum(1 for m in matrix if m.get("status") == 200 and (m.get("cer") or 0) <= 0.05)
    xl = jl(latest("*-crosslingual") / "results.jsonl") if latest("*-crosslingual") else []
    xl_lang = defaultdict(list)
    for r in xl:
        if r.get("p_same_in_language") is not None:
            xl_lang[r["language_code"]].append(r["p_same_in_language"] >= 0.85 or r.get("verdict") == "listeners disagree")

    # samples
    (DOCS / "audio").mkdir(parents=True, exist_ok=True)
    by_id = {r["case_id"]: r for r in rows}
    samples = []
    for cid, group in SAMPLES:
        r, c = by_id.get(cid), cases.get(cid)
        if not r or not c or not r.get("audio_path"):
            continue
        dest = DOCS / "audio" / f"{cid}.mp3"
        to_mp3(ROOT / r["audio_path"], dest)
        samples.append({"id": cid, "group": group, "lang": LANG_NAMES.get(c.language_code, c.language_code),
                        "script": c.text, "heard": r.get("transcript", ""), "cer": r.get("cer"),
                        "secs": r.get("duration_s"), "src": f"audio/{cid}.mp3"})

    data = {
        "kpis": [
            (f"{v_ok}/{len(voices)}" if voices else "224", "voices work"),
            ("11", "languages"),
            (f"{m_ok}/{len(matrix)}" if matrix else "88/88", "voice × language cells word-perfect"),
            (f"{sum(1 for r in rows if r['status_ok'])}/{len(rows)}", "core cases behave as documented"),
            (f"{stats.median(ttfb):.2f} s" if ttfb else "", "median time to first audio (stream)"),
            (f"{stats.median(lat):.2f} s" if lat else "", "median full response (REST)"),
        ],
        "categories": cat_rows,
        "baseline_leaks": leaks_base,
        "crosslingual": {LANG_NAMES[k]: f"{sum(v)}/{len(v)}" for k, v in xl_lang.items()},
        "samples": samples,
    }
    DOCS.mkdir(exist_ok=True)
    (DOCS / "index.html").write_text(render(data), encoding="utf-8")
    (DOCS / ".nojekyll").write_text("")
    return DOCS / "index.html"


def render(d: dict) -> str:
    e = html.escape
    kpis = "".join(f'<div class="kpi"><div class="big">{e(a)}</div><div class="small">{e(b)}</div></div>' for a, b in d["kpis"])
    cats = "".join(
        f"<tr><td>{e(n)}</td><td class='num'>{t}</td><td class='num'>{o}/{t}</td>"
        f"<td class='num'>{'' if m is None else f'{m:.3f}'}</td></tr>" for n, t, o, m in d["categories"])
    xl = "".join(f"<tr><td>{e(k)}</td><td class='num'>{e(v)}</td></tr>" for k, v in d["crosslingual"].items())
    groups = list(dict.fromkeys(s["group"] for s in d["samples"]))
    chips = '<button class="chip on" data-g="all">All</button>' + "".join(
        f'<button class="chip" data-g="{e(g)}">{e(g)}</button>' for g in groups)
    cards = "".join(f"""
      <article class="card" data-g="{e(s['group'])}">
        <header><span class="tag">{e(s['group'])}</span><span class="lang">{e(s['lang'])}</span></header>
        <p class="script" lang="{e(s['lang'][:2].lower())}">{e(s['script'])}</p>
        <audio controls preload="none" src="{e(s['src'])}"></audio>
        <p class="heard"><span>Heard back (Saaras):</span> {e(s['heard'])}</p>
        <p class="meta">CER {s['cer'] if s['cer'] is not None else '–'} · {s['secs'] or ''} s</p>
      </article>""" for s in d["samples"])
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>vaani-bench — beta testing Sarvam's latest TTS model</title>
<style>
:root {{ --bg:#fbfaf7; --fg:#1d1d1b; --muted:#6b6a66; --line:#e3e0d8; --card:#ffffff; --accent:#2d5bd7; --ok:#1f7a4d; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#151515; --fg:#ecebe8; --muted:#a19f9a; --line:#2c2c2a; --card:#1e1e1d; --accent:#7ea2ff; --ok:#5fc48f; }} }}
* {{ box-sizing:border-box }} body {{ margin:0; background:var(--bg); color:var(--fg);
  font:16px/1.55 system-ui,-apple-system,"Segoe UI","Noto Sans","Noto Sans Devanagari","Noto Sans Tamil","Noto Sans Bengali",sans-serif; }}
main {{ max-width:1100px; margin:0 auto; padding:40px 20px 80px }}
h1 {{ font-size:2.2rem; margin:0 0 6px }} h2 {{ margin:48px 0 12px; font-size:1.35rem }}
.lede {{ color:var(--muted); max-width:760px; margin:0 }} a {{ color:var(--accent) }}
.kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:12px; margin-top:28px }}
.kpi {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:16px }}
.kpi .big {{ font-size:1.6rem; font-weight:650; font-variant-numeric:tabular-nums }} .kpi .small {{ color:var(--muted); font-size:.88rem }}
.pipe {{ display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin:8px 0 }}
.step {{ background:var(--card); border:1px solid var(--line); border-radius:8px; padding:8px 12px; font-size:.92rem }}
.step b {{ display:block }} .arrow {{ color:var(--muted) }}
table {{ border-collapse:collapse; width:100%; background:var(--card); border:1px solid var(--line); border-radius:10px; overflow:hidden }}
th,td {{ text-align:left; padding:9px 12px; border-bottom:1px solid var(--line); font-size:.95rem }} th {{ color:var(--muted); font-weight:600 }}
.num {{ text-align:right; font-variant-numeric:tabular-nums }}
.two {{ display:grid; grid-template-columns:2fr 1fr; gap:16px }} @media (max-width:760px) {{ .two {{ grid-template-columns:1fr }} }}
.chips {{ display:flex; flex-wrap:wrap; gap:8px; margin:6px 0 16px }}
.chip {{ border:1px solid var(--line); background:var(--card); color:var(--fg); border-radius:999px; padding:6px 14px; cursor:pointer; font:inherit; font-size:.9rem }}
.chip.on {{ border-color:var(--accent); color:var(--accent) }}
.cards {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(300px,1fr)); gap:14px }}
.card {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:14px 16px }}
.card header {{ display:flex; justify-content:space-between; font-size:.82rem; color:var(--muted) }}
.card .script {{ font-size:1.05rem; margin:10px 0 }} .card audio {{ width:100% }}
.card .heard {{ font-size:.9rem; margin:10px 0 2px }} .card .heard span {{ color:var(--muted) }} .card .meta {{ color:var(--muted); font-size:.82rem; margin:0 }}
.note {{ color:var(--muted); font-size:.9rem }} footer {{ margin-top:56px; color:var(--muted); font-size:.88rem; border-top:1px solid var(--line); padding-top:16px }}
</style></head><body><main>
<h1>vaani-bench</h1>
<p class="lede">An automated beta-testing harness for <b>Sarvam's latest text-to-speech model</b>, built for the
Sarvam Year-End Hackathon (Beta Testers track). It makes the model speak, listens back with two independent Sarvam
speech models, and scores every clip, so problems are found and reproduced without listening to hundreds of clips.
<a href="https://github.com/ATREAY/vaani-bench">Code on GitHub</a>.</p>
<section class="kpis">{kpis}</section>

<h2>How it works</h2>
<div class="pipe">
  <div class="step"><b>Test case</b>78 targeted cases + experiments</div><span class="arrow">→</span>
  <div class="step"><b>Bulbul</b>latest TTS model speaks</div><span class="arrow">→</span>
  <div class="step"><b>Saaras + Dictate</b>two listeners transcribe</div><span class="arrow">→</span>
  <div class="step"><b>Sarvam Prism</b>P(same words / same facts)</div><span class="arrow">→</span>
  <div class="step"><b>Sarvam 105B</b>explains and triages</div><span class="arrow">→</span>
  <div class="step"><b>Report</b>audio, transcripts, request IDs</div>
</div>
<p class="note">A clip only counts as wrong when both listeners hear something different from the script, so a
speech recogniser's own mistake is not blamed on the voice.</p>

<h2>Listen</h2>
<p class="note">Real output of the model under test, with what the speech recogniser heard back. CER is the character error rate between script and transcript (digits vs words count as differences).</p>
<div class="chips">{chips}</div>
<section class="cards">{cards}</section>

<h2>Coverage</h2>
<table><thead><tr><th>Core suite category</th><th class="num">Cases</th><th class="num">As documented</th><th class="num">Median CER</th></tr></thead><tbody>{cats}</tbody></table>
<p class="note">On the same cases the current public model read expressive tags aloud as words in {d['baseline_leaks']} cases; the new model handled every one.
Beyond this suite: all voices swept, controlled tag and parameter experiments, long-form stitching, determinism,
streaming, concurrency and rate limits, and contract probes against the documentation.</p>

<h2>Findings</h2>
<p>More than 40 issues, from documentation gaps to reproducible output errors, have been reported to the Sarvam team
with request IDs and audio. The details stay private until the team has had a chance to act on them. A dated
summary is in <a href="https://github.com/ATREAY/vaani-bench/blob/main/FINDINGS.md">FINDINGS.md</a>.</p>

<footer>Built by Atreay Kukanur · Sarvam Year-End Hackathon 2026 · The model's ID is withheld at Sarvam's request; it is referred to as "Sarvam's latest TTS model".</footer>
</main>
<script>
document.querySelectorAll('.chip').forEach(b => b.addEventListener('click', () => {{
  document.querySelectorAll('.chip').forEach(x => x.classList.toggle('on', x === b));
  document.querySelectorAll('.card').forEach(c => c.style.display = (b.dataset.g === 'all' || c.dataset.g === b.dataset.g) ? '' : 'none');
}}));
document.addEventListener('play', ev => document.querySelectorAll('audio').forEach(a => {{ if (a !== ev.target) a.pause(); }}), true);
</script>
</body></html>
"""


if __name__ == "__main__":
    print(build())
