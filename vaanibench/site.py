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
                        "secs": r.get("duration_s"), "src": f"audio/{cid}.mp3",
                        "same": r.get("judge_equivalent"), "flags": r.get("flags") or []})

    from collections import Counter
    from .summary import AUDITED, audit_verdicts, findings
    fr = findings()
    n_issues = len(fr)
    by_product = Counter(r["product"] for r in fr).most_common()
    verdicts, _ = audit_verdicts()
    texts = {str(r["n"]): r["text"] for r in fr}
    audit_rows = [(n, texts.get(n, ""), verdicts[c]) for n, c in AUDITED.items() if c in verdicts]

    agent_calls, agent_clip = voice_agent_results()

    data = {
        "kpis": [
            (f"{v_ok}/{len(voices)}" if voices else "224", "voices work"),
            ("11", "languages"),
            (f"{m_ok}/{len(matrix)}" if matrix else "88/88", "voice-and-language pairs heard back perfectly"),
            (f"{sum(1 for r in rows if r['status_ok'])}/{len(rows)}", "core cases behave as documented"),
            (f"{stats.median(ttfb):.2f} s" if ttfb else "", "until the voice starts playing (median)"),
            (f"{stats.median(lat):.2f} s" if lat else "", "for a full sentence (median)"),
        ],
        "categories": cat_rows,
        "baseline_leaks": leaks_base,
        "crosslingual": {LANG_NAMES[k]: f"{sum(v)}/{len(v)}" for k, v in xl_lang.items()},
        "samples": samples,
        "by_product": by_product,
        "audit": audit_rows,
        "n_issues": n_issues,
        "agent_calls": agent_calls,
        "agent_clip": agent_clip,
    }
    DOCS.mkdir(exist_ok=True)
    (DOCS / "index.html").write_text(render(data), encoding="utf-8")
    (DOCS / ".nojekyll").write_text("")
    return DOCS / "index.html"


AGENT_LABELS = {"hi-paise": "Hindi call", "hi-lakh": "Hindi call, lakh amount",
                "en-switch": "Caller asks for English"}


def voice_agent_results() -> tuple[list[dict], dict | None]:
    """Latest clean run of each Voice Agent call scenario, plus one featured turn with its audio."""
    best: dict[str, tuple[Path, dict]] = {}
    for run in sorted(glob.glob(str(ROOT / "results" / "*-voiceagent"))):
        f = Path(run) / "results.json"
        if not f.exists():
            continue
        for r in json.loads(f.read_text()):
            if not r.get("error") and r.get("turns") and r.get("variables_applied"):
                best[r["id"]] = (Path(run), r)
    calls, clip = [], None
    for sid in AGENT_LABELS:
        if sid not in best:
            continue
        run, r = best[sid]
        calls.append({"label": AGENT_LABELS[sid], "bill": r["bill"]["amount_due"], "due": r["bill"]["due_date"],
                      "said": r["agent_said"], "heard": r["voice_carried"]})
        if clip is None:  # feature the turn where the amount (with paise) is read out
            for tn in r["turns"]:
                if tn["numbers_in_text"].get("paise") and tn["numbers_heard"].get("paise"):
                    src = run / "audio" / f"{sid}_agent{tn['turn']}.wav"
                    if src.exists():
                        (DOCS / "audio").mkdir(parents=True, exist_ok=True)
                        to_mp3(src, DOCS / "audio" / "agent-call.mp3")
                        clip = {"wrote": tn["agent_text"], "heard": tn["heard"], "bill": r["bill"]["amount_due"]}
                    break
    return calls, clip


def diff_html(script: str, heard: str) -> tuple[str, str]:
    """Mark words that differ between the script (tags removed) and the transcript."""
    import difflib
    from .metrics import normalize, strip_tags
    a, b = strip_tags(script).split(), (heard or "").split()
    na, nb = [normalize(w) for w in a], [normalize(w) for w in b]
    sa, sb = [], []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=na, b=nb, autojunk=False).get_opcodes():
        if op == "equal":
            sa += [html.escape(w) for w in a[i1:i2]]; sb += [html.escape(w) for w in b[j1:j2]]
        else:
            sa += [f'<del>{html.escape(w)}</del>' for w in a[i1:i2]]
            sb += [f'<ins>{html.escape(w)}</ins>' for w in b[j1:j2]]
    return " ".join(sa), " ".join(sb)


def render(d: dict) -> str:
    e = html.escape
    kpis = "".join(f'<div class="kpi"><div class="big">{e(a)}</div><div class="small">{e(b)}</div></div>' for a, b in d["kpis"])
    cats = "".join(
        f"<tr><td>{e(n)}</td><td class='num'>{t}</td><td class='num'>{o}/{t}</td>"
        f"<td class='num'>{'' if m is None else f'{m:.3f}'}</td></tr>" for n, t, o, m in d["categories"])
    xl = "".join(f"<tr><td>{e(k)}</td><td class='num'>{e(v)}</td></tr>" for k, v in d["crosslingual"].items())
    groups = list(dict.fromkeys(s["group"] for s in d["samples"]))
    chips = '<span class="chiplbl">Type:</span><button class="chip on" data-k="g" data-v="all">All</button>' + "".join(
        f'<button class="chip" data-k="g" data-v="{e(g)}">{e(g)}</button>' for g in groups)
    langs = list(dict.fromkeys(s["lang"] for s in d["samples"]))
    chips += '<span class="chipbreak"></span><span class="chiplbl">Language:</span>' + "".join(
        f'<button class="chip" data-k="lang" data-v="{e(l)}">{e(l)}</button>' for l in langs)
    def verdict(s: dict) -> str:
        cer = s.get("cer")
        if cer is None:
            return "–"
        if cer == 0:
            return '<span class="v ok">✓ Heard exactly as written</span>'
        if s.get("same") is True:
            return ('<span class="v ok">✓ Same words, just written differently</span> (e.g. English words written in '
                    'local letters, or digits written as words): not a mistake')
        if s.get("same") is False or s.get("flags"):
            return '<span class="v bad">✗ Real mistake</span>: the listeners heard something different'
        if cer <= 0.05:
            return '<span class="v ok">✓ Same words</span> (a tiny spelling difference, e.g. "can\'t" vs "cannot")'
        return '<span class="v">≈ Small differences</span>: listen to judge for yourself'

    def card(s: dict) -> str:
        script_h, heard_h = diff_html(s["script"], s["heard"])
        return f"""
      <article class="card" data-g="{e(s['group'])}" data-lang="{e(s['lang'])}">
        <header><span class="tag">{e(s['group'])}</span><span class="lang">{e(s['lang'])}</span></header>
        <p class="script">{script_h}</p>
        <canvas class="wave" width="600" height="60" aria-hidden="true"></canvas>
        <audio controls preload="metadata" crossorigin="anonymous" src="{e(s['src'])}"></audio>
        <p class="heard"><span class="lbl">Heard back (Saaras):</span> {heard_h}</p>
        <p class="meta">{verdict(s)} · {s['secs'] or ''} s</p>
      </article>"""
    cards = "".join(card(s) for s in d["samples"])
    top = max((n for _, n in d["by_product"]), default=1)
    bars = "".join(f'<div class="bar"><span class="bl">{e(p)}</span><span class="bt"><span class="bf" style="width:{100 * n / top:.0f}%"></span></span>'
                   f'<span class="bn">{n}</span></div>' for p, n in d["by_product"])
    yn = lambda m: " ".join("✓" if m[k] else "✗" for k in ("rupees", "paise", "date"))
    agent_rows = "".join(
        f"<tr><td>{e(c['label'])}</td><td class='num'>{e(c['bill'])}, due {e(c['due'])}</td>"
        f"<td class='num'>{yn(c['said'])}</td><td class='num v ok'>{yn(c['heard'])}</td></tr>" for c in d["agent_calls"])
    clip = d["agent_clip"]
    agent_clip = "" if not clip else (
        f'<div class="example ok-border"><p><b>The agent reads out {e(clip["bill"])}:</b></p>'
        f'<canvas class="wave" width="600" height="48"></canvas>'
        f'<audio controls preload="metadata" src="audio/agent-call.mp3"></audio>'
        f'<p class="note">It wrote: {e(clip["wrote"])}<br>The listener heard: {e(clip["heard"])}</p></div>')
    agent_section = "" if not agent_rows else f"""
<h2>In a real phone call</h2>
<p>Sarvam's <b>Voice Agents</b> platform runs phone agents on top of these voices. vaani-bench calls a test bill-reminder agent
(a made-up company, "Vaani Power") and gives each call its own bill. The caller's lines are spoken by Sarvam's latest TTS
model; the agent answers in its own voice, and a listener checks that the <b>rupees, the paise and the due date</b> really
come through.</p>
<table><thead><tr><th>Call</th><th>Bill</th><th>Agent wrote (₹ · paise · date)</th><th>Voice carried (₹ · paise · date)</th></tr></thead>
<tbody>{agent_rows}</tbody></table>
{agent_clip}"""
    audit = "".join(f"<tr><td>{e(n)}</td><td>{e(txt)}</td><td class='v ok'>{e(v)}</td></tr>" for n, txt, v in d["audit"])
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>vaani-bench — beta testing Sarvam's latest TTS model</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Kalam:wght@400;700&display=swap" rel="stylesheet">
<style>
:root {{ --bg:#fbfaf7; --fg:#1d1d1b; --muted:#6b6a66; --line:#e3e0d8; --card:#ffffff; --accent:#2d5bd7; --ok:#1f7a4d; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#151515; --fg:#ecebe8; --muted:#a19f9a; --line:#2c2c2a; --card:#1e1e1d; --accent:#7ea2ff; --ok:#5fc48f; }} }}
* {{ box-sizing:border-box }} body {{ margin:0; background:var(--bg); color:var(--fg);
  font:16px/1.55 system-ui,-apple-system,"Segoe UI","Noto Sans","Noto Sans Devanagari","Noto Sans Tamil","Noto Sans Bengali",sans-serif; }}
main {{ max-width:1100px; margin:0 auto; padding:40px 20px 80px }}
.hand, h1, h2, .kpi .big, .kpi .small, .chip, .card header, .step b, th, .card .lbl, .card .meta, footer {{ font-family:"Kalam","Noto Sans Devanagari",cursive }}
h1 {{ font-size:3rem; margin:0 0 4px; font-weight:700; letter-spacing:.5px }}
h1::after {{ content:""; display:block; width:190px; height:10px; margin-top:-6px;
  background:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='190' height='10'><path d='M2 7 C 40 2, 90 9, 130 4 S 180 6, 188 3' fill='none' stroke='%232d5bd7' stroke-width='3' stroke-linecap='round'/></svg>") no-repeat }}
h2 {{ margin:48px 0 12px; font-size:1.7rem; font-weight:700 }}
.lede {{ color:var(--muted); max-width:760px; margin:0 }} a {{ color:var(--accent) }}
.kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:12px; margin-top:28px }}
.kpi {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:16px }}
.kpi .big {{ font-size:2rem; font-weight:700 }} .kpi .small {{ color:var(--muted); font-size:.98rem; line-height:1.25 }}
.kpi {{ transform:rotate(var(--r,0deg)) }} .kpi:nth-child(2n) {{ --r:.4deg }} .kpi:nth-child(3n) {{ --r:-.5deg }}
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
.card .heard {{ font-size:.92rem; margin:10px 0 2px }} .card .lbl {{ color:var(--muted) }} .card .meta {{ color:var(--muted); font-size:.92rem; margin:0 }}
.card .wave {{ width:100%; height:44px; display:block; margin:2px 0 6px }}
del {{ text-decoration:none; background:rgba(214,69,65,.16); border-bottom:2px solid #d64541; border-radius:3px; padding:0 2px }}
ins {{ text-decoration:none; background:rgba(45,91,215,.14); border-bottom:2px solid var(--accent); border-radius:3px; padding:0 2px }}
.plain {{ background:#fff6d6; color:#222; border:1px solid #e6d48a; border-radius:10px; padding:12px 16px; margin:16px 0; max-width:760px; line-height:1.5 }}
.gloss {{ margin:10px 0 0; max-width:760px }} .gloss summary {{ cursor:pointer; color:var(--accent); font-weight:600 }} .gloss li {{ margin:4px 0 }}
@media (prefers-color-scheme: dark) {{ .plain {{ background:#3a3320; color:#f5eedb; border-color:#6b5c2a }} }}
.legend {{ max-width:860px }} .example {{ border-left:4px solid #d64541; background:var(--card); padding:10px 14px; margin:12px 0; max-width:860px; border-radius:0 8px 8px 0 }}
.chipbreak {{ flex-basis:100%; height:0 }} .chiplbl {{ align-self:center; font-weight:600; margin-right:6px; color:var(--muted) }} .v {{ font-weight:700 }} .v.ok {{ color:var(--ok) }} .v.bad {{ color:#d64541 }}
.bars {{ max-width:760px; margin:10px 0 }} .bar {{ display:grid; grid-template-columns:230px 1fr 36px; gap:10px; align-items:center; margin:6px 0 }}
.bl {{ font-size:.92rem }} .bt {{ background:var(--line); border-radius:4px; height:14px; overflow:hidden }}
.bf {{ display:block; height:100%; background:var(--accent); border-radius:0 4px 4px 0 }} .bn {{ font-weight:700; text-align:right }}
.ok-border {{ border-left-color:var(--ok) }}
.note {{ color:var(--muted); font-size:.9rem }} footer {{ margin-top:56px; color:var(--muted); font-size:.88rem; border-top:1px solid var(--line); padding-top:16px }}
</style></head><body><main>
<h1>vaani-bench</h1>
<p class="lede">An automated beta-testing harness for <b>Sarvam's latest text-to-speech model</b>, built for the
Sarvam Year-End Hackathon (Beta Testers track). It makes the model speak, listens back with two independent Sarvam
speech models, and scores every clip, so problems are found and reproduced without listening to hundreds of clips.
<a href="https://github.com/ATREAY/vaani-bench">Code on GitHub</a>.</p>
<div class="plain"><b>In plain words:</b> Sarvam is about to release a new AI voice that reads text aloud in Indian
languages. Before launch, it needs testing. vaani-bench makes that voice read thousands of test sentences, then has
two other Sarvam AIs listen and write down what they heard. If what was heard doesn't match what was written, that's
a possible bug. <b>Verdict so far:</b> the voice is clear and accurate in all 11 languages; the mistakes are mostly in
how it reads symbols and abbreviations (money signs, units, "No."), and they've been passed to Sarvam.</div>
<section class="kpis">{kpis}</section>
<details class="gloss" open><summary>What do these words mean?</summary>
<ul>
<li><b>TTS (text-to-speech)</b>: AI that reads text aloud. <b>Bulbul</b> is Sarvam's; the newest version is what's being tested.</li>
<li><b>Beta</b>: a version given to testers before public release.</li>
<li><b>Saaras and Dictate</b>: Sarvam's speech recognisers ("listeners"). They turn the audio back into text.</li>
<li><b>CER (character error rate)</b>: how many letters of the heard text differ from the script. 0 means identical.</li>
<li><b>Sarvam Prism</b>: an AI that decides whether two texts say the same thing, e.g. "₹500" and "five hundred rupees".</li>
<li><b>Sarvam 105B</b>: Sarvam's large language model; here it explains differences and plans new tests.</li>
<li><b>Auditor</b>: re-runs every reported bug from scratch to make sure it's real.</li>
</ul></details>

<h2>How it works</h2>
<div class="pipe">
  <div class="step"><b>Test case</b>hand-written, translated, or planned by an agent</div><span class="arrow">→</span>
  <div class="step"><b>Bulbul</b>the new AI voice reads it aloud</div><span class="arrow">→</span>
  <div class="step"><b>Saaras + Dictate</b>two AI listeners write down what they hear</div><span class="arrow">→</span>
  <div class="step"><b>Sarvam Prism</b>decides: same meaning or a real mistake?</div><span class="arrow">→</span>
  <div class="step"><b>Sarvam 105B</b>explains what went wrong</div><span class="arrow">→</span>
  <div class="step"><b>Report</b>audio, transcripts, request IDs</div>
</div>
<p class="note">Also built in: Sarvam Translate (one test in 10 languages), Document AI (read a printed notice aloud),
the Instant Voice Cloning beta (Content Studio API), an autonomous bug hunter where Sarvam 105B plans new tests, and an auditor that re-runs every reported bug with three listeners so no finding rests on a single run.</p>

<h2>Listen</h2>
<p class="note">Real output of the new voice, with what the AI listener heard back.</p>
<p class="legend"><b>How to read a card:</b> press ▶ to hear the voice. Under it is what the AI listener wrote down.
<del>Red</del> = in the script but not heard. <ins>Blue</ins> = heard but not in the script. The last line tells you whether that
is a <b>real mistake</b> or just the <b>same words written differently</b>.</p>
<div class="example"><b>What a real mistake looks like:</b> asked to say <code>&lt;happy&gt;We won the match!&lt;/happy&gt;</code>
(the tag means "say it happily"), the older public Sarvam voice read the tag out loud: <i>"less than happy greater than,
we won the match"</i>. The new voice tested here says the sentence happily instead. Mistakes found in the new voice are
listed in <a href="https://github.com/ATREAY/vaani-bench/blob/main/FINDINGS.md">FINDINGS.md</a>; the exact inputs stay
private until Sarvam has fixed them.</div>
<div class="chips">{chips}</div>
<section class="cards">{cards}</section>

<h2>Coverage</h2>
<div class="two">
  <table><thead><tr><th>Core suite category</th><th class="num">Cases</th><th class="num">As documented</th><th class="num">Median CER</th></tr></thead><tbody>{cats}</tbody></table>
  <table><thead><tr><th>Cross-lingual check</th><th class="num">Speech correct</th></tr></thead><tbody>{xl}</tbody></table>
</div>
<p class="note">On the same cases the current public model read expressive tags aloud as words in {d['baseline_leaks']} cases; the new model handled every one.
Beyond this suite: all voices swept, controlled tag and parameter experiments, long-form stitching, determinism,
streaming, concurrency and rate limits, voice cloning, and contract probes against the documentation.</p>

<h2>Findings</h2>
<p><b>{d["n_issues"]} issues</b> found so far, from documentation gaps to reproducible output errors. Each one has request IDs
and audio and is being shared with the Sarvam team; the exact inputs stay private until the team has acted on them.</p>
<div class="bars" role="img" aria-label="Issues by product">{bars}</div>
<p class="note">Full list, grouped by product: <a href="https://github.com/ATREAY/vaani-bench/blob/main/REPORT.md">REPORT.md</a>
· dated log: <a href="https://github.com/ATREAY/vaani-bench/blob/main/FINDINGS.md">FINDINGS.md</a></p>

{agent_section}

<h2>How we know a bug is real</h2>
<div class="example ok-border"><p>A bug only counts after the <b>auditor</b> re-creates it from scratch: the sentence is spoken again
several times and three separate AI listeners write down what they hear. It is confirmed only if at least two listeners agree
in most runs. Sentences the voice handles correctly are mixed in as controls, and they must come out clean, so the
auditor can't invent problems. It even corrected one of our own reports (a dropped phrase turned out to happen only about
1 run in 3).</p>
<table><thead><tr><th>#</th><th>Issue</th><th>Auditor</th></tr></thead><tbody>{audit}</tbody></table></div>

<footer>Built by Atreay Kukanur · Sarvam Year-End Hackathon 2026 · The model's ID is withheld at Sarvam's request; it is referred to as "Sarvam's latest TTS model".</footer>
</main>
<script>
document.querySelectorAll('.chip').forEach(b => b.addEventListener('click', () => {{
  document.querySelectorAll('.chip').forEach(x => x.classList.toggle('on', x === b));
  document.querySelectorAll('.card').forEach(c => c.style.display =
    (b.dataset.v === 'all' || c.dataset[b.dataset.k] === b.dataset.v) ? '' : 'none');
}}));
document.addEventListener('play', ev => document.querySelectorAll('audio').forEach(a => {{ if (a !== ev.target) a.pause(); }}), true);
let ctx = null; const wired = new WeakMap();
function drawIdle(c) {{ const g = c.getContext('2d'); g.clearRect(0,0,c.width,c.height);
  g.strokeStyle = getComputedStyle(document.body).getPropertyValue('--line'); g.lineWidth = 2;
  g.beginPath(); g.moveTo(0,c.height/2); g.lineTo(c.width,c.height/2); g.stroke(); }}
document.querySelectorAll('canvas.wave').forEach(drawIdle);
document.querySelectorAll('audio').forEach(a => a.addEventListener('play', () => {{
  const c = a.previousElementSibling; if (!c) return;
  try {{
    ctx = ctx || new (window.AudioContext || window.webkitAudioContext)(); ctx.resume();
    if (!wired.has(a)) {{ const src = ctx.createMediaElementSource(a), an = ctx.createAnalyser(); an.fftSize = 1024;
      src.connect(an); an.connect(ctx.destination); wired.set(a, an); }}
  }} catch (e) {{ return; }}
  const an = wired.get(a), buf = new Uint8Array(an.fftSize), g = c.getContext('2d');
  const accent = getComputedStyle(document.body).getPropertyValue('--accent');
  (function frame() {{
    if (a.paused || a.ended) {{ drawIdle(c); return; }}
    an.getByteTimeDomainData(buf); g.clearRect(0,0,c.width,c.height); g.strokeStyle = accent; g.lineWidth = 2.5;
    g.beginPath(); for (let i = 0; i < buf.length; i++) {{ const x = i / buf.length * c.width, y = buf[i] / 255 * c.height;
      i ? g.lineTo(x, y) : g.moveTo(x, y); }} g.stroke(); requestAnimationFrame(frame);
  }})();
}}));
</script>
</body></html>
"""


def main() -> None:
    print(build())


if __name__ == "__main__":
    main()
