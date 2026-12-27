"""Read a printed notice aloud: Document AI -> TTS -> Saaras, scored against the original text.

A common real use of Indian-language TTS is accessibility: photograph or scan a notice, circular or bill and hear it.
This study prints short notices (Hindi, Tamil, Bengali) to PDF, parses them with Sarvam Document AI, speaks the
parsed text with the model under test and transcribes it back. Each stage is scored separately, so a parsing
problem (Document AI) is not blamed on the voice (TTS), and vice versa.

    uv run python -m vaanibench.docread        # 3 one-page PDFs (~₹1.50 of parsing) + ~700 TTS characters
"""
from __future__ import annotations

import io
import json
import re
import subprocess
import tempfile
import time
import urllib.request
import zipfile
from datetime import datetime
from pathlib import Path

from . import metrics
from .clients import Sarvam
from .config import ROOT

NOTICES = [
    ("hi-IN", "ritu_hi_conversation", "सूचना",
     ["सभी निवासियों को सूचित किया जाता है कि रविवार, 3 जनवरी को सुबह 9 बजे से दोपहर 1 बजे तक पानी की आपूर्ति बंद रहेगी।",
      "कृपया पहले से पानी भरकर रखें। असुविधा के लिए हमें खेद है।",
      "संपर्क: सोसाइटी कार्यालय, फ़ोन 98450 12345"]),
    ("ta-IN", "gokul_ta_narration", "அறிவிப்பு",
     ["அனைத்து குடியிருப்பாளர்களுக்கும்: ஜனவரி 5 அன்று காலை 10 மணிக்கு பொதுக் கூட்டம் நடைபெறும்.",
      "பராமரிப்புக் கட்டணம் ₹1,500 ஜனவரி 10 க்குள் செலுத்தப்பட வேண்டும்.",
      "மேலும் விவரங்களுக்கு அலுவலகத்தைத் தொடர்பு கொள்ளவும்."]),
    ("bn-IN", "arnab_bn_conversation", "বিজ্ঞপ্তি",
     ["আগামী শনিবার বিকেল ৪টায় স্কুলের মাঠে বার্ষিক ক্রীড়া প্রতিযোগিতা অনুষ্ঠিত হবে।",
      "সকল অভিভাবককে উপস্থিত থাকার জন্য অনুরোধ করা হচ্ছে।",
      "প্রধান শিক্ষক, সরকারি উচ্চ বিদ্যালয়"]),
]

HTML = """<!doctype html><html><head><meta charset="utf-8"><style>
@page {{ size: A5; margin: 18mm; }}
body {{ font-family: 'Noto Sans', 'Noto Sans Devanagari', 'Noto Sans Tamil', 'Noto Sans Bengali', sans-serif; }}
h1 {{ text-align: center; font-size: 26pt; border-bottom: 2px solid #333; padding-bottom: 6px; }}
p {{ font-size: 13pt; line-height: 1.7; }}
</style></head><body><h1>{title}</h1>{paras}</body></html>"""

TERMINAL = {"completed", "partially_completed", "failed", "rejected"}


def make_pdf(title: str, paras: list[str], dest: Path) -> None:
    html = HTML.format(title=title, paras="".join(f"<p>{p}</p>" for p in paras))
    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "n.html"
        src.write_text(html, encoding="utf-8")
        subprocess.run(["google-chrome", "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        f"--user-data-dir={d}/profile", f"--print-to-pdf={dest}", src.as_uri()],
                       check=True, capture_output=True, timeout=120)


def parse_pdf(sv: Sarvam, pdf: Path, lang: str) -> tuple[str | None, dict]:
    c = sv.client
    t0 = time.perf_counter()
    job = c.doc_ai.parse(file=[(pdf.name, pdf.read_bytes(), "application/pdf")], language=lang, output_format="md")
    while True:
        st = c.doc_ai.get_status(job_id=job.job_id)
        if st.status in TERMINAL:
            break
        time.sleep(3)
    info = {"job_status": st.status, "parse_s": round(time.perf_counter() - t0, 1)}
    if st.status not in ("completed", "partially_completed"):
        return None, info
    dl = c.doc_ai.get_download_url(job_id=job.job_id)
    with urllib.request.urlopen(dl.url) as r, zipfile.ZipFile(io.BytesIO(r.read())) as z:
        md = next(z.read(n).decode() for n in z.namelist() if n.endswith(".md"))
    return md, info


def md_to_text(md: str) -> str:
    md = re.sub(r"<[^>]+>", " ", md)             # html comments / tags
    md = re.sub(r"[#*_`>|]+", " ", md)          # markdown markers (the model reads them aloud, see issue 13)
    md = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", md)
    return re.sub(r"\s+", " ", md).strip()


def main() -> None:
    import sys
    only = set(sys.argv[1:])
    sv = Sarvam()
    out = ROOT / "results" / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-docread")
    (out / "audio").mkdir(parents=True)
    rows, chars = [], 0
    for lang, spk, title, paras in NOTICES:
        if only and lang not in only:
            continue
        source = " ".join([title] + paras)
        pdf = out / f"notice_{lang}.pdf"
        make_pdf(title, paras, pdf)
        row = {"language_code": lang, "source": source}
        md, info = parse_pdf(sv, pdf, lang)
        row.update(info)
        if md is None:
            row["verdict"] = "parse failed"; rows.append(row); print(lang, row); continue
        row["parsed_markdown"] = md
        text = md_to_text(md)
        row["parsed_text"] = text
        row["parse_cer"] = round(metrics.cer(source, text), 3)
        r = sv.tts(text[:500], lang, speaker=spk)
        chars += len(text[:500])
        if not r.ok:
            row["verdict"] = "tts failed: " + r.error.replace(sv.s.tts_model, "<model>"); rows.append(row); continue
        (out / "audio" / f"notice_{lang}.wav").write_bytes(r.audio)
        st = sv.stt(r.audio, lang)
        row["transcript"] = st.transcript if st.ok else None
        row["speech_cer"] = round(metrics.cer(text[:500], st.transcript), 3) if st.ok else None
        v = (sv.verify(text[:500], st.transcript, lang, audio=r.audio)
             if st.ok and row["speech_cer"] > 0.05 else {})
        row.update(v)
        e2e = sv.judge_prism(source, st.transcript, lang).get("p_same") if st.ok else None
        row["p_same_end_to_end"] = e2e
        parse_ok = row["parse_cer"] <= 0.05
        speech_ok = (v.get("judge_equivalent") is not False) or v.get("second_listener_agrees") is False
        row["verdict"] = "ok" if parse_ok and speech_ok else ("parse problem" if not parse_ok else "speech problem")
        rows.append(row)
        print(f"{lang} {row['verdict']:<15} parse {info['parse_s']}s CER {row['parse_cer']:.3f} | speech CER {row['speech_cer']} "
              f"| end-to-end P(same) {e2e if e2e is None else round(e2e, 2)}\n   parsed: {text[:110]}\n   heard : {(row['transcript'] or '')[:110]}")
    with open(out / "results.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    lines = [f"# Read a printed notice aloud — {out.name}", "",
             "Document AI (parse) → model under test (speak) → Saaras (listen); each stage scored separately. "
             f"~{chars} TTS characters.", "",
             "| Lang | Verdict | Parse time | Parse CER | Speech CER | End-to-end P(same) |", "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['language_code']} | {r['verdict']} | {r.get('parse_s')} s | {r.get('parse_cer')} | {r.get('speech_cer')} | "
                     f"{round(r['p_same_end_to_end'], 2) if r.get('p_same_end_to_end') is not None else ''} |")
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print(f"→ {out / 'report.md'}")


if __name__ == "__main__":
    main()
