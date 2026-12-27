"""Does the meaning survive speech in every Indian language? (Sarvam Translate + TTS + Saaras + Prism)

Writing good test sentences by hand in 10 languages doesn't scale, and it skews coverage toward the languages
the tester can read. Here each English seed sentence is translated into the 10 Indian languages with Sarvam Translate,
spoken by the model under test, transcribed back with Saaras, translated back to English, and Sarvam Prism checks
that the round trip still means the seed. Both the forward text and the transcript are also compared directly
(CER), so a translation problem can be told apart from a speech problem.

    uv run python -m vaanibench.crosslingual            # 2 seeds x 10 languages, ~1,600 TTS characters
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime

from . import metrics
from .clients import Sarvam
from .config import ROOT

LANGS = ["hi-IN", "bn-IN", "ta-IN", "te-IN", "kn-IN", "ml-IN", "mr-IN", "gu-IN", "pa-IN", "od-IN"]
SEEDS = [
    "Your train to Pune leaves at 6:45 tomorrow morning from platform 4; please carry a valid ID.",
    "Take one tablet after dinner for five days, and call the doctor if the fever does not go down.",
]
VOICES = {  # a native voice per language; ml/od have none on this model (issue 2), so an English voice reads them
    "hi-IN": "ritu_hi_conversation", "bn-IN": "arnab_bn_conversation", "ta-IN": "gokul_ta_narration",
    "te-IN": "kavitha_te_conversation", "kn-IN": "chaitra_kn_conversation", "ml-IN": "aparna_en_companion",
    "mr-IN": "nilesh_mr_conversation", "gu-IN": "pooja_gu_conversational", "pa-IN": "anand_pa_conversation",
    "od-IN": "aparna_en_companion",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", nargs="*", default=LANGS)
    langs = ap.parse_args().langs
    sv = Sarvam()
    out = ROOT / "results" / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-crosslingual")
    (out / "audio").mkdir(parents=True)
    rows, chars = [], 0
    for si, seed in enumerate(SEEDS):
        for lang in langs:
            row = {"seed": si, "language_code": lang, "seed_text": seed}
            fw = sv.translate(seed, "en-IN", lang)
            if not fw.get("text"):
                row["error"] = f"translate: {fw.get('error')}"; rows.append(row); print(lang, row["error"]); continue
            text = fw["text"]
            row["text"] = text
            r = sv.tts(text, lang, speaker=VOICES[lang])
            chars += len(text)
            if not r.ok:
                row["error"] = f"tts: {r.error}".replace(sv.s.tts_model, "<model>"); rows.append(row); print(lang, row["error"]); continue
            (out / "audio" / f"seed{si}_{lang}.wav").write_bytes(r.audio)
            st = sv.stt(r.audio, lang)
            if not st.ok:
                row["error"] = f"stt: {st.error}"; rows.append(row); continue
            row["transcript"] = st.transcript
            row["cer_vs_text"] = round(metrics.cer(text, st.transcript), 3)
            # speech check in the language itself (digits vs words etc. handled by Prism)
            row["p_same_in_language"] = (1.0 if row["cer_vs_text"] <= 0.02 else
                                         sv.judge_prism(text, st.transcript, lang).get("p_same"))
            back = sv.translate(st.transcript, lang, "en-IN")
            row["back_translation"] = back.get("text")
            if back.get("text"):
                row["p_same_as_seed"] = sv.judge_prism_meaning(seed, back["text"]).get("p_same")
            # same round trip without speech: isolates translation errors from speech errors
            text_back = sv.translate(text, lang, "en-IN")
            row["text_back_translation"] = text_back.get("text")
            if text_back.get("text"):
                row["p_text_same_as_seed"] = sv.judge_prism_meaning(seed, text_back["text"]).get("p_same")
            ok_speech = (row["p_same_in_language"] or 0) >= sv.PRISM_THRESHOLD
            ok_meaning = (row.get("p_same_as_seed") or 0) >= sv.PRISM_THRESHOLD
            ok_text = (row.get("p_text_same_as_seed") or 0) >= sv.PRISM_THRESHOLD
            row["verdict"] = ("ok" if ok_speech and ok_meaning else
                              "speech problem" if not ok_speech else
                              "translation changed a fact" if not ok_text else "meaning lost in speech round trip")
            if row["verdict"] == "speech problem":
                d = sv.dictate(r.audio, lang)
                row["dictate_transcript"] = d.get("transcript")
                if d.get("transcript"):
                    p2 = sv.judge_prism(text, d["transcript"], lang).get("p_same")
                    row["dictate_p_same"] = p2
                    if p2 is not None and p2 >= sv.PRISM_THRESHOLD:
                        row["verdict"] = "listeners disagree"
            rows.append(row)
            print(f"seed{si} {lang} {row['verdict']:<28} CER {row['cer_vs_text']:.2f} "
                  f"P(lang) {row['p_same_in_language'] or 0:.2f} P(seed) {row.get('p_same_as_seed') or 0:.2f} P(text) {row.get('p_text_same_as_seed') or 0:.2f}"
                  f"\n      speech→en: {row['back_translation']}\n      text→en:   {row.get('text_back_translation')}")
    with open(out / "results.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    ok = sum(r.get("verdict") == "ok" for r in rows)
    lines = [f"# Cross-lingual meaning check — {out.name}", "",
             f"{len(SEEDS)} English seeds x {len(LANGS)} languages: {ok}/{len(rows)} kept their meaning through "
             f"translate → speak → listen → translate back. ~{chars} TTS characters.", "",
             "| Seed | Lang | Verdict | Speech CER | P(same, in language) | P(speech round trip = seed) | P(text round trip = seed) | Back-translation of transcript |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        f2 = lambda v: f"{v:.2f}" if isinstance(v, (int, float)) else ""
        lines.append(f"| {r['seed']} | {r['language_code']} | {r.get('verdict', r.get('error', ''))} | {f2(r.get('cer_vs_text'))} | "
                     f"{f2(r.get('p_same_in_language'))} | {f2(r.get('p_same_as_seed'))} | {f2(r.get('p_text_same_as_seed'))} | {str(r.get('back_translation', '')).replace('|', '/')} |")
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print(f"{ok}/{len(rows)} ok, ~{chars} chars → {out / 'report.md'}")


if __name__ == "__main__":
    main()
