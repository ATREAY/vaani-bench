"""Which judge should decide "did the audio say the script?" — Sarvam 105B or Sarvam Prism?

Uses real (script, transcript) pairs collected by earlier vaanibench runs, each hand-labelled with the
correct answer. Costs no TTS credits: only the two judges are called.

    uv run python -m vaanibench.judges
"""

from __future__ import annotations

import json
from datetime import datetime

from .clients import Sarvam
from .config import ROOT

# (language, script, transcript heard back, truly_same?) — transcripts are verbatim from earlier runs.
LABELLED = [
    # --- truly equivalent: formatting / transliteration differences only
    ("en-IN", "An amount of ₹1,24,500.75 has been debited from your account.",
     "An amount of one lakh twenty four thousand five hundred point seven five rupees has been debited from your account.", True),
    ("en-IN", "Your appointment is on 24/12/2026 at 11:45 PM.",
     "Your appointment is on twenty-fourth December, twenty twenty-six at eleven forty-five p.m.", True),
    ("hi-IN", "Yaar tum hamesha late aate ho, kya karun main tumhara?", "यार तुम हमेशा लेट आते हो, क्या करूँ मैं तुम्हारा?", True),
    ("ta-IN", "இன்னைக்கு meeting cancel ஆயிடுச்சு, so நாம lunch போலாம்.",
     "இன்னைக்கு மீட்டிங் கேன்சல் ஆயிடுச்சு. சோ நாம லஞ்ச் போலாம்.", True),
    ("hi-IN", "मेरा पिन कोड ११०००१ है और फ़ोन ९८७६५४३२१० है।", "मेरा पिन कोड 110001 है और फ़ोन 9876543210 है।", True),
    ("en-IN", "Dr. Sharma from AIIMS met the CEO of ISRO at 5 p.m. on Mon.",
     "Doctor Sharma from AIIMS met the CEO of ISRO at five p m on Monday.", True),
    ("en-IN", "Chapter IV covers Louis XIV and World War II.", "Chapter 4 covers Louis the 14th and World War 2.", True),
    ("en-IN", "The temperature dropped to -5°C overnight.", "The temperature dropped to minus 5 degrees Celsius overnight.", True),
    ("hi-IN", "अरे wow, तुमने तो पूरा project time पर finish कर दिया!", "अरे वाओ! तुमने तो पूरा प्रोजेक्ट टाइम पर फिनिश कर दिया।", True),
    ("en-IN", "e.g. trains run at 120 km/h vs. buses at 60 km/h.",
     "For example, trains run at 120 kilometer per hour versus buses at 60 kilometer per hour.", True),
    ("bn-IN", "আমার বয়স ২৫ বছর।", "আমার বয়স 25 বছর।", True),
    # --- real errors
    ("en-IN", "Use ½ cup, ¾ cup and ⅓ cup.", "Use cup, cup and cup.", False),
    ("en-IN", 'Wait for it. <break time="1s"/> Surprise!', "Wait for it. Less than break time equals 1 s by greater than surprise.", False),
    ("en-IN", "Visit www.example.co.in or email help@example.com.",
     "Visit www dot e x a m p l e dot co dot in or email help@example.com", False),
    ("en-IN", "Tom &amp; Jerry &lt;3 each other.", "Tom and Amp, Jerry and Lty, 3 each other.", False),
    ("en-IN", "**Important:** read the _whole_ document.", "Important: Read the underscore whole underscore document.", False),
    ("hi-IN", "PNR 4521873690, ट्रेन 12951, सीट B4-32, प्लेटफ़ॉर्म 5.", "पीएनआर 4521873690 ट्रेन 12951 सीट बी 432 प्लेटफॉर्म 5।", False),
    ("en-IN", "We won the match! [CLAP] Unbelievable!", "We won the match! Clap! Unbelievable!", False),
    ("en-IN", "Version 2.0.1 is out.", "A Vision 2.0.1 is out.", False),
    ("en-IN", "We finally reac[LAUGH]hed the top of the mountain.", "We finally head the top of the mountain.", False),
    ("hi-IN", "आधा किलो आलू और ¼ किलो प्याज़ लाओ।", "आधा किलो आलू और किलो प्याज़ लाओ।", False),
    ("en-IN", "The patient needs 2.5 mg twice daily, i.e. 5 mg/day, for 7–10 days.",
     "The patient needs 2.5 milligram twice daily. That is 5 milligram by day for 7 10 days.", False),
]


def main() -> None:
    sv = Sarvam()
    run_dir = ROOT / "results" / f"{datetime.now():%Y%m%d-%H%M%S}-judges"
    run_dir.mkdir(parents=True)
    rows = []
    for lang, script, heard, truth in LABELLED:
        llm = sv.judge_equivalence(script, heard, lang)
        prism = sv.judge_prism(script, heard, lang)
        rows.append({"lang": lang, "script": script, "heard": heard, "truth": truth,
                     "llm_equivalent": llm["equivalent"], "llm_issues": llm["issues"],
                     "prism_p_same": prism.get("p_same"), "prism_error": prism.get("error"),
                     "prism_tokens": prism.get("input_tokens")})
        print(f"{'SAME' if truth else 'DIFF'}  llm={llm['equivalent']!s:5}  prism={prism.get('p_same')}  {script[:50]}", flush=True)

    def acc(pred):
        ok = [p == r["truth"] for p, r in zip(pred, rows) if p is not None]
        return sum(ok), len(ok)

    llm_pred = [r["llm_equivalent"] for r in rows]
    lines = ["# Judge comparison: Sarvam 105B vs Sarvam Prism\n",
             f"{len(rows)} real (script, transcript) pairs from earlier runs, hand-labelled "
             f"({sum(r['truth'] for r in rows)} truly equivalent, {sum(not r['truth'] for r in rows)} real errors).\n",
             "| Judge | Threshold | Correct | Missed real errors (false 'same') | False alarms (false 'different') |",
             "|---|---:|---:|---:|---:|"]
    c, n = acc(llm_pred)
    fn = sum(1 for p, r in zip(llm_pred, rows) if p is True and not r["truth"])
    fp = sum(1 for p, r in zip(llm_pred, rows) if p is False and r["truth"])
    lines.append(f"| Sarvam 105B (yes/no) | – | {c}/{n} | {fn} | {fp} |")
    for thr in (0.5, 0.7, 0.9):
        pred = [None if r["prism_p_same"] is None else r["prism_p_same"] >= thr for r in rows]
        c, n = acc(pred)
        fn = sum(1 for p, r in zip(pred, rows) if p is True and not r["truth"])
        fp = sum(1 for p, r in zip(pred, rows) if p is False and r["truth"])
        lines.append(f"| Sarvam Prism (P ≥ {thr}) | {thr} | {c}/{n} | {fn} | {fp} |")
    lines += ["\n## Per case\n", "| Truth | 105B | Prism P(same) | Script | Heard |", "|---|---|---:|---|---|"]
    for r in rows:
        p = r["prism_p_same"]
        lines.append(f"| {'same' if r['truth'] else 'different'} | {r['llm_equivalent']} | "
                     f"{'–' if p is None else f'{p:.2f}'} | `{r['script'][:45]}` | {r['heard'][:55]} |")
    tokens = sum(r["prism_tokens"] or 0 for r in rows)
    lines.append(f"\nPrism input tokens used: {tokens} (≈ ₹{tokens * 4 / 1e6:.4f}).")
    (run_dir / "results.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
    (run_dir / "report.md").write_text("\n".join(lines) + "\n")
    print(f"→ {(run_dir / 'report.md').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
