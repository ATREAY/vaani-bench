"""Checks the model docs' "no effect" claims and the remaining transport options.

    uv run python -m vaanibench.extras            # ~1,500 characters

* temperature: 4 runs at 0.01 vs 4 at 1.0 -> spread of duration and pitch (docs: no effect on this model)
* enable_preprocessing: numbers/English in Hindi text, true vs false (docs: no effect)
* enable_cached_responses: identical requests -> byte-identical? faster? (docs: no effect)
* output_audio_bitrate on the HTTP stream (32k vs 192k; 256k documented 400)
* WebSocket with the model under test (documented: not available) -> is the error clear?
"""
from __future__ import annotations

import hashlib
import json
import statistics as stats
import time
from datetime import datetime

import httpx

from .analysis import analyze
from .clients import STREAM_URL, Sarvam
from .config import ROOT, get_settings

URL = "https://api.sarvam.ai/text-to-speech"


def main() -> None:
    s = get_settings()
    sv = Sarvam()
    model = s.tts_model
    H = {"api-subscription-key": s.api_key, "Content-Type": "application/json"}
    out = ROOT / "results" / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-extras")
    (out / "audio").mkdir(parents=True, exist_ok=True)
    rows, chars = [], 0

    def log(row):
        rows.append(row)
        with open(out / "results.jsonl", "a") as f:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        print(f"[{'DEV ' if row.get('deviation') else 'ok  '}] {row['id']:<26} {row.get('summary', '')[:150]}")

    red = lambda t: str(t).replace(model, "<model>")

    # --- temperature
    text = "<happy>We finally reached the top of the hill, and the view of the valley was absolutely beautiful!"
    spread = {}
    for temp in (0.01, 1.0):
        durs, f0s = [], []
        for i in range(4):
            r = sv.tts(text, "en-IN", speaker="aparna_en_companion", temperature=temp)
            chars += len(text)
            if not r.ok:
                log({"id": f"temp-{temp}-{i}", "summary": red(r.error), "deviation": True}); continue
            (out / "audio" / f"temp{temp}_{i}.wav").write_bytes(r.audio)
            st = analyze(r.audio)
            durs.append(r.duration_s); f0s.append(st.f0_median_hz or 0)
        cv = stats.pstdev(durs) / stats.mean(durs) * 100 if durs else None
        spread[temp] = {"durations": [round(d, 2) for d in durs], "dur_cv_pct": round(cv, 1) if cv else None,
                        "f0_sd_hz": round(stats.pstdev(f0s), 1) if f0s else None}
    a, b = spread[0.01], spread[1.0]
    effect = a["dur_cv_pct"] is not None and b["dur_cv_pct"] is not None and (b["dur_cv_pct"] > 2 * a["dur_cv_pct"] + 2)
    log({"id": "temperature", **{f"t{k}": v for k, v in spread.items()}, "deviation": effect,
         "summary": f"0.01: CV {a['dur_cv_pct']}% F0sd {a['f0_sd_hz']} {a['durations']} | 1.0: CV {b['dur_cv_pct']}% "
                    f"F0sd {b['f0_sd_hz']} {b['durations']} (docs: no effect)"})
    r = httpx.post(URL, headers=H, timeout=60, json={"text": "Hello there.", "language_code": "en-IN", "model": model,
                                                     "speaker": "aparna_en_companion", "temperature": 1.5})
    log({"id": "temperature-1.5", "status": r.status_code, "deviation": r.status_code != 400,
         "summary": f"{r.status_code}: {red(r.text[:140])} (documented range 0.01–1.0)"})

    # --- enable_preprocessing
    text = "मीटिंग 3:30 PM पर है, budget ₹2,50,000 है और deadline 15/01/2027 है।"
    for pre in (False, True):
        for i in range(2):
            r = sv.tts(text, "hi-IN", speaker="ritu_hi_conversation", enable_preprocessing=pre)
            chars += len(text)
            if not r.ok:
                log({"id": f"preprocessing-{pre}", "summary": red(r.error), "deviation": True}); continue
            (out / "audio" / f"pre{pre}_{i}.wav").write_bytes(r.audio)
            u = sv.stt(r.audio, "hi-IN")
            log({"id": f"preprocessing-{pre}-{i}", "duration_s": round(r.duration_s, 2), "transcript": u.transcript,
                 "summary": f"{r.duration_s:.2f}s | {u.transcript}"})

    # --- enable_cached_responses
    body = {"text": "Your table for four is confirmed for eight thirty tonight.", "language_code": "en-IN",
            "model": model, "speaker": "aparna_en_companion", "enable_cached_responses": True}
    hashes, lats = [], []
    for i in range(3):
        t = time.perf_counter()
        r = httpx.post(URL, headers=H, json=body, timeout=60)
        lats.append(round(time.perf_counter() - t, 2))
        chars += len(body["text"])
        aud = "".join(r.json().get("audios", [])) if r.status_code == 200 else r.text
        hashes.append(hashlib.sha1(aud.encode()).hexdigest()[:10])
    log({"id": "cached-responses", "hashes": hashes, "latencies": lats, "deviation": len(set(hashes)) < len(hashes),
         "summary": f"hashes {hashes}, latency {lats} (docs: no effect on this model)"})

    # --- output_audio_bitrate on the HTTP stream
    sizes = {}
    btext = "Bitrate only changes how the audio is compressed, so these two clips should sound alike but differ in size."
    for br in ("32k", "192k", "256k"):
        req = {"text": btext, "language_code": "en-IN", "model": model, "speaker": "aparna_en_companion",
               "output_audio_codec": "mp3", "output_audio_bitrate": br}
        data, status = b"", 0
        with httpx.stream("POST", STREAM_URL, headers=H, json=req, timeout=90) as st:
            status = st.status_code
            for c in st.iter_bytes():
                data += c
        if status == 200:
            chars += len(btext)
            sizes[br] = len(data)
            (out / "audio" / f"bitrate_{br}.mp3").write_bytes(data)
        log({"id": f"bitrate-{br}", "status": status, "bytes": len(data),
             "deviation": (br == "256k") != (status == 400),
             "summary": f"{status}, {len(data)} bytes" + ("" if status == 200 else f": {red(data[:140].decode('utf-8', 'ignore'))}")})
    if "32k" in sizes and "192k" in sizes:
        ratio = sizes["192k"] / sizes["32k"]
        log({"id": "bitrate-ratio", "ratio": round(ratio, 2), "deviation": ratio < 3,
             "summary": f"192k/32k size ratio {ratio:.2f} (expected ~6)"})

    # --- WebSocket with the model under test
    try:
        from sarvamai import SarvamAI
        c = SarvamAI(api_subscription_key=s.api_key)
        msgs = []
        with c.text_to_speech_streaming.connect(model=model) as ws:
            ws.configure(target_language_code="en-IN", speaker="aparna_en_companion")
            ws.convert("Hello from the websocket.")
            ws.flush()
            for i, m in enumerate(ws):
                msgs.append(type(m).__name__ + ":" + red(str(m))[:160])
                if i >= 2:
                    break
        log({"id": "websocket", "messages": msgs, "deviation": bool(msgs) and "rror" not in " ".join(msgs),
             "summary": " | ".join(msgs)[:220] or "no messages"})
    except Exception as e:
        log({"id": "websocket", "error": red(f"{type(e).__name__}: {e}")[:300], "deviation": False,
             "summary": red(f"{type(e).__name__}: {e}")[:200]})

    lines = [f"# Extras — {out.name}", "", f"~{chars} characters", "", "| Check | Deviation | Summary |", "|---|---|---|"]
    lines += [f"| {r['id']} | {'**yes**' if r.get('deviation') else ''} | {str(r.get('summary', '')).replace('|', '/')} |" for r in rows]
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print(f"~{chars} chars → {out / 'report.md'}")


if __name__ == "__main__":
    main()
