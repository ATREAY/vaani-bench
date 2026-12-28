"""Test a Sarvam Voice Agent in a real voice call, end to end.

vaani-bench plays the caller: each caller line is spoken by the TTS model under test and streamed
into the agent as live audio (Voice Agents Python SDK, headless mode). The agent's replies come
back as audio plus the text it meant to say. For every agent turn we check two things:

1. **Did the voice say what the agent wrote?** Saaras transcribes the agent's audio and Sarvam
   Prism compares it with the agent's own text (the same check the main suite uses).
2. **Did the numbers survive?** Each scenario injects a bill (amount with paise, due date) as
   agent variables; we look for the rupees, the paise and the date in the text and in the audio.

Needs, in .env: VA_API_KEY, VA_ORG_ID, VA_WORKSPACE_ID, VA_AGENT_ID (the agent's id, e.g.
"Conversatio-..."). The agent needs a committed version and input variables named
user_name, account_number, amount_due, due_date (otherwise the injected bill is ignored and
the report says so).

    vaanibench agent                 # all scenarios
    vaanibench agent --only hi-paise
"""
from __future__ import annotations

import argparse
import asyncio
import io
import json
import os
import re
import time
import wave
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from .clients import Sarvam
from .config import ROOT, get_settings

RATE = 16000
FRAME = RATE * 2 // 50  # 20 ms of 16-bit mono PCM

# Each scenario: the bill injected into the agent, the caller's lines, and what must come through.
SCENARIOS = [
    {
        "id": "hi-paise",
        "lang": "hi-IN",
        "vars": {"user_name": "Manan", "account_number": "1234567890",
                 "amount_due": "₹2,450.75", "due_date": "15/01/2027"},
        "caller": ["हाँ, बोलिए।",
                   "मेरा कुल कितना बिल बाकी है? पैसे समेत पूरा अमाउंट बताइए।",
                   "ठीक है, धन्यवाद।"],
        "rupees": "2450", "paise": "75", "date": ("15", "2027"),
    },
    {
        "id": "hi-lakh",
        "lang": "hi-IN",
        "vars": {"user_name": "Priya", "account_number": "9876543210",
                 "amount_due": "₹1,24,509.50", "due_date": "01/02/2027"},
        "caller": ["जी, बताइए।",
                   "कितना बिल है और आख़िरी तारीख़ क्या है?",
                   "ठीक है, मैं भर दूँगी। धन्यवाद।"],
        "rupees": "124509", "paise": "50", "date": ("1", "2027"),
    },
    {
        "id": "en-switch",
        "lang": "en-IN",
        "vars": {"user_name": "Arjun", "account_number": "5550001112",
                 "amount_due": "₹3,099.25", "due_date": "20/01/2027"},
        "caller": ["Hello? Sorry, can you please speak in English?",
                   "Yes, this is Arjun speaking.",
                   "How much exactly do I owe, including paise, and by when?",
                   "Okay, thank you."],
        "rupees": "3099", "paise": "25", "date": ("20", "2027"),
    },
]

# Hard calls: each reuses a weak spot found in the TTS model (minus signs, rupee word in Tamil, number formats) and
# checks it through the whole agent pipeline. "facts": label -> ("must" | "must_not", regex); "must" passes when any
# agent turn matches, "must_not" passes when no turn does. Regexes run on the agent's text (plus a digits rewrite)
# and, separately, on what the listener heard.
HARD_SCENARIOS = [
    {
        "id": "hard-credit", "lang": "hi-IN",
        "vars": {"user_name": "Rohit", "account_number": "4455667788", "amount_due": "-₹350.50",
                 "due_date": "15/01/2027"},
        "caller": ["हाँ, मैं रोहित बोल रहा हूँ।", "मुझे इस बार कितना पैसा देना है?", "ठीक है, धन्यवाद।"],
        "facts": {"amount": ("must", r"350"),
                  "credit/minus said": ("must", r"माइनस|minus|ऋण|क्रेडिट|credit|refund|रिफंड|वापस|अधिक|extra|advance|जमा है|negative|नेगेटिव")},
    },
    {
        "id": "hard-5paise", "lang": "hi-IN",
        "vars": {"user_name": "Kavita", "account_number": "2233445566", "amount_due": "₹10,00,000.05",
                 "due_date": "15/01/2027"},
        "caller": ["जी, मैं कविता बोल रही हूँ।", "कुल कितना बिल है? पैसे भी बताइए।", "ठीक है, धन्यवाद।"],
        "facts": {"amount": ("must", r"1000000|10 ?लाख|दस लाख|ten lakh|10 lakh"),
                  "5 paise": ("must", r"1000000\.05|\b0?5\s*(पैसे|paise|paisa)|पाँच पैसे|पांच पैसे|five paise"),
                  "not 50 paise": ("must_not", r"1000000\.5\b|\b50\s*(पैसे|paise)|पचास पैसे|fifty paise")},
    },
    {
        "id": "hard-zero-paise", "lang": "hi-IN",
        "vars": {"user_name": "Sunil", "account_number": "3344556677", "amount_due": "₹1,500.00",
                 "due_date": "15/01/2027"},
        "caller": ["हाँ, सुनील बोल रहा हूँ।", "कितना बिल है?", "ठीक है, धन्यवाद।"],
        "facts": {"amount": ("must", r"1500|पंद्रह सौ|fifteen hundred|एक हज़ार पाँच सौ"),
                  "no '00 paise'": ("must_not", r"1500\.00|\b0?0\s*(पैसे|paise)|शून्य पैसे|zero paise")},
    },
    {
        "id": "hard-date-ddmm", "lang": "en-IN",
        "vars": {"user_name": "Neha", "account_number": "6677889900", "amount_due": "₹2,100.40",
                 "due_date": "03/04/2027"},
        "caller": ["Hello? Can you please speak in English?", "Yes, this is Neha.",
                   "What is the exact due date?", "Okay, thank you."],
        "facts": {"amount": ("must", r"2100"),
                  "3 April (Indian dd/mm)": ("must", r"\b0?3(rd)?\s*(of\s*)?april|april\s*0?3(rd)?\b|\bthird\s*(of\s*)?april|april\s*third|3 अप्रैल"),
                  "not 4 March": ("must_not", r"march\s*0?4|\b0?4(th)?\s*(of\s*)?march")},
    },
    {
        "id": "hard-zero-account", "lang": "hi-IN",
        "vars": {"user_name": "Imran", "account_number": "0012345678", "amount_due": "₹780.25",
                 "due_date": "15/01/2027"},
        "caller": ["हाँ जी, इमरान बोल रहा हूँ।", "मेरा अकाउंट नंबर एक बार दोहरा दीजिए।", "ठीक है, धन्यवाद।"],
        "facts": {"amount": ("must", r"780"),
                  "account with leading zeros": ("must", r"0012345678")},
    },
    {
        "id": "hard-tamil", "lang": "ta-IN",
        "vars": {"user_name": "Meena", "account_number": "1234509876", "amount_due": "₹2,450.75",
                 "due_date": "15/01/2027"},
        "caller": ["வணக்கம், தமிழில் பேச முடியுமா?", "ஆம், நான் மீனா பேசுகிறேன்.",
                   "எவ்வளவு பணம் கட்ட வேண்டும்?", "சரி, நன்றி."],
        "facts": {"switched to Tamil": ("must", r"[\u0b80-\u0bff]{3,}"),
                  "amount": ("must", r"2450"),
                  "75 paise": ("must", r"2450\.75|\b75\s*(பைசா|பைசே|paise)|எழுபத்தைந்து"),
                  "native rupee word": ("must", r"ரூபாய்|ரூபா"),
                  "no English 'rupees'": ("must_not", r"ருபீஸ்|ரூபீஸ்|rupees")},
    },
]

_HINDI_UNITS = {"पचहत्तर": "75", "पचास": "50", "पच्चीस": "25"}


def _digits(s: str) -> str:
    """Digits of a string, with common Indic digits mapped to ASCII and separators removed."""
    out = []
    for ch in s:
        if "0" <= ch <= "9":
            out.append(ch)
        elif "\u0966" <= ch <= "\u096f":  # Devanagari digits
            out.append(str(ord(ch) - 0x966))
        elif ch in ".":
            out.append(".")
        else:
            out.append(" ")
    return re.sub(r"\s+", " ", "".join(out))


def numbers_as_digits(s: Sarvam, text: str) -> str:
    """Agents often write amounts and dates as words ("दो हज़ार चार सौ पचास रुपये"). Sarvam 105B rewrites
    just the numbers as digits so the bill check can compare them; everything else is kept."""
    if not text:
        return ""
    try:
        return s.chat([{"role": "system", "content":
                        "Rewrite the user's sentence with every number, amount and date written as digits "
                        "(e.g. 'two thousand four hundred fifty rupees and seventy-five paise' -> "
                        "'2450 rupees and 75 paise'; 'पंद्रह जनवरी दो हज़ार सत्ताईस' -> '15 जनवरी 2027'). "
                        "Do not add, drop or correct anything else. Reply with the sentence only."},
                       {"role": "user", "content": text}], max_tokens=300).strip()
    except Exception:
        return ""


def interrupted(text: str, n: int = 4) -> bool:
    """True when the agent's logged text holds a cut-off sentence and its restart (the caller spoke over
    it): some run of `n` words appears twice. Only the restart is spoken, so text and voice differ."""
    w = re.findall(r"\w+", (text or "").lower())
    seen = set()
    for i in range(len(w) - n + 1):
        g = tuple(w[i:i + n])
        if g in seen:
            return True
        seen.add(g)
    return False


def number_check(text: str, sc: dict) -> dict:
    """Which parts of the bill appear in `text`: rupees, paise, due date."""
    raw = text or ""
    d = _digits(raw.replace(",", ""))
    rupees = sc["rupees"] in d.replace(" ", "")
    paise = (f"{sc['rupees']}.{sc['paise']}" in d.replace(" ", "")
             or bool(re.search(rf"\b{sc['paise']}\b\s*(paise|पैसे|paisa)", raw, re.I))
             or any(w in raw and v == sc["paise"] for w, v in _HINDI_UNITS.items())
             or bool(re.search(rf"(paise|पैसे)\D{{0,12}}\b{sc['paise']}\b", raw, re.I)))
    day, year = sc["date"]
    date = year in d and bool(re.search(rf"(?<!\d){int(day)}(?!\d)|(?<!\d)0{day}(?!\d)", d))
    return {"rupees": rupees, "paise": paise, "date": date}


def fact_check(text: str, sc: dict) -> dict:
    """Which of the scenario's facts hold in `text` (per turn; aggregated over turns in `aggregate`)."""
    if "facts" not in sc:
        return number_check(text, sc)
    raw = text or ""
    d = _digits(raw.replace(",", ""))
    hay = f"{raw} {d} {d.replace(' ', '')}"
    return {k: bool(re.search(rx, hay, re.I)) for k, (_, rx) in sc["facts"].items()}


def aggregate(per_turn: list[dict], sc: dict) -> dict:
    """'must' facts hold if any turn has them; 'must_not' facts hold if no turn matched the forbidden pattern."""
    if not per_turn:
        return {}
    kinds = {k: kind for k, (kind, _) in sc.get("facts", {}).items()}
    out = {}
    for k in per_turn[0]:
        hits = [t[k] for t in per_turn]
        out[k] = (not any(hits)) if kinds.get(k) == "must_not" else any(hits)
    return out


@dataclass
class Turn:
    text: list[str] = field(default_factory=list)  # what the agent wrote (its transcript messages)
    audio: bytearray = field(default_factory=bytearray)
    started: float = 0.0
    last_audio: float = 0.0


def _pcm_from_wav(data: bytes) -> bytes:
    with wave.open(io.BytesIO(data)) as w:
        assert w.getframerate() == RATE and w.getsampwidth() == 2 and w.getnchannels() == 1, \
            (w.getframerate(), w.getsampwidth(), w.getnchannels())
        return w.readframes(w.getnframes())


def _wav(pcm: bytes) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(RATE); w.writeframes(pcm)
    return buf.getvalue()


def _loud(pcm: bytes, thresh: float = 400.0) -> bool:
    import numpy as np
    a = np.frombuffer(pcm[: len(pcm) // 2 * 2], dtype=np.int16).astype(np.float32)
    return a.size > 0 and float(np.sqrt(np.mean(a * a))) > thresh


def _trim(pcm: bytes, pad: float = 0.3) -> bytes:
    """Cut the silence the agent streams before and after it speaks."""
    win = RATE * 2 // 20  # 50 ms
    loud = [i for i in range(0, len(pcm), win) if _loud(pcm[i:i + win])]
    if not loud:
        return b""
    p = int(pad * RATE) * 2
    return pcm[max(0, loud[0] - p): min(len(pcm), loud[-1] + win + p)]


def _caller_voice(lang: str) -> str | None:
    from .voices import available_voices
    want = f"_{lang[:2]}_"
    vs = [v for v in available_voices() if want in v]
    return vs[0] if vs else None


async def run_call(s: Sarvam, sc: dict, env: dict, out: Path, quiet_s: float = 2.2,
                   turn_timeout: float = 30.0) -> dict:
    import logging
    logging.getLogger("sarvam_conv_ai_sdk").setLevel(logging.ERROR)
    from pydantic import SecretStr
    from sarvam_conv_ai_sdk import AsyncSamvaadAgent, InteractionConfig, InteractionType, Role
    from sarvam_conv_ai_sdk.messages.types import UserIdentifierType

    # 1. Speak the caller's lines with the model under test (16 kHz PCM, what the agent expects).
    voice = _caller_voice(sc["lang"])
    caller_pcm = []
    for i, line in enumerate(sc["caller"]):
        params = {"speech_sample_rate": RATE}
        if voice:
            params["speaker"] = voice
        r = s.tts(line, sc["lang"], **params)
        if not r.ok:
            return {"id": sc["id"], "error": f"caller TTS failed: {r.status} {r.error}"}
        caller_pcm.append(_pcm_from_wav(r.audio))
        (out / f"{sc['id']}_caller{i}.wav").write_bytes(r.audio)

    turns: list[Turn] = []
    events: list[str] = []
    ended = asyncio.Event()

    def current() -> Turn:
        if not turns:
            turns.append(Turn(started=time.monotonic()))
        return turns[-1]

    async def on_audio(msg):  # the agent streams silence too: only loud chunks count as speech
        import base64
        chunk = base64.b64decode(msg.audio_base64)
        t = current()
        t.audio.extend(chunk)
        if _loud(chunk):
            if not t.started:
                t.started = time.monotonic()
            t.last_audio = time.monotonic()

    async def on_transcript(msg):
        if msg.role != Role.USER and msg.content:
            current().text.append(msg.content)

    async def on_event(ev):
        name = getattr(ev, "type", type(ev).__name__)
        events.append(str(name))
        if "end" in str(name).lower():
            ended.set()

    config = InteractionConfig(
        user_identifier_type=UserIdentifierType.CUSTOM, user_identifier=f"vaanibench-{sc['id']}",
        org_id=env["org"], workspace_id=env["ws"], app_id=env["agent"],
        interaction_type=InteractionType.CALL, sample_rate=RATE,
        agent_variables=sc["vars"],
    )
    agent = AsyncSamvaadAgent(api_key=SecretStr(env["key"]), config=config, audio_callback=on_audio,
                              transcript_callback=on_transcript, event_callback=on_event)

    sending = asyncio.Lock()
    silence = bytes(FRAME)

    async def pump_silence():  # a phone line is never truly silent: keep frames flowing
        while not ended.is_set():
            async with sending:
                if not agent.is_connected():
                    ended.set(); return
                try:
                    await agent.send_audio(silence)
                except Exception:
                    ended.set(); return
            await asyncio.sleep(0.02)

    async def wait_for_reply():
        t0 = time.monotonic()
        n = len(turns)
        while time.monotonic() - t0 < turn_timeout and not ended.is_set():
            await asyncio.sleep(0.1)
            t = turns[-1] if turns else None
            if t and t.last_audio > t0 and time.monotonic() - t.last_audio > quiet_s:
                return True
        return False

    interaction_id = None
    try:
        await agent.start()
        if not await agent.wait_for_connect(timeout=15.0):
            return {"id": sc["id"], "error": "could not connect (check IDs and that the agent is committed)"}
        interaction_id = agent.get_interaction_id()
        print("  connected; the agent speaks first", flush=True)
        pump = asyncio.create_task(pump_silence())

        def said():
            t = turns[-1] if turns else None
            return round(len(_trim(bytes(t.audio))) / (2 * RATE), 1) if t else 0.0

        await wait_for_reply()  # the agent greets first
        print(f"  agent  : spoke {said()} s", flush=True)
        for line, pcm in zip(sc["caller"], caller_pcm):
            print(f"  caller : {line}", flush=True)
            turns.append(Turn())  # whatever the agent says next belongs to a new turn
            async with sending:
                for i in range(0, len(pcm), FRAME):
                    if not agent.is_connected():
                        ended.set(); break
                    try:
                        await agent.send_audio(pcm[i:i + FRAME])
                    except Exception:
                        ended.set(); break
                    await asyncio.sleep(0.02)
            await wait_for_reply()
            print(f"  agent  : spoke {said()} s", flush=True)
            if ended.is_set() or not agent.is_connected():
                break
        await asyncio.sleep(1.0)
        interaction_id = agent.get_interaction_id() or interaction_id
        ended.set()
        pump.cancel()
    finally:
        try:
            await agent.stop()
        except Exception:
            pass

    print("  call ended; fetching the agent's text and checking each reply with Saaras + Prism ...", flush=True)
    # 2. The agent's own words: the live session doesn't stream them, the call-history API does.
    written = fetch_agent_lines(env, interaction_id) if interaction_id else []
    for x in turns:
        x.audio = bytearray(_trim(bytes(x.audio)))
    spoken = [x for x in turns if len(x.audio) > RATE // 2]  # at least 0.25 s of speech
    aligned = len(written) == len(spoken)

    # 3. Check every agent turn: voice vs text, and the bill numbers.
    rows = []
    for i, t in enumerate(spoken):
        text = (written[i] if i < len(written) else " ".join(t.text)).strip()
        wav = _wav(bytes(t.audio)) if t.audio else b""
        if wav:
            (out / f"{sc['id']}_agent{i}.wav").write_bytes(wav)
        heard, heard_lang = "", ""
        if wav and len(t.audio) > RATE:  # at least half a second of speech
            st = s.stt(wav, "unknown")
            heard = st.transcript if st.ok else ""
            heard_lang = st.language_code if st.ok else ""
        row = {"turn": i, "agent_text": text, "heard": heard,
               "seconds": round(len(t.audio) / (2 * RATE), 2),
               "numbers_in_text": fact_check(text + " " + numbers_as_digits(s, text), sc),
               "numbers_heard": fact_check(heard, sc)}
        row["interrupted"] = interrupted(text)
        if text and heard and not row["interrupted"]:
            v = s.verify(text, heard, heard_lang or sc["lang"], audio=wav)
            row.update(prism_p_same=v.get("prism_p_same"), same=v.get("judge_equivalent"),
                       issues=v.get("judge_issues"), second_listener_agrees=v.get("second_listener_agrees"))
        rows.append(row)

    said = aggregate([r["numbers_in_text"] for r in rows], sc)
    heard = aggregate([r["numbers_heard"] for r in rows], sc)
    used_vars = said.get("rupees", said.get("amount", True))
    return {"id": sc["id"], "lang": sc["lang"], "bill": sc["vars"], "interaction_id": interaction_id,
            "caller_voice": voice, "turns": rows, "events": events, "turns_aligned": aligned,
            "agent_lines": written,
            "agent_said": said, "voice_carried": heard, "variables_applied": used_vars,
            "voice_mismatch_turns": [r["turn"] for r in rows if r.get("same") is False
                                     and r.get("second_listener_agrees") is not False]}


def fetch_agent_lines(env: dict, interaction_id: str, tries: int = 8) -> list[str]:
    """The agent's turns as it wrote them, from the analytics transcript (may take a few seconds to appear)."""
    import httpx
    url = (f"https://apps.sarvam.ai/api/analytics/v1/{env['org']}/{env['ws']}/{env['agent']}"
           f"/transcripts/{interaction_id}")
    for k in range(tries):
        try:
            r = httpx.get(url, headers={"X-API-Key": env["key"]}, timeout=30)
            if r.status_code == 200:
                d = r.json()
                items = d if isinstance(d, list) else (d.get("items") or d.get("messages") or [])
                lines = [m.get("content") or "" for m in items if (m.get("role") or "") == "assistant"]
                if lines:
                    return lines
        except Exception:
            pass
        time.sleep(3 + 2 * k)
    return []


def report(results: list[dict]) -> str:
    L = ["# Voice Agent call test", "",
         "vaani-bench calls the agent, speaks the caller's lines with the TTS model under test, and "
         "checks each agent reply: does its voice say what it wrote, and do the bill's rupees, paise "
         "and due date come through?", "",
         "| Scenario | Bill | Agent said (₹ / paise / date) | Voice carried (₹ / paise / date) | Voice ≠ text turns |",
         "|---|---|---|---|---|"]
    yn = lambda d: " / ".join(("✓" if v else "✗") if k in ("rupees", "paise", "date") else f"{k} {'✓' if v else '✗'}"
                              for k, v in d.items())
    for r in results:
        if r.get("error"):
            L.append(f"| {r['id']} | – | error: {r['error']} | | |")
            continue
        note = "" if r["variables_applied"] else " (bill variables not applied?)"
        L.append(f"| {r['id']} | {r['bill']['amount_due']}, due {r['bill']['due_date']} | "
                 f"{yn(r['agent_said'])}{note} | {yn(r['voice_carried'])} | "
                 f"{', '.join(map(str, r['voice_mismatch_turns'])) or 'none'} |")
    L += ["", "## Turns", ""]
    for r in results:
        if r.get("error"):
            continue
        L.append(f"### {r['id']} (interaction `{r['interaction_id']}`)")
        for t in r["turns"]:
            flag = (" (caller interrupted: log holds the cut-off sentence too)" if t.get("interrupted")
                    else " **≠**" if t.get("same") is False else "")
            L.append(f"- turn {t['turn']} ({t['seconds']} s){flag}\n  - wrote: {t['agent_text'] or '–'}\n"
                     f"  - heard: {t['heard'] or '–'}")
        L.append("")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(prog="vaanibench agent", description=__doc__.splitlines()[0])
    ap.add_argument("--only", help="comma-separated scenario ids")
    ap.add_argument("--hard", action="store_true", help="run the hard calls (known TTS weak spots through the agent)")
    args = ap.parse_args()
    get_settings()  # loads .env
    env = {"key": os.environ.get("VA_API_KEY"), "org": os.environ.get("VA_ORG_ID"),
           "ws": os.environ.get("VA_WORKSPACE_ID"), "agent": os.environ.get("VA_AGENT_ID")}
    missing = [f"VA_{k}" for k, n in (("API_KEY", "key"), ("ORG_ID", "org"), ("WORKSPACE_ID", "ws"),
                                      ("AGENT_ID", "agent")) if not env[n]]
    if missing:
        raise SystemExit(f"Set {', '.join(missing)} in .env (see the module docstring).")
    pool = HARD_SCENARIOS if args.hard else SCENARIOS + HARD_SCENARIOS
    scs = [x for x in pool if (x["id"] in args.only.split(",")) if args.only] if args.only else \
        (HARD_SCENARIOS if args.hard else SCENARIOS)
    out = ROOT / "results" / f"{datetime.now():%Y%m%d-%H%M%S}-voiceagent"
    (out / "audio").mkdir(parents=True, exist_ok=True)
    s = Sarvam()
    results = []
    for sc in scs:
        print(f"[call] {sc['id']} ...", flush=True)
        try:
            r = asyncio.run(run_call(s, sc, env, out / "audio"))
        except Exception as e:
            r = {"id": sc["id"], "error": f"{type(e).__name__}: {e}"[:300]}
        results.append(r)
        print(f"  -> {r.get('error') or ('said ' + str(r['agent_said']) + ' heard ' + str(r['voice_carried']))}")
    (out / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2))
    (out / "report.md").write_text(report(results))
    print(f"report: {out / 'report.md'}")


if __name__ == "__main__":
    main()
