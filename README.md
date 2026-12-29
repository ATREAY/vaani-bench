# vaani-bench

![issues found](https://img.shields.io/badge/issues_found-71-d64541) ![audited](https://img.shields.io/badge/re--verified_27--28_Dec-38_issues-2e8b57) ![languages](https://img.shields.io/badge/languages-11-2d5bd7) ![Sarvam products](https://img.shields.io/badge/Sarvam_products-10-2d5bd7) ![tests](https://img.shields.io/badge/offline_tests-22_passing-2e8b57) ![license](https://img.shields.io/badge/license-MIT-555)

**An automated stress-testing harness for Indian-language text-to-speech.**
Built for the Sarvam Year-End Hackathon, *Beta Testers* track, to put **Sarvam's latest TTS model** through its paces before public launch.

Listening to a handful of clips by hand doesn't scale and misses things. vaani-bench generates speech for
dozens of targeted test cases, **listens back** with Sarvam's speech recogniser, scores every clip, and
writes a report of what broke, with request IDs, audio and transcripts, so the feedback can be acted on.

[![vaani-bench results site](docs/screenshot.png)](https://atreay.github.io/vaani-bench/)
*The [live results page](https://atreay.github.io/vaani-bench/): a plain-language verdict, playable clips with what the AI listener heard, and the findings.*

## In 60 seconds

| | |
|---|---|
| **What it is** | An automated beta tester: it makes Sarvam's latest TTS model speak hundreds of targeted cases in 11 languages, listens back with two Sarvam speech models (Saaras, Dictate), and lets Sarvam Prism decide whether the words match. |
| **What it found** | **71 issues** across the TTS model (46), the voice-cloning beta (15), Voice Agents (1) and four other Sarvam APIs (9), from about 1,730 checked clips. The ones that matter most are money: a negative amount spoken as positive, "₹500/-" read as "500 rupees by", "₹2.5L" read as "2.5 rupees L". |
| **Why you can trust it** | Every key finding was re-run by an independent auditor: 3 fresh generations, 3 listeners, a control sentence that must come out clean. 38 issues were reproduced again on 27–28 Dec; one that didn't reproduce was **withdrawn**, and two were corrected. |
| **Did it help?** | The full report (inputs, request IDs, audio) went to Sarvam. Their support team reviewed it, checked the Voice Agents calls, and shared it with the TTS, voice-cloning and Voice Agents teams. |
| **How it's built** | One command (`vaanibench`) for the suite, experiments, cloning tests, live phone calls through Sarvam Voice Agents, an AI bug hunter (Sarvam 105B plans new tests) and the auditor. 10 Sarvam products, 22 offline tests, a live results site. |
| **What worked well** | Word-perfect intelligibility in 11 languages, 222 of 224 voices working, expressive tags applied rather than read aloud, about 1 s per sentence, and every amount and date carried correctly through live agent calls. |

## Start here

```bash
git clone https://github.com/ATREAY/vaani-bench.git && cd vaani-bench
uv sync                                   # installs everything, including the `vaanibench` command
cp .env.example .env                      # add your SARVAM_API_KEY
uv run vaanibench                         # lists every tool and roughly what it costs
uv run vaanibench run --only language     # 11 clips, one per language, ~1 minute
```

Then open the `report.md` path it prints. Not a programmer? The
[live results page](https://atreay.github.io/vaani-bench/) shows the same idea with playable clips, in plain words.

| Want to… | Command |
|---|---|
| run the full 78-case suite | `uv run vaanibench run` |
| let an AI agent look for new bugs | `uv run vaanibench hunt --rounds 1 --budget 400` |
| re-check that reported bugs are real | `uv run vaanibench audit --runs 3` |
| test the voice-cloning beta | `uv run vaanibench clone` (then `clone2`–`clone4`) |
| combine everything into one report | `uv run vaanibench summary` → [REPORT.md](REPORT.md) |
| run the offline tests | `uv run pytest -q` |

**Results so far:** 71 issues across the latest TTS model, the voice-cloning beta and five other Sarvam products,
from about 1,730 checked clips; 38 re-verified on 27–28 Dec by the auditor, direct API checks or live calls. Summary in [REPORT.md](REPORT.md),
dated log in [FINDINGS.md](FINDINGS.md).

## How it works

```
 test case ──► TTS (model under test) ──► audio ──► Saaras STT ──► transcript
     │                                      │                         │
     │                                      ▼                         ▼
     │                               latency, RTF,            CER / WER vs. script,
     │                               duration, warnings       missing words, tags read aloud
     │                                                                │
     └────────► if CER > 0.05: Sarvam Prism decides P(same) ◄────────┘
                (is "₹1,24,500" == "one lakh twenty four thousand…"?)
                 if P(same) < 0.9: Sarvam 105B explains what differs
                                         │
                                         ▼
                              flags ──► Markdown report
```

* **Round-trip intelligibility**: every clip is transcribed by **Saaras** and compared with the script
  (character/word error rate, dropped words, tags spoken aloud).
* **Two-stage judge**: character error rate can't tell a dropped word from "₹1,24,500" being read as
  "one lakh twenty four thousand…". **Sarvam Prism** returns a calibrated probability that the transcript says
  the same thing as the script (threshold 0.9); when it doesn't, **Sarvam 105B** writes a short explanation of
  what differs. On 22 hand-labelled pairs, Prism scored 22/22 and 105B alone 19/22 (105B accepted a
  letter-by-letter URL, a spoken unknown tag and a misread unit). Run it with `uv run vaanibench judges`.
* **Baseline comparison**: the same cases can be run on a reference model to show what the new model improves.
* **Behaviour vs. documentation**: each case states the documented outcome (e.g. 400 for invalid input) and
  the harness flags any difference.

### Sarvam products used
Every product has a job in the harness; none is called just to be listed.

| Product | Role in vaani-bench | Where |
|---|---|---|
| **Bulbul** (latest TTS model) | model under test: REST, HTTP streaming, every voice, tag and parameter | `run.py`, `experiments.py`, … |
| **Saaras** | listener #1: transcribes every clip for the round-trip check | `clients.stt` |
| **Dictate** | listener #2: independent verbatim transcript; a mismatch is only "confirmed" when both listeners agree | `clients.dictate`, `listeners.py` |
| **Sarvam Prism** | judge: calibrated P(same words) and P(same facts) | `clients.judge_prism*` |
| **Sarvam 105B** | explains flagged differences; plans and triages tests in the autonomous bug hunter (its explanations are fact-checked by the auditor) | `clients.judge_equivalence`, `hunter.py` |
| **Token Factory** | serves 105B and Prism (the `/v2` chat and decision endpoints) | `clients.chat`, `clients.judge_prism` |
| **Sarvam Translate / Mayura** | generates the same test in 10 Indian languages and translates transcripts back to check meaning | `crosslingual.py` |
| **Document AI** | parses printed notices (PDF) for the "read this notice aloud" test | `docread.py` |
| **Content Studio** (Instant Voice Cloning API) | beta voice-cloning study: create voices, cross-lingual cloning, QC, streaming, watermark | `cloning.py` |
| **Voice Agents** (Samvaad: Python SDK + analytics API) | real voice calls to a bill-reminder agent: the caller is voiced by the model under test, the agent's speech is checked for the bill's rupees, paise and due date | `voiceagent.py` |

## Test suite (`core`, 78 cases)

| Category | What it probes |
|---|---|
| language | 11 languages, native voices; borrowed voices where none exist |
| emotion_tag / sound_tag | every expressive tag, English and Hindi |
| tag_robustness | unknown, stacked, closing, lowercase, SSML, tags-only, mid-sentence tags |
| normalization | OTPs, ₹ amounts (lakh format), dates, phone numbers, abbreviations, URLs |
| code_mix | Hinglish (Devanagari and romanised), Tanglish |
| length | 1 word, exactly at the limit, one over the limit |
| params | pace, pitch, loudness, sample rates, codecs |
| errors | out-of-range values, invalid voices, unsupported languages |
| streaming | time-to-first-byte, stream-specific limits |

## More ways to run it

```bash
uv run vaanibench run --only emotion_tag      # one category
uv run vaanibench run --baseline              # compare with a baseline model
```

### Controlled experiments

```bash
uv run vaanibench experiments tags      # do emotion/sound tags measurably change the voice?
uv run vaanibench experiments params    # do pace/pitch/loudness do what they claim?
uv run vaanibench experiments voices    # sweep every available voice
uv run vaanibench experiments load      # latency and limits under concurrent load
uv run vaanibench contract              # raw-HTTP contract probes: Unicode, validation, formats, streaming
```

`contract.py` bypasses the SDK so client-side validation can't hide server behaviour, and decodes every
returned file with `ffprobe` to check its codec, sample rate and bitrate against the request.

The tag experiment uses signal processing (`vaanibench/analysis.py`: loudness, pitch via autocorrelation,
pitch spread, voiced ratio, pauses, clipping). Each tag is compared with a neutral reference generated several
times, and a change only counts if it's larger than the model's own run-to-run variation.

Each run writes `results/<run-id>/` with `report.md`, `results.jsonl` and all audio. Findings so far are in
[FINDINGS.md](FINDINGS.md).
Model IDs are kept out of results (error messages are redacted), so reports can be shared.

### Voice cloning (beta)

`uv run vaanibench clone` tests Sarvam's Instant Voice Cloning beta end to end: voice creation and its
quality checks, cross-lingual generation scored with Saaras + Prism, speaker pitch similarity, duration and pace controls,
every documented validation error, QC latency, streaming, watermark detection and clean-up. Reference clips are stock
TTS voices, not real people.

### Voice Agents: does the voice hold up in a real call?

`uv run vaanibench agent` places live voice calls to a Sarvam Voice Agent (a fictional electricity company's
bill-reminder agent, "Vaani Power"). Each call injects a bill as agent variables (amount with paise, due date, account
number). vaani-bench plays the caller: its lines are spoken by the TTS model under test and streamed in as audio
through the Voice Agents Python SDK. The agent's replies are recorded, its own text is fetched from the analytics API,
and for every turn Saaras + Prism check that the voice said what the agent wrote and that the rupees, the paise and the
date came through. Turns where the caller cut the agent off are recognised, so they aren't miscounted as voice errors.

First run (3 calls, Hindi and English, including a lakh amount and a mid-call switch to English): the agent's voice
carried every amount, paise value, date and account number correctly.

`uv run vaanibench agent --hard` sends known weak spots through the whole agent: a credit (negative bill), 5 paise on
₹10 lakh, ₹1,500.00, an ambiguous dd/mm date, an account number with leading zeros, and a caller who switches to Tamil.
All passed except one, confirmed in 3 of 3 calls: **a credit of ₹350.50 loses its minus sign, so the agent asks the
customer to pay it** (issue 70).

### Autonomous bug hunter

`uv run vaanibench hunt --rounds 4 --budget 2000` — Sarvam 105B acts as a QA engineer: it reads the
model's features and the issues already known, proposes new adversarial test cases with a hypothesis each, and the
harness speaks, transcribes (Saaras + Dictate) and judges them (Prism). Every failure is re-run; only failures that
reproduce are kept, then 105B triages them into real bugs, expected behaviour or bad tests, and drills into confirmed
weak spots in the next round. A hard character budget caps spending.

### Auditor: are the findings real?

`uv run vaanibench audit --runs 3` re-checks reported bugs so that nothing in the findings rests on one
lucky run or on an LLM's opinion. Each bug is written as a fixed check ("the word *minus* must be heard"), synthesised
fresh several times, and transcribed by three listeners: Saaras told the language, Saaras with automatic language
detection, and Dictate. A run counts only if 2 of 3 listeners agree; a bug is confirmed only if most runs reproduce it,
and intermittent bugs are labelled as such. Control sentences that the model handles correctly must come out clean, so
the auditor can't "find" bugs that aren't there. It also checks that every word quoted in the bug hunter's 105B
explanations really appears in the script or a transcript.

First audit: 9 reported bugs reproduced in 3 of 3 runs, all controls clean, and one of our own reports (a phrase dropped
after a laugh tag) corrected from "voice-specific" to "intermittent, about 1 in 3 runs".

### More studies

| Command | What it checks |
|---|---|
| `vaanibench listeners` | re-checks suspicious clips with two independent listeners (Saaras + Dictate) |
| `vaanibench crosslingual` | one test written once, translated into 10 Indian languages, spoken, heard and translated back; separates speech errors from translation errors |
| `vaanibench docread` | printed notice (PDF) → Document AI → TTS → Saaras, each stage scored |
| `vaanibench clone` | Instant Voice Cloning beta, end to end |
| `vaanibench extras` | documented "no effect" parameters, bitrate, WebSocket rejection |
| `vaanibench longrun` / `deep` / `limits` / `more` | long-form stitching, numbers in 8 languages, determinism, prosody, latency vs length, concurrency, coverage matrix |
| `vaanibench voicestress` | one hard sentence through many voices |
| `vaanibench dictionary` / `edges` | pronunciation dictionary × tags; REST vs stream parity and odd inputs |
| `vaanibench tokenfactory` / `stt` | Token Factory contract (seeds, reasoning, decisions, embeddings); Saaras modes, timestamps, diarization |

## Languages

Tested in all 11 supported languages: Hindi, Bengali, Tamil, Telugu, Kannada, Malayalam, Marathi, Gujarati,
Punjabi, Odia and English (8 voices × 11 languages matrix, cross-lingual meaning check in the 10 Indian languages).

## Tests and reliability

* `uv run pytest -q` runs 22 offline tests of the parts that decide what counts as a bug: error rates, tag handling,
  which language the listener is told, the auditor's voting rule, the site's diff marks and the voice-agent bill check.
* Every reported bug goes through the auditor before it is called confirmed, and intermittent ones are labelled.
* A first-time-user test (Checkpoint 3) showed the results page was full of jargon; it now opens with a plain-language
  verdict, a glossary, and a plain "real mistake / same words written differently" label under every clip.

## Status

**Shipped** (Dec 29, 2026). Every command in this README works end to end: the core suite, the experiments, voice
cloning, the Voice Agents call test, the bug hunter, the auditor, the combined report and the results site.

## How the findings reached Sarvam

- Summaries are public in [FINDINGS.md](FINDINGS.md) and [REPORT.md](REPORT.md). Exact inputs, request IDs and audio
  are kept private, because the model under test is not released yet.
- The full report (71 issues, each with its evidence) went to Sarvam through the hackathon feedback form and by email.
  Sarvam's support team confirmed on 28 Dec that it was shared with the teams that own the TTS model, the voice-cloning
  beta and Voice Agents, and asked for the audio of the five key issues, which was sent.

## License

MIT, see [LICENSE](LICENSE).
