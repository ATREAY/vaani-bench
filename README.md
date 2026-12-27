# vaani-bench

**An automated stress-testing harness for Indian-language text-to-speech.**
Built for the Sarvam Year-End Hackathon, *Beta Testers* track, to put **Sarvam's latest TTS model** through its paces before public launch.

Listening to a handful of clips by hand doesn't scale and misses things. vaani-bench generates speech for
dozens of targeted test cases, **listens back** with Sarvam's speech recogniser, scores every clip, and
writes a report of what broke, with request IDs, audio and transcripts, so the feedback can be acted on.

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
  letter-by-letter URL, a spoken unknown tag and a misread unit). Run it with `uv run python -m vaanibench.judges`.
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

## Quick start

```bash
git clone https://github.com/ATREAY/vaani-bench.git && cd vaani-bench
uv sync                         # or: pip install "sarvamai==0.1.54a1"
cp .env.example .env            # add your SARVAM_API_KEY (and TTS_MODEL)
uv run python -m vaanibench.run --suite core            # full suite
uv run python -m vaanibench.run --only emotion_tag      # one category
uv run python -m vaanibench.run --baseline              # compare with a baseline model
```

### Controlled experiments

```bash
uv run python -m vaanibench.experiments tags      # do emotion/sound tags measurably change the voice?
uv run python -m vaanibench.experiments params    # do pace/pitch/loudness do what they claim?
uv run python -m vaanibench.experiments voices    # sweep every available voice
uv run python -m vaanibench.experiments load      # latency and limits under concurrent load
uv run python -m vaanibench.contract              # raw-HTTP contract probes: Unicode, validation, formats, streaming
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

`uv run python -m vaanibench.cloning` tests Sarvam's Instant Voice Cloning beta end to end: voice creation and its
quality checks, cross-lingual generation scored with Saaras + Prism, speaker pitch similarity, duration and pace controls,
every documented validation error, QC latency, streaming, watermark detection and clean-up. Reference clips are stock
TTS voices, not real people.

### Autonomous bug hunter

`uv run python -m vaanibench.hunter --rounds 4 --budget 2000` — Sarvam 105B acts as a QA engineer: it reads the
model's features and the issues already known, proposes new adversarial test cases with a hypothesis each, and the
harness speaks, transcribes (Saaras + Dictate) and judges them (Prism). Every failure is re-run; only failures that
reproduce are kept, then 105B triages them into real bugs, expected behaviour or bad tests, and drills into confirmed
weak spots in the next round. A hard character budget caps spending.

### Auditor: are the findings real?

`uv run python -m vaanibench.auditor --runs 3` re-checks reported bugs so that nothing in the findings rests on one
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
| `python -m vaanibench.listeners` | re-checks suspicious clips with two independent listeners (Saaras + Dictate) |
| `python -m vaanibench.crosslingual` | one test written once, translated into 10 Indian languages, spoken, heard and translated back; separates speech errors from translation errors |
| `python -m vaanibench.docread` | printed notice (PDF) → Document AI → TTS → Saaras, each stage scored |
| `python -m vaanibench.cloning` | Instant Voice Cloning beta, end to end |
| `python -m vaanibench.extras` | documented "no effect" parameters, bitrate, WebSocket rejection |

## Languages

Tested in all 11 supported languages: Hindi, Bengali, Tamil, Telugu, Kannada, Malayalam, Marathi, Gujarati,
Punjabi, Odia and English (8 voices × 11 languages matrix, cross-lingual meaning check in the 10 Indian languages).

## Status

Work in progress during build week (Dec 25–30, 2026). Coming next: a story/audio-drama demo built on what the
harness shows works well, wider voice coverage, and a published findings report.
