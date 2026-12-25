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
     └──────────────► if CER is high: Sarvam 105B judge ◄─────────────┘
                      (is "₹1,24,500" == "one lakh twenty four thousand…"?)
                                         │
                                         ▼
                              flags ──► Markdown report
```

* **Round-trip intelligibility**: every clip is transcribed by **Saaras** and compared with the script
  (character/word error rate, dropped words, tags spoken aloud).
* **LLM judge**: character error rate can't tell a dropped word from "₹1,24,500" being read as
  "one lakh twenty four thousand…". When it's high, **Sarvam 105B** decides whether the meaning really differs,
  which removes false alarms.
* **Baseline comparison**: the same cases can be run on a reference model to show what the new model improves.
* **Behaviour vs. documentation**: each case states the documented outcome (e.g. 400 for invalid input) and
  the harness flags any difference.

### Sarvam products used
| Product | Role |
|---|---|
| Bulbul (latest TTS model) | model under test, REST + HTTP streaming |
| Saaras | speech-to-text round trip |
| Sarvam 105B | equivalence judge |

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

## Status

Work in progress during build week (Dec 25–30, 2026). Coming next: a story/audio-drama demo built on what the
harness shows works well, wider voice coverage, and a published findings report.
