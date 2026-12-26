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
                                   and Sarvam Dictate listens again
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
| Product | Role |
|---|---|
| Bulbul (latest TTS model) | model under test, REST + HTTP streaming |
| Saaras | listener #1: speech-to-text round trip for every clip |
| Dictate | listener #2: independent verbatim transcript; a mismatch is only confirmed when both listeners agree |
| Sarvam Prism | judge: calibrated P(the audio says the script's words) |
| Sarvam 105B | explains flagged differences; fallback judge |
| Token Factory | serves Sarvam 105B and Sarvam Prism (`/v2/chat/completions`, `/v2/systemone`) |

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

### Two-listener confirmation

`uv run python -m vaanibench.listeners [results/<run>]` re-transcribes suspicious clips with **Saaras** and
**Dictate** and asks Prism about each transcript. "Both different" is a confirmed TTS problem; "split" means one
speech recogniser misheard, so check by ear. In the main runner, every clip Prism flags is double-checked this way.

## Live results

**https://atreay.github.io/vaani-bench/** — coverage, pass rates and playable sample clips, generated from real runs
by `uv run python -m vaanibench.site` (static files in `docs/`).

## Languages

Tested in all 11 supported languages: Hindi, Bengali, Tamil, Telugu, Kannada, Malayalam, Marathi, Gujarati,
Punjabi, Odia and English.

## Status

Work in progress during build week (Dec 25–30, 2026). Coming next: a story/audio-drama demo built on what the
harness shows works well, wider voice coverage, and a published findings report.
