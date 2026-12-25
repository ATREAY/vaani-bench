# Findings log

Results from running vaanibench against **Sarvam's latest TTS model** (beta, pre-release).
Bug details, with request IDs and reproduction steps, are shared privately with the Sarvam team. This log
records what was found and when.

## 2026-12-25 — Day 1

### Coverage
| Run | Scope | Result |
|---|---|---|
| Core suite | 78 cases, 10 categories, plus a baseline model on the same cases | 75/78 behaved as documented |
| Voice sweep | all 224 voices, each speaking its own language | 222/224 worked, median CER 0.000 |
| Tag experiment | 12 expressive tags × 4 voices, neutral repeated 3× per voice | see below |
| Parameter experiment | pace / pitch / loudness, 5 values × 3 voices | see below |
| Load test | 1 / 10 / 20 concurrent requests, REST and streaming | see below |

### Headline numbers
- **Intelligibility:** median CER **0.000** across 11 languages. Every language came back word-perfect
  through the Saaras round trip, including languages with no native voice.
- **Latency:** REST p50 **~1.0 s** (real-time factor ~0.2); streaming time-to-first-byte p50 **~0.3 s**.
- **Expressive tags vs. baseline model:** the baseline model read tag markup aloud as words in 11 of 11 tagged
  cases. The new model handled all of them cleanly.
- **Sound tags** (laugh, cry, sigh, cough) produce clearly measurable non-speech audio: 14/16 checks passed,
  adding about 1–4 s.
- **Pace and pitch** behave as documented (duration ≈ 1/pace; pitch rises steadily, e.g. 76 → 132 Hz).

### Issues reported to the team (details private)
| # | Area | Type |
|---|---|---|
| 1 | Language support | A language's voices are listed as compatible, but requests in that language are rejected |
| 2 | Language support | Two languages are accepted but have no native voices |
| 3 | SDK | SDK type hints list voices the API rejects for this model |
| 4 | Input validation | A documented 400 error is not raised (a 200 with audio is returned) |
| 5 | Tags | Unknown sound tags are spoken aloud with no warning (unknown emotion tags *do* warn) |
| 6 | Tags | SSML markup is spoken aloud as words, with no warning |
| 7 | Text normalisation | URLs are spelled out letter by letter |
| 8 | Rate limiting | An undocumented concurrency limit applies (429 "too many in flight"), much stricter for streaming |
| 9 | Determinism | The same request gives durations varying up to ~±25% and there is no seed parameter |
| 10 | Loudness | Gains above 1.0 are compressed (×2.5 gives ~+6 dB, not +8 dB) and peaks hit 0 dBFS |
| 11 | SDK | The SDK's default chat method rejects a `reasoning_effort` value that its own types allow |

### Open questions (need human listening)
- Some emotion tags (angry, confused, happy) showed **no consistent acoustic change** on simple measures
  (loudness, pitch, pitch spread, timing). They may still be audible as timbre or prosody, so listening tests are next.
- `<shout>` raises pitch strongly (+71 to +103 Hz) but barely changes loudness, possibly because of loudness normalisation.

## 2026-12-25 — Contract probes (raw HTTP, `vaanibench/contract.py`)

60 raw-HTTP probes (Unicode, character counting, validation, audio formats, streaming), plus checks on
pronunciation dictionaries and on tags in more languages.

### What passed
- **Unicode:** emoji are skipped, ZWJ/ZWNJ and control characters are ignored, NFC and NFD text give the same
  result, Devanagari/Bengali digits are read as numbers, and Urdu script under hi-IN is spoken correctly.
- **Character limit** is counted in Unicode code points (500 Hindi code points accepted, 501 rejected; emoji
  are not double-counted).
- **Audio formats:** every codec (wav, mp3, aac, flac, opus, linear16, mulaw, alaw) decodes, and WAV headers
  match all 7 requested sample rates, on both REST and streaming. Stream bitrates are respected.
- **Pronunciation dictionaries** work with this model over both REST and streaming.
- **Expressive tags** work in Tamil, Bengali, Telugu, Marathi and Kannada (CER 0.00, no tags spoken).
- Authentication, malformed JSON, whitespace-only and emoji-only text, and out-of-range values all get clean errors.

### New issues reported to the team (details private)
| # | Area | Type |
|---|---|---|
| 12 | Text normalisation | HTML entities are spoken literally (e.g. "and amp") |
| 13 | Text normalisation | Markdown symbols are spoken (e.g. "underscore"), which matters for LLM → TTS pipelines |
| 14 | Robustness | Repeated punctuation ("!!!!!!") adds filler sounds that aren't in the text (2/3 runs vs 0/3 control) |
| 15 | Error messages | A validation error suggests a parameter that this model rejects |
| 16 | Error messages | The invalid-model error lists the valid models without the one being tested |
| 17 | Dictionaries API | Errors use a different body shape (no error code or request ID) and vague messages |
| 18 | Dictionaries API | Deleting a non-existent dictionary returns HTTP 200 (with `success: false`) instead of 404 |
| 19 | Docs | Streaming with an unknown dictionary is documented as 500; the API (correctly) returns 404 |
| 20 | Error messages | The malformed-JSON error gives a bare character offset with no context |
| 21 | Docs | Omitting `language_code` works (auto-detect) but is undocumented and triggers a quality-check warning |
| 22 | Speech-to-text | With a mismatched `language_code`, Saaras "transcribe" mode silently **translates** instead of transcribing |
