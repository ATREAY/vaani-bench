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

## 2026-12-25 — Background and deep studies

### What passed
- **Long-form audio:** stories of 790–1,047 characters split into chunks stay word-perfect, and the voice
  stays consistent across chunks (loudness drift ≤ 0.3 dB, pitch drift ≤ 2.3%).
- **Streaming is about 8–10× faster than real time:** 23.6 s of audio arrives in 2.4 s, and a player never needs to buffer ahead.
- **High sample rates are genuinely wide-band:** 48 kHz output carries energy right up to 24 kHz.
- **Cancelled streams free their concurrency slot immediately.**
- **Numbers, dates, times and percentages** are read correctly in 8 Indian languages, including lakh-format amounts.
- **Expressive tags still work at extreme pace:** sound tags scale with pace, and shout/whisper are preserved.

### New issues reported to the team (details private)
| # | Area | Type |
|---|---|---|
| 23 | Localisation | The currency symbol is read as the English word "rupees" in several languages, not the native word |
| 24 | Text normalisation | A hyphenated alphanumeric code (e.g. a seat number) is merged, which changes its meaning |
| 25 | Text normalisation | A unit slash ("mg/day") is read as "by", and a numeric range dash ("7–10") is dropped |
| 26 | Prosody | English yes/no questions without inversion get little or no rising intonation (Hindi/Bengali do rise) |
| 27 | Prosody | Very short replies in some languages have long trailing silence (up to ~1.5 s) |
| 28 | Prosody | A one-word question is spoken as a statement |
| 29 | Rate limiting | Two different 429 causes share one error code; only the message text tells them apart |
| 30 | Docs | The enforced per-minute limit is higher than documented |
| 31 | Latency | Time to first audio when streaming grows for longer inputs (worst case ~1.9 s) |

## 2026-12-25 — Coverage matrix, tag placement, more normalisation, judge study

### What passed
- **Voice × language matrix:** 8 voices × 11 languages, all 88 combinations word-perfect.
- **Emotion switching mid-sentence** works, and tag parsing is lenient (`<HAPPY>`, `< happy >`, `[ LAUGH ]`).
- **Romanised Indian-language text** (Hinglish etc. in Latin script) is read well (CER ≤ 0.06).
- **Crore amounts, °C, Roman numerals and km/h** are read correctly.

### Judge study
Sarvam Prism vs. Sarvam 105B on 22 hand-labelled (script, transcript) pairs, half equivalent and half real errors:
Prism 22/22 at P(same) ≥ 0.9, 105B 19/22. Prism is now the deciding judge in the harness (the threshold was chosen
on this same set, so a larger held-out set is still needed).

### New issues reported to the team (details private)
| # | Area | Type |
|---|---|---|
| 32 | Text normalisation | Unicode fraction characters are silently dropped |
| 33 | Tags | A sound tag placed inside a word breaks the word, with no warning |
| 34 | Tags | A dangling emotion tag at the end of the text is silently ignored (other tag problems do warn) |
| 35 | Pronunciation | A common English word at sentence start is consistently misheard on round trip |
| 36 | Text normalisation | An Indian honorific abbreviation expands inconsistently |
