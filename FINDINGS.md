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
