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
| 8 | Rate limiting | An undocumented concurrency limit applies (429 "too many in flight"): about 4 in-flight requests, with separate pools for REST and streaming |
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
| 21 | Docs | Omitting `language_code` works (auto-detect) but is undocumented (the quality-check warning it used to trigger no longer appears, re-checked 28 Dec) |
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

## 2026-12-25 — Instant Voice Cloning (beta)

Voice cloning is also marked beta in Sarvam's docs, so the harness now covers it too
(`uv run python -m vaanibench.cloning`). Reference clips are Sarvam's own stock TTS voices, never a real person's voice,
and every voice created is deleted at the end.

### What passed
- Voice creation: auto-transcript of the reference was word-perfect in English and Hindi; the documented 422 quality
  checks (too short, no speech) and 400 content-type check work exactly as described.
- **Cross-lingual cloning works:** an English voice speaks Hindi, Tamil, Bengali and Assamese correctly, and keeps
  its pitch (101–110 Hz against the source's 107 Hz; a different voice is 176 Hz).
- All 11 documented validation errors return 400 with clear, actionable messages.
- Duration padding, pace, sample rate, the 15-second reference limit, the 1,000-character limit, streaming
  (first audio in ~0.7 s), QC latency (lower than documented) and voice deletion all behave as documented.
- Cloned audio is detected as watermarked by Sarvam's detector.

### New issues reported to the team (details private)
| # | Area | Type |
|---|---|---|
| 37 | Output quality | Short texts sometimes get extra, made-up speech appended (about 1 in 4 clips), with QC on or off |
| 38 | Duration control | A maximum duration shorter than the reference clip makes the output longer, filled with nonsense |
| 39 | Quality control | QC "flags" a high error rate, but the flag isn't exposed anywhere in the response |
| 40 | Rate limiting | Voice creation has an undocumented rate limit, and its 429 has no Retry-After or request ID |
| 41 | API consistency | An unknown voice ID is 400 on generate but 404 on get |
| 42 | Docs | The watermark-detection endpoint and which outputs are watermarked are undocumented |
| 43 | API consistency | Two different error formats within the voice-cloning API |
| 44 | Output quality | Over WebSocket, cloned speech often gets made-up words inserted mid-sentence (far more often than over REST) |
| 45 | API consistency | A WebSocket error frame's message and code disagree on the status |
| 46 | Docs | The documented WebSocket language lock isn't enforced |

### Latest TTS model: documented "no effect" parameters and transports
Checked and **confirmed as documented**: temperature, text preprocessing and response caching have no measurable effect
on the latest model (temperature 0.01 vs 1.0 gave the same spread); out-of-range values are rejected clearly; streaming
bitrate works (32k vs 192k), and WebSocket requests get a clear "not available on this endpoint" error.

## 2026-12-25 — More Sarvam products as test infrastructure, and an autonomous bug hunter

### What passed
- **Two independent listeners agree:** every voice-cloning failure above was confirmed by both Saaras and Dictate (0 disagreements).
- **Speech is correct in all 10 Indian languages** in a cross-lingual check (one medical and one travel instruction,
  translated with Sarvam Translate, spoken, transcribed and translated back).
- **Reading printed notices aloud works:** Document AI parsed Hindi, Tamil and Bengali notices perfectly, and the
  spoken result matched the notice end to end.

### New issues reported to the team (details private)
| # | Area | Type |
|---|---|---|
| 47 | Output quality | The last digit of an alphanumeric code can be dropped when a sound tag ends the text (found by the bug-hunting agent) |
| 48 | Sarvam Translate | One translation model loses a negation in a medical instruction for some languages (Punjabi still reproduces on 28 Dec; Gujarati now correct; the other model is correct) |

## 2026-12-26 — Bug-hunting agent rounds, voice cloning round 2, and the rest of the platform

### What passed
- **Streaming matches REST:** tags and numbers come out the same over the HTTP stream as over REST.
- **Text in the "wrong" language is still spoken correctly**, in the language it is written in, with a quality warning.
- **Pronunciation dictionaries work on the latest model for ordinary words.**
- **Two voices cloned from the same reference keep the same identity** (pitch within a few Hz of the source).
- **Speech-to-text modes, keyterms and speaker separation** (with a pause between turns) all work as documented.
- **Translation options** (tone, speaker gender, numeral style) change the output exactly as documented.

### New issues reported to the team (details private)
| # | Area | Type |
|---|---|---|
| 49 | Output quality | A common Latin-script unit abbreviation inside an Indian-language sentence is read as gibberish (found by the agent) |
| 50 | Token Factory | A model advertised as seed-reproducible does not reproduce outputs for the same seed |
| 51 | Token Factory | Some models accept a reasoning setting the model list says they don't support |
| 52 | Transliteration | Romanising Indian-language text swaps in Hindi words instead of keeping the original words, in most languages |
| 53 | Language ID | Some romanised and closely related languages are mislabelled |
| 54 | Output quality | A common "number" abbreviation is read as a word that sounds like a different number in some Indian languages (found by the agent) |
| 55 | Localisation | Morning/evening markers are dropped from times in Indian-language sentences |
| 56 | Speech to text | Word-level timestamps are not returned when requested |
| 57 | Translation | An error message names a different value than the one sent |
| 58 | Translation | Native-script output options handle the rupee symbol inconsistently |
| 59 | Output quality | A negative amount of money is spoken as a positive one (found by the agent) |
| 60 | Output quality | Runs of repeated letters (as in masked card numbers) lose characters |
| 61 | Withdrawn | Withdrawn on re-check (28 Dec): could not be reproduced in 3 of 3 runs |
| 62 | Voice cloning (beta) | Expressive markup is read aloud with a cloned voice, without a warning |
| 63 | Voice cloning (beta) | Unsupported parameters are accepted silently |
| 64 | Voice cloning (beta) | The latest model's text-normalisation issues also affect cloned voices |
| 65 | Pronunciation dictionary | Dictionary entries for abbreviations are ignored on the latest model, so the documented workaround can't fix them |
| 66 | Output quality | Superscript and subscript digits (as in square metres or chemical formulas) are silently dropped (found by the agent) |
| 67 | Output quality | A short phrase after a laugh tag is sometimes silently dropped (intermittent, about 1 in 3 runs; re-checked by the auditor) |
| 68 | Voice cloning (beta) | A deleted cloned voice can still be used to generate speech for up to a minute after deletion succeeds |
| 69 | Voice cloning (beta) | With text normalisation turned off, digits in Hindi text are read in the wrong order or as gibberish (English is fine) |

## 2026-12-27 — Auditor: every finding re-checked

`vaanibench/auditor.py` re-ran reported bugs from scratch (3 runs, 3 listeners, majority rule) next to control
sentences that should pass.

| Result | Findings |
|---|---|
| Reproduced in 3 of 3 runs | 49, 59, 66, 54, the English rupee word in Tamil, 5, 6, markdown symbols read aloud, HTML entities read aloud |
| Intermittent (re-worded) | 67: about 1 in 3 runs, and not limited to particular voices as first reported |
| Controls | all clean (no false bugs) |

The bug hunter's 105B explanations were also checked: of 62, two quoted text that appears nowhere, both on cases that
were already rejected as false positives, so no reported issue depends on them.

## 2026-12-28 — Voice Agents: the voice in a live phone call

`vaanibench/voiceagent.py` placed real voice calls to a test bill-reminder agent on Sarvam Voice Agents (a made-up
company, "Vaani Power"), with the caller voiced by the latest TTS model and a bill injected into each call.

### What passed

* Three calls (Hindi; Hindi with a lakh amount; a caller who switches the call to English): the agent's voice carried
  every amount, paise value, due date and 10-digit account number correctly, as heard by Saaras and checked by Prism.
* Switching the conversation to English mid-call works.
* Hard calls that also passed: 5 paise on ₹10 lakh (not "50 paise"), ₹1,500.00 (no "00 paise"), an account number with
  leading zeros, an Indian dd/mm due date (03/04 read as 3 April), and a caller who switches the call to Tamil.

### Notes for integrators (not bugs)

* Over the SDK's WebSocket the agent streams silence continuously, so turn-taking has to be detected from loudness,
  not from audio arriving.
* The agent's text is not streamed to the client during a call; it is available from the analytics transcript API
  shortly after the call.
* After a barge-in, the logged text keeps both the cut-off sentence and the restart, while only the restart is spoken.

### New issue reported to the team

| # | Area | Issue |
|---|---|---|
| 70 | Voice Agents | A negative amount (a credit) passed to the agent is read without its minus sign, so a customer who is owed money is told to pay it (3 of 3 calls). Sarvam support (28 Dec): the agent's instructions did not cover credits, so this may be a configuration gap rather than a platform bug; being re-tested with an added instruction |

Unconfirmed lead (not counted): in one Tamil call the listener heard 2,480 where the agent wrote 2,450; it did not repeat
in two re-runs.

## 2026-12-28 — Indian price formats (bug hunter + auditor)

The bug hunter tried Indian everyday conventions that hadn't been covered (the "/-" price suffix, lakh/crore/thousand
shorthand, ordinals, Roman numerals, toll-free numbers, OTPs, IFSC/PAN codes, ISO dates, 24-hour times, °C, emojis,
"R&D"). Leads were re-checked by the auditor (3 runs, 3 listeners) next to a control.

### What passed

* "₹1.5 Cr" is read as "1.5 crore rupees"; OTPs, toll-free and +91 phone numbers, IFSC/PAN codes, ordinals and Roman
  numerals ("Chapter II", "2nd") were all read correctly.

### New issues reported to the team (details private)

| # | Area | Issue |
|---|---|---|
| 71 | Text normalisation | The Indian "/-" price suffix is read as the word "by" (same slash handling as #25, in the most common Indian price format; English 3/3, Hindi 2/3) |
| 72 | Text normalisation | Lakh shorthand ("2.5L") is read as "two point five rupees L", so a 2.5-lakh amount sounds like ₹2.50 (English and Hindi, 3/3) |

## 2026-12-28 — Re-verification before reporting

Every issue was re-checked before the full report went to Sarvam. 38 were reproduced again on 27–28 Dec: 21 by the
auditor (3 runs, 3 listeners, controls clean; #7 by Dictate in 3 of 3 runs), 16 by direct API requests, and #70 in 3 of
3 live calls. #61 could not be reproduced and is withdrawn.
#21's warning no longer appears, and #48 still reproduces in Punjabi but not in Gujarati. The rest rely on their
original runs (listed in the report with run counts and request IDs).


## Dec 29: Sarvam's response

- The full report and the audio for the five key issues were sent to Sarvam. Their support team confirmed it was shared
  with the TTS, voice-cloning and Voice Agents teams.
- On #70 they checked the agent and its 27 calls: its instructions ask for amounts in rupees and paise but say nothing
  about credits. Their suggested fix is one instruction line ("speak a negative amount as a credit"). #70 stays listed
  until the re-test, and will be moved to a configuration note if the agent then reads credits correctly.
