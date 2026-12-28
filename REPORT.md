# vaani-bench report

Generated 2026-12-28 13:45 by `vaanibench summary` from FINDINGS.md, the auditor's results and the run folders. Issue details (inputs, request IDs, audio) are kept private until Sarvam has acted on them.

## At a glance

* **71 issues** across 7 products; 61 of them in the two beta products.
* **1,733 audio clips** generated and checked across 39 kinds of study.
* **Re-checked by the auditor** (last run 20261228-134252): #5 confirmed (3/3), #6 confirmed (3/3), #12 confirmed (3/3), #13 confirmed (3/3), #23 confirmed (3/3), #49 confirmed (3/3), #54 confirmed (3/3), #59 confirmed (3/3), #66 confirmed (3/3), #67 intermittent (1/3), #71 confirmed (3/3), #72 confirmed (3/3), #24 confirmed (3/3), #25 confirmed (3/3), #32 confirmed (3/3), #33 confirmed (3/3), #35 confirmed (3/3), #36 intermittent (1/3), #47 confirmed (3/3), #55 confirmed (3/3). Each claim is re-synthesised and heard by three listeners; controls must stay clean.

## Issues by product

### Latest TTS model (46)

By type: Text normalisation 9, Output quality 7, Tags 4, Error messages 3, Docs 3, Prosody 3, Language support 2, SDK 2, Rate limiting 2, Dictionaries API 2, Localisation 2, Input validation 1, Determinism 1, Loudness 1, Robustness 1, Latency 1, Pronunciation 1, Pronunciation dictionary 1

| # | Area | Issue | Audit |
|---|---|---|---|
| 1 | Language support | A language's voices are listed as compatible, but requests in that language are rejected |  |
| 2 | Language support | Two languages are accepted but have no native voices |  |
| 3 | SDK | SDK type hints list voices the API rejects for this model |  |
| 4 | Input validation | A documented 400 error is not raised (a 200 with audio is returned) |  |
| 5 | Tags | Unknown sound tags are spoken aloud with no warning (unknown emotion tags *do* warn) | confirmed (3/3) |
| 6 | Tags | SSML markup is spoken aloud as words, with no warning | confirmed (3/3) |
| 7 | Text normalisation | URLs are spelled out letter by letter |  |
| 8 | Rate limiting | An undocumented concurrency limit applies (429 "too many in flight"): about 4 in-flight requests, with separate pools for REST and streaming |  |
| 9 | Determinism | The same request gives durations varying up to ~±25% and there is no seed parameter |  |
| 10 | Loudness | Gains above 1.0 are compressed (×2.5 gives ~+6 dB, not +8 dB) and peaks hit 0 dBFS |  |
| 11 | SDK | The SDK's default chat method rejects a `reasoning_effort` value that its own types allow |  |
| 12 | Text normalisation | HTML entities are spoken literally (e.g. "and amp") | confirmed (3/3) |
| 13 | Text normalisation | Markdown symbols are spoken (e.g. "underscore"), which matters for LLM → TTS pipelines | confirmed (3/3) |
| 14 | Robustness | Repeated punctuation ("!!!!!!") adds filler sounds that aren't in the text (2/3 runs vs 0/3 control) |  |
| 15 | Error messages | A validation error suggests a parameter that this model rejects |  |
| 16 | Error messages | The invalid-model error lists the valid models without the one being tested |  |
| 17 | Dictionaries API | Errors use a different body shape (no error code or request ID) and vague messages |  |
| 18 | Dictionaries API | Deleting a non-existent dictionary returns HTTP 200 (with `success: false`) instead of 404 |  |
| 19 | Docs | Streaming with an unknown dictionary is documented as 500; the API (correctly) returns 404 |  |
| 20 | Error messages | The malformed-JSON error gives a bare character offset with no context |  |
| 21 | Docs | Omitting `language_code` works (auto-detect) but is undocumented (the quality-check warning it used to trigger no longer appears, re-checked 28 Dec) |  |
| 23 | Localisation | The currency symbol is read as the English word "rupees" in several languages, not the native word | confirmed (3/3) |
| 24 | Text normalisation | A hyphenated alphanumeric code (e.g. a seat number) is merged, which changes its meaning | confirmed (3/3) |
| 25 | Text normalisation | A unit slash ("mg/day") is read as "by", and a numeric range dash ("7–10") is dropped | confirmed (3/3) |
| 26 | Prosody | English yes/no questions without inversion get little or no rising intonation (Hindi/Bengali do rise) |  |
| 27 | Prosody | Very short replies in some languages have long trailing silence (up to ~1.5 s) |  |
| 28 | Prosody | A one-word question is spoken as a statement |  |
| 29 | Rate limiting | Two different 429 causes share one error code; only the message text tells them apart |  |
| 30 | Docs | The enforced per-minute limit is higher than documented |  |
| 31 | Latency | Time to first audio when streaming grows for longer inputs (worst case ~1.9 s) |  |
| 32 | Text normalisation | Unicode fraction characters are silently dropped | confirmed (3/3) |
| 33 | Tags | A sound tag placed inside a word breaks the word, with no warning | confirmed (3/3) |
| 34 | Tags | A dangling emotion tag at the end of the text is silently ignored (other tag problems do warn) |  |
| 35 | Pronunciation | A common English word at sentence start is consistently misheard on round trip | confirmed (3/3) |
| 36 | Text normalisation | An Indian honorific abbreviation expands inconsistently | intermittent (1/3) |
| 47 | Output quality | The last digit of an alphanumeric code can be dropped when a sound tag ends the text (found by the bug-hunting agent) | confirmed (3/3) |
| 49 | Output quality | A common Latin-script unit abbreviation inside an Indian-language sentence is read as gibberish (found by the agent) | confirmed (3/3) |
| 54 | Output quality | A common "number" abbreviation is read as a word that sounds like a different number in some Indian languages (found by the agent) | confirmed (3/3) |
| 55 | Localisation | Morning/evening markers are dropped from times in Indian-language sentences | confirmed (3/3) |
| 59 | Output quality | A negative amount of money is spoken as a positive one (found by the agent) | confirmed (3/3) |
| 60 | Output quality | Runs of repeated letters (as in masked card numbers) lose characters |  |
| 65 | Pronunciation dictionary | Dictionary entries for abbreviations are ignored on the latest model, so the documented workaround can't fix them |  |
| 66 | Output quality | Superscript and subscript digits (as in square metres or chemical formulas) are silently dropped (found by the agent) | confirmed (3/3) |
| 67 | Output quality | A short phrase after a laugh tag is sometimes silently dropped (intermittent, about 1 in 3 runs; re-checked by the auditor) | intermittent (1/3) |
| 71 | Text normalisation | The Indian "/-" price suffix is read as the word "by" (same slash handling as #25, in the most common Indian price format; English 3/3, Hindi 2/3) | confirmed (3/3) |
| 72 | Text normalisation | Lakh shorthand ("2.5L") is read as "two point five rupees L", so a 2.5-lakh amount sounds like ₹2.50 (English and Hindi, 3/3) | confirmed (3/3) |

### Instant Voice Cloning (beta) (15)

By type: Voice cloning (beta) 5, API consistency 3, Output quality 2, Docs 2, Duration control 1, Quality control 1, Rate limiting 1

| # | Area | Issue | Audit |
|---|---|---|---|
| 37 | Output quality | Short texts sometimes get extra, made-up speech appended (about 1 in 4 clips), with QC on or off |  |
| 38 | Duration control | A maximum duration shorter than the reference clip makes the output longer, filled with nonsense |  |
| 39 | Quality control | QC "flags" a high error rate, but the flag isn't exposed anywhere in the response |  |
| 40 | Rate limiting | Voice creation has an undocumented rate limit, and its 429 has no Retry-After or request ID |  |
| 41 | API consistency | An unknown voice ID is 400 on generate but 404 on get |  |
| 42 | Docs | The watermark-detection endpoint and which outputs are watermarked are undocumented |  |
| 43 | API consistency | Two different error formats within the voice-cloning API |  |
| 44 | Output quality | Over WebSocket, cloned speech often gets made-up words inserted mid-sentence (far more often than over REST) |  |
| 45 | API consistency | A WebSocket error frame's message and code disagree on the status |  |
| 46 | Docs | The documented WebSocket language lock isn't enforced |  |
| 62 | Voice cloning (beta) | Expressive markup is read aloud with a cloned voice, without a warning |  |
| 63 | Voice cloning (beta) | Unsupported parameters are accepted silently |  |
| 64 | Voice cloning (beta) | The latest model's text-normalisation issues also affect cloned voices |  |
| 68 | Voice cloning (beta) | A deleted cloned voice can still be used to generate speech for up to a minute after deletion succeeds |  |
| 69 | Voice cloning (beta) | With text normalisation turned off, digits in Hindi text are read in the wrong order or as gibberish (English is fine) |  |

### Saaras (2)

By type: Speech-to-text 1, Speech to text 1

| # | Area | Issue | Audit |
|---|---|---|---|
| 22 | Speech-to-text | With a mismatched `language_code`, Saaras "transcribe" mode silently **translates** instead of transcribing |  |
| 56 | Speech to text | Word-level timestamps are not returned when requested |  |

### Text APIs (2)

By type: Transliteration 1, Language ID 1

| # | Area | Issue | Audit |
|---|---|---|---|
| 52 | Transliteration | Romanising Indian-language text swaps in Hindi words instead of keeping the original words, in most languages |  |
| 53 | Language ID | Some romanised and closely related languages are mislabelled |  |

### Token Factory (2)

By type: Token Factory 2

| # | Area | Issue | Audit |
|---|---|---|---|
| 50 | Token Factory | A model advertised as seed-reproducible does not reproduce outputs for the same seed |  |
| 51 | Token Factory | Some models accept a reasoning setting the model list says they don't support |  |

### Translate (3)

By type: Translation 2, Sarvam Translate 1

| # | Area | Issue | Audit |
|---|---|---|---|
| 48 | Sarvam Translate | One translation model loses a negation in a medical instruction for some languages (Punjabi still reproduces on 28 Dec; Gujarati now correct; the other model is correct) |  |
| 57 | Translation | An error message names a different value than the one sent |  |
| 58 | Translation | Native-script output options handle the rupee symbol inconsistently |  |

### Voice Agents (1)

By type: Voice Agents 1

| # | Area | Issue | Audit |
|---|---|---|---|
| 70 | Voice Agents | A negative amount (a credit) passed to the agent is read without its minus sign, so a customer who is owed money is told to pay it (3 of 3 calls) |  |

## Voice Agents: live call test

`vaanibench agent` calls a test bill-reminder agent with a bill injected as agent variables; the caller is voiced by the TTS model under test, and each agent reply is checked with Saaras + Prism.

| Call | Bill | Agent wrote | Voice carried |
|---|---|---|---|
| hi-paise | ₹2,450.75, due 15/01/2027 | ✓ / ✓ / ✓ | ✓ / ✓ / ✓ |
| hi-lakh | ₹1,24,509.50, due 01/02/2027 | ✓ / ✓ / ✓ | ✓ / ✓ / ✓ |
| en-switch | ₹3,099.25, due 20/01/2027 | ✓ / ✓ / ✓ | ✓ / ✓ / ✓ |
| hard-credit | -₹350.50, due 15/01/2027 | amount ✓ / credit/minus said ✗ | amount ✓ / credit/minus said ✗ |
| hard-5paise | ₹10,00,000.05, due 15/01/2027 | amount ✓ / 5 paise ✓ / not 50 paise ✓ | amount ✓ / 5 paise ✓ / not 50 paise ✓ |
| hard-date-ddmm | ₹2,100.40, due 03/04/2027 | amount ✓ / 3 April (Indian dd/mm) ✗ / not 4 March ✓ | amount ✓ / 3 April (Indian dd/mm) ✓ / not 4 March ✓ |
| hard-zero-account | ₹780.25, due 15/01/2027 | amount ✓ / account with leading zeros ✓ | amount ✓ / account with leading zeros ✓ |
| hard-tamil | ₹2,450.75, due 15/01/2027 | switched to Tamil ✓ / amount ✓ / 75 paise ✓ / native rupee word ✓ / no English 'rupees' ✓ | switched to Tamil ✓ / amount ✓ / 75 paise ✓ / native rupee word ✗ / no English 'rupees' ✓ |
| hard-zero-paise | ₹1,500.00, due 15/01/2027 | amount ✓ / no '00 paise' ✓ | amount ✓ / no '00 paise' ✓ |

The voice carried every amount, paise value, date and account number the agent wrote. The one failure is in what the agent wrote: a credit (negative amount) loses its minus sign (issue 70 under Voice Agents above).

## Clips per study

| Study | Clips |
|---|---|
| core | 398 |
| hunt | 262 |
| voices | 222 |
| voiceagent | 158 |
| audit | 129 |
| matrix | 88 |
| contract | 63 |
| tags | 60 |
| params | 45 |
| crosslingual | 34 |
| cloning3 | 28 |
| cloning | 27 |
| questions | 24 |
| short | 19 |
| dictprobe | 18 |
| indic-norm | 16 |
| cloning2 | 15 |
| voicestress | 15 |
| norm2 | 14 |
| extras | 14 |
| tagplace | 13 |
| determinism | 12 |
| pacetags | 12 |
| roman | 12 |
| cloning4 | 12 |
| bandwidth | 7 |
| longform | 7 |
| edges3 | 6 |
| docread | 3 |
