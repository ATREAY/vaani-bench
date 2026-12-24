"""Test suites. Each case is a dict; see `Case` for fields.

Categories are designed to push the model on the things that matter for real products:
language coverage, expressive tags, text normalisation (numbers/dates/currency), code-mixing,
length limits, audio parameters, error handling and streaming.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Case:
    id: str
    category: str
    text: str
    language_code: str
    speaker: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    expect_status: int = 200
    stream: bool = False
    stt: bool = True  # round-trip through Saaras to measure intelligibility
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


EN, HI = "aparna_en_companion", "ritu_hi_conversation"

LANG_SAMPLES = [
    # (lang, speaker, text)  — native voice where one exists
    ("hi-IN", "roopa_hi_narration", "आज मौसम बहुत सुहाना है, चलो पार्क में टहलने चलते हैं।"),
    ("en-IN", "shubh_en_narration", "The monsoon arrived early this year, and the streets of Mumbai were flooded by noon."),
    ("bn-IN", "arnab_bn_conversation", "আজ আবহাওয়া খুব সুন্দর, চলো পার্কে হাঁটতে যাই।"),
    ("ta-IN", "gokul_ta_narration", "இன்று வானிலை மிகவும் இனிமையாக இருக்கிறது, பூங்காவில் நடக்கலாம்."),
    ("te-IN", "kavitha_te_narration", "ఈ రోజు వాతావరణం చాలా బాగుంది, పార్కులో నడుద్దాం."),
    ("gu-IN", "bhavik_gu_conversation", "આજે હવામાન ખૂબ સરસ છે, ચાલો બગીચામાં ફરવા જઈએ."),
    ("kn-IN", "suchitra_kn_narration", "ಇಂದು ಹವಾಮಾನ ತುಂಬಾ ಚೆನ್ನಾಗಿದೆ, ಉದ್ಯಾನದಲ್ಲಿ ನಡೆಯೋಣ."),
    ("mr-IN", "mrunal_mr_narration", "आज हवामान खूप छान आहे, चला बागेत फिरायला जाऊया."),
    ("pa-IN", "harpreet_pa_narration", "ਅੱਜ ਮੌਸਮ ਬਹੁਤ ਸੋਹਣਾ ਹੈ, ਚਲੋ ਪਾਰਕ ਵਿੱਚ ਸੈਰ ਕਰੀਏ।"),
    # No native ml / od voices exist for the model: borrow one and measure what happens.
    ("ml-IN", "gokul_ta_narration", "ഇന്ന് കാലാവസ്ഥ വളരെ നല്ലതാണ്, നമുക്ക് പാർക്കിൽ നടക്കാം."),
    ("od-IN", "roopa_hi_narration", "ଆଜି ପାଣିପାଗ ବହୁତ ସୁନ୍ଦର, ଚାଲ ପାର୍କରେ ବୁଲିବା।"),
]

EMOTIONS = ["happy", "sad", "angry", "fear", "confused", "lust", "whisper", "shout"]
SOUNDS = ["LAUGH", "CRY", "SIGH", "COUGH"]


def core_suite() -> list[Case]:
    c: list[Case] = []

    # 1. Language coverage
    for lang, spk, text in LANG_SAMPLES:
        c.append(Case(f"lang-{lang}", "language", text, lang, spk,
                      note="borrowed voice (no native voice)" if lang in ("ml-IN", "od-IN") else ""))

    # 2. Emotion tags (English + Hindi)
    for e in EMOTIONS:
        c.append(Case(f"emo-en-{e}", "emotion_tag", f"<{e}>I can't believe you actually did that, after everything we talked about.", "en-IN", EN))
        c.append(Case(f"emo-hi-{e}", "emotion_tag", f"<{e}>मुझे यकीन नहीं हो रहा कि तुमने सच में ऐसा किया।", "hi-IN", HI))

    # 3. Sound tags
    for s in SOUNDS:
        c.append(Case(f"snd-en-{s.lower()}", "sound_tag", f"Well, that was unexpected. [{s}] Let's try that again.", "en-IN", EN))

    # 4. Tag robustness / misuse
    c += [
        Case("tag-unknown", "tag_robustness", "<excited>We won the match! [CLAP] Unbelievable!", "en-IN", EN,
             note="unknown emotion + unknown sound tag"),
        Case("tag-closing", "tag_robustness", "<sad>I miss the old days.</sad> But tomorrow is a new start.", "en-IN", EN),
        Case("tag-stacked", "tag_robustness", "<happy><whisper>Don't tell anyone, but I got the job!", "en-IN", EN,
             note="two emotion tags on one sentence"),
        Case("tag-many-sounds", "tag_robustness", "[LAUGH] [LAUGH] [COUGH] Sorry, where was I? [SIGH] [CRY]", "en-IN", EN,
             note="more sound tags than recommended"),
        Case("tag-lowercase-sound", "tag_robustness", "That joke was terrible. [laugh] Tell me another.", "en-IN", EN,
             note="lowercase sound tag — may be read aloud"),
        Case("tag-ssml", "tag_robustness", 'Wait for it. <break time="1s"/> Surprise!', "en-IN", EN,
             note="SSML is documented as unsupported (read aloud)"),
        Case("tag-only", "tag_robustness", "<happy>[LAUGH]", "en-IN", EN, expect_status=400, stt=False,
             note="tags only, no words: documented 400"),
        Case("tag-hi-midsentence", "tag_robustness", "मैं घर पहुँचा और <fear>दरवाज़ा खुला हुआ था। [SIGH] कोई अंदर था।", "hi-IN", HI),
    ]

    # 5. Text normalisation (numbers, money, dates, abbreviations)
    c += [
        Case("norm-otp", "normalization", "Your OTP is 482913. Do not share it with anyone.", "en-IN", "ishita_en_numbers"),
        Case("norm-money-en", "normalization", "An amount of ₹1,24,500.75 has been debited from your account.", "en-IN", "ishita_en_numbers"),
        Case("norm-date-time", "normalization", "Your appointment is on 24/12/2026 at 11:45 PM.", "en-IN", "ishita_en_numbers"),
        Case("norm-phone", "normalization", "Call us on +91 98765 43210 or 1800-123-4567.", "en-IN", "ishita_en_numbers"),
        Case("norm-abbrev", "normalization", "Dr. Sharma from AIIMS met the CEO of ISRO at 5 p.m. on Mon.", "en-IN", EN),
        Case("norm-url-email", "normalization", "Visit www.example.co.in or email help@example.com.", "en-IN", EN),
        Case("norm-money-hi", "normalization", "आपके खाते से ₹2,350 कटे हैं, शेष राशि ₹15,000 है।", "hi-IN", "ishita_hi_numbers"),
        Case("norm-ordinal-hi", "normalization", "वह 1st जनवरी 2027 को 3 बजे आएगा।", "hi-IN", "ishita_hi_numbers"),
    ]

    # 6. Code-mixing and romanised text
    c += [
        Case("mix-hinglish-deva", "code_mix", "अरे wow, तुमने तो पूरा project time पर finish कर दिया!", "hi-IN", "shubh_enhi_companion"),
        Case("mix-hinglish-roman", "code_mix", "Yaar tum hamesha late aate ho, kya karun main tumhara?", "hi-IN", HI,
             note="romanised Hindi: docs say quality degrades"),
        Case("mix-tanglish", "code_mix", "இன்னைக்கு meeting cancel ஆயிடுச்சு, so நாம lunch போலாம்.", "ta-IN", "gokul_ta_narration"),
        Case("mix-en-with-hindi-words", "code_mix", "We had chai and samosa at the dhaba before the long drive.", "en-IN", EN),
    ]

    # 7. Length limits
    base = "This sentence is padding to test the length limit. "
    s500 = (base * 20)[:499].rstrip() + "."
    s500 = s500.ljust(500, ".")[:500]
    c += [
        Case("len-1word", "length", "Hi.", "en-IN", EN),
        Case("len-500", "length", s500, "en-IN", EN, note="exactly 500 chars"),
        Case("len-501", "length", s500 + "x", "en-IN", EN, expect_status=400, stt=False, note="501 chars"),
        Case("len-500-with-tags", "length", ("<happy>" + s500)[:500], "en-IN", EN, note="500 chars incl. tag"),
    ]

    # 8. Audio parameters
    p = "Testing audio parameters for quality and consistency."
    c += [
        Case("param-pace-0.5", "params", p, "en-IN", EN, {"pace": 0.5}),
        Case("param-pace-2.0", "params", p, "en-IN", EN, {"pace": 2.0}),
        Case("param-pitch-low", "params", p, "en-IN", EN, {"pitch": -0.5}),
        Case("param-pitch-high", "params", p, "en-IN", EN, {"pitch": 0.5}),
        Case("param-loud-2.5", "params", p, "en-IN", EN, {"loudness": 2.5}),
        Case("param-sr-8000", "params", p, "en-IN", EN, {"speech_sample_rate": 8000}),
        Case("param-sr-48000", "params", p, "en-IN", EN, {"speech_sample_rate": 48000}),
        Case("param-mp3", "params", p, "en-IN", EN, {"output_audio_codec": "mp3"}),
        Case("param-flac", "params", p, "en-IN", EN, {"output_audio_codec": "flac"}),
        Case("param-opus-24k", "params", p, "en-IN", EN, {"output_audio_codec": "opus", "speech_sample_rate": 24000}),
        Case("param-opus-22050", "params", p, "en-IN", EN, {"output_audio_codec": "opus", "speech_sample_rate": 22050},
             expect_status=400, stt=False, note="docs: opus fails at 22050 Hz"),
        Case("param-temp-ignored", "params", p, "en-IN", EN, {"temperature": 0.01}, note="docs: no effect"),
    ]

    # 9. Error handling / validation
    c += [
        Case("err-pace-out-of-range", "errors", p, "en-IN", EN, {"pace": 3.0}, expect_status=400, stt=False),
        Case("err-pitch-out-of-range", "errors", p, "en-IN", EN, {"pitch": 1.0}, expect_status=400, stt=False),
        Case("err-bad-speaker", "errors", p, "en-IN", "shubh", expect_status=400, stt=False, note="v3 speaker name"),
        Case("err-assamese", "errors", "আপোনাক লগ পাই বৰ ভাল লাগিল।", "as-IN", "kangkana_as_conversational",
             expect_status=200, note="BUG? speaker listed as compatible but as-IN rejected"),
        Case("err-sdk-ml-voice", "errors", "നമസ്കാരം, സുഖമാണോ?", "ml-IN", "anagha_ml_companion",
             expect_status=200, note="BUG? SDK lists voice as valid; API rejects"),
        Case("err-lang-voice-mismatch", "errors", "வணக்கம், எப்படி இருக்கிறீர்கள்?", "ta-IN", "shubh_en_narration",
             note="English voice speaking Tamil"),
        Case("err-empty", "errors", "", "en-IN", EN, expect_status=400, stt=False),
        Case("err-no-speaker", "errors", "नमस्ते, आप कैसे हैं?", "hi-IN", None,
             note="docs: default speaker is an English voice regardless of language"),
    ]

    # 10. Streaming
    c += [
        Case("stream-en", "streaming", "<happy>Streaming lets the listener hear audio almost instantly.", "en-IN", EN,
             {"output_audio_codec": "wav"}, stream=True),
        Case("stream-hi", "streaming", "<sad>स्ट्रीमिंग से आवाज़ तुरंत सुनाई देती है।", "hi-IN", HI,
             {"output_audio_codec": "wav"}, stream=True),
        Case("stream-sr-48000", "streaming", p, "en-IN", EN, {"speech_sample_rate": 48000}, expect_status=400,
             stream=True, stt=False, note="docs: stream supports ≤24 kHz"),
    ]
    return c


SUITES = {"core": core_suite}
