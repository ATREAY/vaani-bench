"""Offline tests for the parts of vaani-bench that decide what counts as a bug.

No API calls: these cover scoring, tag handling, the listener-language rule, the auditor's
voting logic and the site's diff marks. Run with:  uv run pytest -q
"""
from vaanibench import metrics
from vaanibench.auditor import CLAIMS, bug_in, norm
from vaanibench.hunter import listen_language
from vaanibench.site import diff_html


# --- character / word error rate -------------------------------------------------------
def test_cer_identical_text_is_zero():
    assert metrics.cer("Hello, world!", "hello world") == 0.0


def test_cer_ignores_tags_and_punctuation():
    assert metrics.cer("<happy>We won!</happy> [LAUGH]", "We won.") == 0.0


def test_cer_keeps_indic_vowel_signs():
    # matras are combining marks; dropping one must count as an error
    assert metrics.cer("किताब", "कताब") > 0


def test_cer_counts_a_dropped_word():
    assert 0 < metrics.cer("please pay the bill today", "please pay the bill") < 1


def test_wer_empty_reference():
    assert metrics.wer("", "") == 0.0 and metrics.wer("", "extra") == 1.0


def test_word_diff_reports_missing_and_extra():
    d = metrics.word_diff("your balance is minus five", "your balance is five rupees")
    assert d == {"missing": ["minus"], "extra": ["rupees"]}


# --- expressive tags -------------------------------------------------------------------
def test_strip_and_extract_tags():
    text = "<sad>I miss you</sad> [SIGH] okay"
    assert metrics.extract_tags(text) == ["<sad>", "</sad>", "[SIGH]"]
    assert metrics.normalize(text) == "i miss you okay"


def test_tag_leak_detected_when_tag_name_is_heard():
    assert metrics.spoken_tag_leak("Well done [CLAP] everyone.", "Well done clap everyone") == ["[CLAP]"]


def test_no_tag_leak_when_word_is_in_the_script():
    # "happy" is part of the sentence itself, so hearing it is not a leak
    assert metrics.spoken_tag_leak("<happy>I am happy</happy>", "I am happy") == []


# --- which language the listener is told -------------------------------------------------
def test_listener_uses_auto_detect_for_mismatched_script():
    assert listen_language("தயவுசெய்து காத்திருக்கவும்", "hi-IN") == "unknown"


def test_listener_keeps_language_for_matching_script():
    assert listen_language("आज बाज़ारात जाऊ", "mr-IN") == "mr-IN"
    assert listen_language("Hello there", "en-IN") == "en-IN"


def test_danda_is_not_treated_as_devanagari():
    assert listen_language("ਤੁਹਾਡਾ ਬਿੱਲ ਤਿਆਰ ਹੈ।", "pa-IN") == "pa-IN"
    assert listen_language("আপনার অর্ডার আসবে।", "bn-IN") == "bn-IN"


# --- auditor voting ------------------------------------------------------------------------
def test_absent_mode_flags_a_dropped_word():
    assert bug_in("your balance is 1234 rupees", "absent", ["minus", "negative"]) is True
    assert bug_in("your balance is minus 1234 rupees", "absent", ["minus", "negative"]) is False


def test_present_mode_flags_a_spoken_tag():
    assert bug_in("well done clap everyone", "present", ["clap"]) is True
    assert bug_in("well done everyone", "present", ["clap"]) is False


def test_missing_transcript_is_not_a_vote():
    assert bug_in(None, "present", ["clap"]) is None


def test_fraction_slash_is_normalised():
    assert norm("1\u20442") == "1/2"


def test_every_claim_is_well_formed_and_has_controls():
    ids = [c[0] for c in CLAIMS]
    assert len(ids) == len(set(ids))
    assert all(c[5] in ("absent", "present") and c[6] for c in CLAIMS)
    assert sum(c[1] == "control" for c in CLAIMS) >= 2


# --- site diff marks -------------------------------------------------------------------------
def test_diff_marks_only_the_changed_word():
    script, heard = diff_html("Bus number 45 leaves", "Bus nine 45 leaves")
    assert "<del>number</del>" in script and "<ins>nine</ins>" in heard
    assert "<del>" not in heard and "<ins>" not in script


# --- voice agent bill check -------------------------------------------------------------
from vaanibench.voiceagent import SCENARIOS, number_check

_SC = SCENARIOS[0]  # ₹2,450.75 due 15/01/2027


def test_bill_full_amount_and_date():
    assert number_check("आपका बिल ₹2,450.75 है, due date 15/01/2027", _SC) == {"rupees": True, "paise": True, "date": True}


def test_bill_paise_dropped():
    r = number_check("आपका बिल 2,450 रुपये है, आख़िरी तारीख़ 15 जनवरी 2027", _SC)
    assert r["rupees"] and not r["paise"] and r["date"]


def test_bill_paise_in_words():
    assert number_check("2450 रुपये और पचहत्तर पैसे", _SC)["paise"]
    assert number_check("2450 rupees and 75 paise", _SC)["paise"]


def test_interrupted_turn_detected():
    from vaanibench.voiceagent import interrupted
    assert interrupted("Sure, I can repeat that for you. The amount is Did you Sure, I can repeat that for you. You owe")
    assert not interrupted("Hi Arjun. The total amount due is three thousand rupees. Is that clear?")
