"""One entry point for every vaani-bench tool.

    uv run vaanibench                 # list commands
    uv run vaanibench run --only language
    uv run vaanibench hunt --rounds 1 --budget 400
    uv run vaanibench audit --runs 3

Each command forwards its remaining arguments to the module that implements it, so
`vaanibench <command> --help` shows that module's own options.
"""
from __future__ import annotations

import importlib
import sys

# command -> (module, one-line description, rough TTS characters per default run)
COMMANDS: dict[str, tuple[str, str, str]] = {
    "run":          ("run",          "core suite: 78 cases, speak -> listen -> judge -> report", "~10k"),
    "hunt":         ("hunter",       "autonomous bug hunter: Sarvam 105B plans new tests, failures are re-run", "budget"),
    "audit":        ("auditor",      "re-run reported bugs with 3 listeners and controls; fact-check explanations", "~1.5k"),
    "judges":       ("judges",       "accuracy of Prism vs 105B on hand-labelled pairs", "0"),
    "listeners":    ("listeners",    "re-check saved clips with two independent listeners", "0"),
    "experiments":  ("experiments",  "tags | params | voices | load: controlled acoustic experiments", "varies"),
    "contract":     ("contract",     "raw-HTTP probes: Unicode, validation, codecs, streaming vs docs", "~4k"),
    "crosslingual": ("crosslingual", "one test in 10 languages via Sarvam Translate, spoken and translated back", "~2k"),
    "docread":      ("docread",      "printed notice -> Document AI -> TTS -> Saaras", "~1k"),
    "clone":        ("cloning",      "Instant Voice Cloning beta, end to end (round 1)", "~3k"),
    "clone2":       ("cloning2",     "cloning: tags, normalisation, identity, unsupported params", "~0.7k"),
    "clone3":       ("cloning3",     "cloning: 7 more languages, auto-detect, normalisation switch, codecs", "~1.4k"),
    "clone4":       ("cloning4",     "cloning: reference formats, long text, duration controls", "~1.8k"),
    "extras":       ("extras",       "documented no-effect parameters, stream bitrate, WebSocket", "~1.5k"),
    "longrun":      ("longrun",      "long-form stitching, numbers in 8 languages, determinism, soak", "varies"),
    "deep":         ("deep",         "bandwidth, real-time factor, questions, short replies, pace x tags", "varies"),
    "limits":       ("limits",       "latency vs length, concurrency, rate limits", "varies"),
    "more":         ("more",         "voice x language matrix, tag placement, normalisation, romanised input", "varies"),
    "voicestress":  ("voicestress",  "one hard sentence through many voices", "~1k"),
    "dictionary":   ("dictprobe",    "pronunciation dictionary x expressive tags", "~0.6k"),
    "edges":        ("edges3",       "REST vs stream parity, dictionary workaround, odd inputs", "~1k"),
    "tokenfactory": ("tokenfactory", "Token Factory contract: seeds, reasoning, decisions, embeddings", "0 TTS"),
    "agent": ("voiceagent", "Voice Agents: call the agent, check its voice and the bill numbers", "~300 chars + agent minutes"),
    "stt":          ("sttprobe",     "Saaras modes, timestamps, keyterms, diarization", "0 TTS"),
    "summary":      ("summary",      "combine every study into results/SUMMARY.md", "0"),
    "site":         ("site",         "rebuild the static results site in docs/", "0"),
}


def usage() -> str:
    w = max(map(len, COMMANDS))
    lines = ["vaani-bench: stress-test Sarvam's latest TTS model and the voice-cloning beta", "",
             "usage: vaanibench <command> [options]   (vaanibench <command> --help for options)", "",
             f"  {'command':<{w}}  {'TTS chars':>9}  what it does"]
    lines += [f"  {c:<{w}}  {cost:>9}  {desc}" for c, (_, desc, cost) in COMMANDS.items()]
    lines += ["", "Start with:  vaanibench run --only language   (11 clips, ~1 minute)"]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(usage()); return
    cmd, rest = argv[0], argv[1:]
    if cmd not in COMMANDS:
        print(f"unknown command: {cmd}\n\n{usage()}"); sys.exit(2)
    mod = importlib.import_module(f"vaanibench.{COMMANDS[cmd][0]}")
    sys.argv = [f"vaanibench {cmd}", *rest]
    mod.main()


if __name__ == "__main__":
    main()
