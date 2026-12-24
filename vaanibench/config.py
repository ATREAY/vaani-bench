"""Configuration loaded from environment / .env (never hardcode keys or the beta model ID)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv(path: Path = ROOT / ".env") -> None:
    """Minimal .env loader: KEY=VALUE lines, no overriding of real env vars."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv()


@dataclass(frozen=True)
class Settings:
    api_key: str
    # The model under test. Set TTS_MODEL in .env (the beta model ID is kept out of the repo).
    tts_model: str
    # Reference model used as a baseline for comparison.
    baseline_tts_model: str
    stt_model: str
    llm_model: str
    timeout_s: float


def get_settings() -> Settings:
    key = os.environ.get("SARVAM_API_KEY")
    if not key:
        raise SystemExit("SARVAM_API_KEY is not set. Put it in .env (see .env.example).")
    return Settings(
        api_key=key,
        tts_model=os.environ.get("TTS_MODEL", "bulbul:v4-flash"),
        baseline_tts_model=os.environ.get("BASELINE_TTS_MODEL", "bulbul:v4-flash"),
        stt_model=os.environ.get("STT_MODEL", "saaras:v4"),
        llm_model=os.environ.get("LLM_MODEL", "sarvam-105b"),
        timeout_s=float(os.environ.get("SARVAM_TIMEOUT_S", "90")),
    )
