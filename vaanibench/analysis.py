"""Objective acoustic measurements from WAV audio (no ML, just signal processing).

Used to check whether expressive tags and audio parameters *measurably* change the output:
a <whisper> should be quieter than neutral speech, pace=2.0 should roughly halve the duration,
pitch=+0.5 should raise the fundamental frequency, and so on.
"""

from __future__ import annotations

import io
import wave
from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class AudioStats:
    duration_s: float
    sample_rate: int
    rms_dbfs: float          # loudness of the speech portion
    peak_dbfs: float
    clipping_pct: float      # % of samples at full scale
    lead_silence_s: float
    trail_silence_s: float
    pause_ratio: float       # share of internal frames that are silent
    f0_median_hz: float | None   # median pitch of voiced frames
    f0_iqr_hz: float | None      # pitch spread (expressiveness)
    voiced_ratio: float          # share of speech frames with a detectable pitch (low for whisper)

    def to_dict(self) -> dict:
        return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in asdict(self).items()}


def load_wav(data: bytes) -> tuple[np.ndarray, int]:
    with wave.open(io.BytesIO(data)) as w:
        sr, n, ch, width = w.getframerate(), w.getnframes(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(n)
    if width == 2:
        x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 4:
        x = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    elif width == 1:
        x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128) / 128.0
    else:
        raise ValueError(f"unsupported sample width {width}")
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return x, sr


def _db(x: float) -> float:
    return float(20 * np.log10(max(x, 1e-9)))


def _frames(x: np.ndarray, sr: int, win_s: float = 0.03, hop_s: float = 0.01) -> np.ndarray:
    win, hop = int(sr * win_s), int(sr * hop_s)
    if len(x) < win:
        return x[None, :]
    n = 1 + (len(x) - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    return x[idx]


def _f0_frame(frame: np.ndarray, sr: int, fmin: float = 60.0, fmax: float = 450.0) -> float | None:
    """Autocorrelation pitch estimate for one frame; None if unvoiced."""
    frame = frame - frame.mean()
    if not frame.any():
        return None
    ac = np.correlate(frame, frame, mode="full")[len(frame) - 1:]
    ac /= ac[0]
    lo, hi = int(sr / fmax), min(int(sr / fmin), len(ac) - 1)
    if hi <= lo:
        return None
    lag = lo + int(np.argmax(ac[lo:hi]))
    return sr / lag if ac[lag] > 0.45 else None


def analyze(data: bytes) -> AudioStats:
    x, sr = load_wav(data)
    dur = len(x) / sr
    fr = _frames(x, sr)
    rms = np.sqrt((fr ** 2).mean(axis=1) + 1e-12)
    rms_db = 20 * np.log10(rms)
    thresh = max(rms_db.max() - 40, -60)  # frames >40 dB below the loudest are silence
    active = rms_db > thresh
    hop = 0.01
    if active.any():
        first, last = int(np.argmax(active)), len(active) - 1 - int(np.argmax(active[::-1]))
        inner = active[first:last + 1]
        pause_ratio = float(1 - inner.mean())
        speech = fr[first:last + 1][inner]
    else:
        first, last, pause_ratio, speech = 0, len(active) - 1, 1.0, fr

    speech_rms = float(np.sqrt((speech ** 2).mean())) if len(speech) else 0.0
    # pitch on (at most) 400 evenly spaced speech frames, using 40 ms windows
    f0s = []
    long_fr = _frames(x, sr, win_s=0.04, hop_s=0.01)
    act_idx = np.flatnonzero(active[: len(long_fr)])
    for i in act_idx[:: max(1, len(act_idx) // 400)]:
        f = _f0_frame(long_fr[i], sr)
        if f:
            f0s.append(f)
    sampled = len(act_idx[:: max(1, len(act_idx) // 400)]) or 1
    f0 = np.array(f0s)

    return AudioStats(
        duration_s=dur,
        sample_rate=sr,
        rms_dbfs=_db(speech_rms),
        peak_dbfs=_db(float(np.abs(x).max()) if len(x) else 0.0),
        clipping_pct=float((np.abs(x) >= 0.999).mean() * 100),
        lead_silence_s=first * hop,
        trail_silence_s=max(0.0, dur - (last * hop + 0.03)),
        pause_ratio=pause_ratio,
        f0_median_hz=float(np.median(f0)) if len(f0) >= 5 else None,
        f0_iqr_hz=float(np.percentile(f0, 75) - np.percentile(f0, 25)) if len(f0) >= 5 else None,
        voiced_ratio=len(f0) / sampled,
    )
