"""Training-time audio augmentation: make clean corpus audio sound like a
live demo (laptop mic, room, background noise, browser/Bluetooth codecs).

Every source (learners, natives, TTS) goes through the SAME random
distribution, so audio condition can never become a shortcut for the label.
Deterministic per seed. pcm16 s16le 16 kHz mono in and out.
"""

import subprocess

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

SR = 16000
AUG_COPIES = 2  # augmented variants per clip (plus the clean original)


def _to_float(pcm: bytes) -> np.ndarray:
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0


def _to_pcm(x: np.ndarray) -> bytes:
    return (np.clip(x, -1.0, 32767 / 32768) * 32768.0).astype("<i2").tobytes()


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x.astype(np.float64) ** 2))) if x.size else 0.0


def _colored_noise(n: int, kind: str, rng: np.random.Generator) -> np.ndarray:
    white = rng.standard_normal(n)
    if kind == "white":
        return white
    spec = np.fft.rfft(white)
    f = np.arange(spec.size, dtype=np.float64)
    f[0] = 1.0
    spec = spec / (np.sqrt(f) if kind == "pink" else f)  # brown: 1/f amplitude
    return np.fft.irfft(spec, n)


def _babble(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Crowd-ish babble from the clip itself: reversed, shifted, low-passed copies."""
    rev = x[::-1]
    out = np.zeros_like(x)
    for _ in range(int(rng.integers(3, 7))):
        out += np.roll(rev, int(rng.integers(0, max(x.size, 1))))
    return sosfilt(butter(2, 3000, "low", fs=SR, output="sos"), out)


def _add_noise(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    kind = rng.choice(["white", "pink", "brown", "babble"])
    noise = _babble(x, rng) if kind == "babble" else _colored_noise(x.size, kind, rng)
    snr_db = rng.uniform(5.0, 30.0)
    sig, nr = _rms(x), _rms(noise)
    if sig == 0 or nr == 0:
        return x
    return x + noise * (sig / nr) / (10 ** (snr_db / 20))


def _reverb(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    rt60 = rng.uniform(0.15, 0.6)
    n = int(rt60 * SR)
    t = np.arange(n) / SR
    ir = rng.standard_normal(n) * np.exp(-6.9 * t / rt60)  # -60 dB at rt60
    ir[0] = 1.0
    wet = fftconvolve(x, ir)[: x.size]
    wet *= _rms(x) / max(_rms(wet), 1e-9)
    mix = rng.uniform(0.1, 0.4)
    return (1 - mix) * x + mix * wet


def _laptop_mic(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    hp = butter(2, rng.uniform(100, 250), "high", fs=SR, output="sos")
    lp = butter(2, rng.uniform(5000, 7500), "low", fs=SR, output="sos")
    return sosfilt(lp, sosfilt(hp, x))


def _gain(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return np.clip(x * 10 ** (rng.uniform(-12.0, 6.0) / 20), -1.0, 1.0)


def _ffmpeg(pcm: bytes, filters: list[str], codec: list[str] | None = None) -> bytes:
    """Run raw pcm16 through ffmpeg (optional lossy codec round-trip)."""
    raw = ["-f", "s16le", "-ar", str(SR), "-ac", "1"]
    if codec:
        enc = subprocess.run(
            ["ffmpeg", "-v", "error", *raw, "-i", "pipe:0", *codec, "pipe:1"],
            input=pcm, capture_output=True, check=True,
        ).stdout
        args = ["-i", "pipe:0"]
        pcm = enc
    else:
        args = [*raw, "-i", "pipe:0"]
    af = ["-af", ",".join(filters)] if filters else []
    return subprocess.run(
        ["ffmpeg", "-v", "error", *args, *af, *raw, "pipe:1"],
        input=pcm, capture_output=True, check=True,
    ).stdout


def augment_pcm16(pcm: bytes, seed: int) -> bytes:
    """One random degradation chain, deterministic for (pcm, seed)."""
    rng = np.random.default_rng(seed)
    x = _to_float(pcm).astype(np.float64)
    if x.size == 0:
        return pcm

    steps = [("reverb", 0.5), ("mic", 0.5), ("noise", 0.8), ("gain", 0.5)]
    order = rng.permutation(len(steps))
    for i in order:
        name, p = steps[i]
        if rng.random() >= p:
            continue
        if name == "reverb":
            x = _reverb(x, rng)
        elif name == "mic":
            x = _laptop_mic(x, rng)
        elif name == "noise":
            x = _add_noise(x, rng)
        else:
            x = _gain(x, rng)

    # Soft guard: never ship a clip that is mostly hard-clipped.
    if np.mean(np.abs(x) >= 1.0) > 0.01 or np.max(np.abs(x)) > 1.0:
        x = x / np.max(np.abs(x)) * 10 ** (-1 / 20)

    out = _to_pcm(x)
    filters: list[str] = []
    if rng.random() < 0.5:
        filters.append(f"atempo={rng.uniform(0.9, 1.1):.3f}")
    codec = None
    if rng.random() < 0.5:
        if rng.random() < 0.5:
            codec = ["-c:a", "libopus", "-b:a", f"{int(rng.integers(12, 33))}k", "-f", "ogg"]
        else:
            codec = ["-c:a", "libmp3lame", "-b:a", f"{int(rng.choice([32, 40, 48, 56, 64]))}k", "-f", "mp3"]
    if filters or codec:
        out = _ffmpeg(out, filters, codec)
    return out
