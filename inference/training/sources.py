"""Training clip manifests for the proficiency model.

Four sources, one `Clip` shape:

  speechocean  Mandarin learners, label = expert sentence accuracy (0..10)
  tts          Piper en_US voices reading SpeechOcean train sentences, 10.0
  librispeech  native read speech (dev-clean + test-clean, 4..25 words), 10.0
  saa          Speech Accent Archive native English readers (whole paragraph), 10.0

Splits are by speaker (voice for TTS), deterministic (seed 42), and never
overlap. Audio is loaded lazily, one clip at a time (WSL RAM cap).
"""

import glob
import io
import json
import os
import random
import subprocess
import urllib.request
import wave
import zlib
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, Iterator

SEED = 42
NATIVE_LABEL = 10.0

SPEECHOCEAN_DIR = os.environ.get("SPEECHOCEAN_DIR", "/speechocean762")
LIBRISPEECH_DIR = os.environ.get("LIBRISPEECH_DIR", "/librispeech")
SAA_DIR = os.environ.get("SAA_DIR", "/training/data")
VOICES_DIR = os.environ.get("PIPER_VOICES_DIR", "/training/voices")

LS_SUBSETS = ("dev-clean", "test-clean")
LS_MIN_WORDS, LS_MAX_WORDS = 4, 25

# The SAA elicitation paragraph (accent.gmu.edu) — 69 words, same for all.
SAA_PARAGRAPH = (
    "Please call Stella. Ask her to bring these things with her from the "
    "store: Six spoons of fresh snow peas, five thick slabs of blue cheese, "
    "and maybe a snack for her brother Bob. We also need a small plastic "
    "snake and a big toy frog for the kids. She can scoop these things into "
    "three red bags, and we will go meet her Wednesday at the train station."
)

# Piper en_US voices ("name" or "name#speaker_id" for multi-speaker models).
# The last two are held out for test, the one before them for validation.
TTS_VOICES = [
    "amy", "bryce", "hfc_female", "hfc_male", "joe", "john", "kristin",
    "lessac", "ljspeech", "norman",
    "libritts_r#10", "libritts_r#200", "libritts_r#400", "libritts_r#600",
    "ryan", "sam",
]
TTS_VOICES_PER_TEXT = 2


@dataclass(frozen=True)
class Clip:
    id: str
    source: str
    speaker: str
    split: str
    text: str
    label: float
    load_pcm16: Callable[[], bytes]


# --- helpers ----------------------------------------------------------------

def _ffmpeg_to_pcm16(data: bytes | None = None, path: str | None = None) -> bytes:
    """Any audio (bytes or file) -> raw s16le 16 kHz mono."""
    src = ["-i", path] if path else ["-i", "pipe:0"]
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", *src, "-f", "s16le", "-ac", "1", "-ar", "16000", "pipe:1"],
        input=data, capture_output=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.decode(errors="replace")[:200])
    return proc.stdout


def assign_splits(
    speakers: list[str], test_frac: float, val_frac: float, seed: int = SEED
) -> dict[str, str]:
    """Deterministic speaker -> split. test_frac of all speakers to test, then
    val_frac of the remainder to val."""
    spk = sorted(set(speakers))
    random.Random(seed).shuffle(spk)
    n_test = round(test_frac * len(spk))
    rest = spk[n_test:]
    n_val = round(val_frac * len(rest))
    out = {s: "test" for s in spk[:n_test]}
    out.update({s: "val" for s in rest[:n_val]})
    out.update({s: "train" for s in rest[n_val:]})
    return out


def _tier(acc: float) -> str:
    return "near-native" if acc >= 9.0 else "moderate" if acc >= 7.0 else "strong-accent"


# --- SpeechOcean762 -----------------------------------------------------------

def _kaldi_map(path: str) -> dict[str, str]:
    out: dict[str, str] = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            parts = line.strip().split(None, 1)
            if len(parts) == 2:
                out[parts[0]] = parts[1]
    return out


def _read_wav_pcm16(path: str) -> bytes:
    with wave.open(path, "rb") as wf:
        if wf.getnchannels() == 1 and wf.getsampwidth() == 2 and wf.getframerate() == 16000:
            return wf.readframes(wf.getnframes())
    return _ffmpeg_to_pcm16(path=path)


def speechocean_clips(root: str = SPEECHOCEAN_DIR, val_frac: float = 0.15) -> list[Clip]:
    with open(os.path.join(root, "resource", "scores.json"), encoding="utf-8") as fh:
        scores = json.load(fh)
    rows = []  # (utt, split, spk, path)
    for split in ("train", "test"):
        wav = _kaldi_map(os.path.join(root, split, "wav.scp"))
        u2s = _kaldi_map(os.path.join(root, split, "utt2spk"))
        rows += [(u, split, u2s[u], os.path.join(root, rel)) for u, rel in sorted(wav.items())]

    # Validation: val_frac of TRAIN speakers, stratified by speaker-mean tier.
    accs: dict[str, list[float]] = defaultdict(list)
    for u, split, spk, _ in rows:
        if split == "train":
            accs[spk].append(float(scores[u]["accuracy"]))
    by_tier: dict[str, list[str]] = defaultdict(list)
    for spk in sorted(accs):
        by_tier[_tier(sum(accs[spk]) / len(accs[spk]))].append(spk)
    rng = random.Random(SEED)
    val_spks: set[str] = set()
    for tier in sorted(by_tier):
        spks = by_tier[tier][:]
        rng.shuffle(spks)
        val_spks.update(spks[: round(val_frac * len(spks))])

    clips = []
    for u, split, spk, path in rows:
        s = "val" if split == "train" and spk in val_spks else split
        clips.append(Clip(
            id=f"so:{u}", source="speechocean", speaker=spk, split=s,
            text=scores[u]["text"], label=float(scores[u]["accuracy"]),
            load_pcm16=lambda p=path: _read_wav_pcm16(p),
        ))
    return clips


# --- LibriSpeech -------------------------------------------------------------

def librispeech_clips(root: str = LIBRISPEECH_DIR) -> list[Clip]:
    items = []  # (uid, spk, text, path)
    for sub in LS_SUBSETS:
        for trans in sorted(glob.glob(os.path.join(root, sub, "*", "*", "*.trans.txt"))):
            d = os.path.dirname(trans)
            with open(trans, encoding="utf-8") as fh:
                for line in fh:
                    uid, _, text = line.strip().partition(" ")
                    if LS_MIN_WORDS <= len(text.split()) <= LS_MAX_WORDS:
                        items.append((uid, uid.split("-")[0], text, os.path.join(d, f"{uid}.flac")))
    splits = assign_splits([i[1] for i in items], test_frac=0.2, val_frac=0.1)
    return [
        Clip(id=f"ls:{uid}", source="librispeech", speaker=spk, split=splits[spk],
             text=text, label=NATIVE_LABEL, load_pcm16=lambda p=path: _ffmpeg_to_pcm16(path=p))
        for uid, spk, text, path in items
    ]


# --- Speech Accent Archive -----------------------------------------------------

@lru_cache(maxsize=1)
def _saa_group(path: str, rg: int) -> dict[str, bytes]:
    """English rows' audio of one parquet row group (sequential reads hit cache)."""
    import pyarrow.parquet as pq

    t = pq.ParquetFile(path).read_row_group(rg, columns=["id", "accent", "audio"]).to_pylist()
    return {r["id"]: r["audio"]["bytes"] for r in t if r["accent"] == "english"}


def saa_clips(data_dir: str = SAA_DIR) -> list[Clip]:
    import pyarrow.parquet as pq

    files = sorted(glob.glob(os.path.join(data_dir, "original-*.parquet"))) + sorted(
        glob.glob(os.path.join(data_dir, "other", "original-*.parquet"))
    )
    items = []  # (id, path, rg)
    for f in files:
        pf = pq.ParquetFile(f)
        for rg in range(pf.num_row_groups):
            meta = pf.read_row_group(rg, columns=["id", "accent"]).to_pylist()
            items += [(r["id"], f, rg) for r in meta if r["accent"] == "english"]
    splits = assign_splits([i[0] for i in items], test_frac=0.2, val_frac=0.1)
    return [
        Clip(id=f"saa:{sid}", source="saa", speaker=sid, split=splits[sid],
             text=SAA_PARAGRAPH, label=NATIVE_LABEL,
             load_pcm16=lambda s=sid, p=path, g=rg: _ffmpeg_to_pcm16(data=_saa_group(p, g)[s]))
        for sid, path, rg in items
    ]


# --- Piper TTS ----------------------------------------------------------------

def _voice_files(name: str) -> str:
    """Download (once) an official rhasspy/piper-voices en_US medium voice."""
    base = f"en_US-{name}-medium"
    onnx = os.path.join(VOICES_DIR, f"{base}.onnx")
    if not os.path.exists(onnx):
        os.makedirs(VOICES_DIR, exist_ok=True)
        url = f"https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/{name}/medium/{base}"
        for ext in (".onnx.json", ".onnx"):
            tmp = os.path.join(VOICES_DIR, base + ext + ".part")
            urllib.request.urlretrieve(url + ext, tmp)
            os.replace(tmp, os.path.join(VOICES_DIR, base + ext))
    return onnx


@lru_cache(maxsize=4)
def _piper_voice(name: str):
    from piper import PiperVoice

    return PiperVoice.load(_voice_files(name))


def piper_synth(voice: str, text: str) -> bytes:
    """Synthesize `text` with a TTS_VOICES entry -> pcm16 16 kHz mono."""
    from piper import SynthesisConfig

    name, _, spk = voice.partition("#")
    cfg = SynthesisConfig(speaker_id=int(spk)) if spk else None
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        _piper_voice(name).synthesize_wav(text, wf, syn_config=cfg)
    return _ffmpeg_to_pcm16(data=buf.getvalue())


def tts_clips(
    texts: list[str],
    voices: list[str] = TTS_VOICES,
    synth: Callable[[str, str], bytes] = piper_synth,
) -> list[Clip]:
    """Each unique text spoken by TTS_VOICES_PER_TEXT voices chosen by a stable
    hash. voices[-2:] are test, voices[-3] is val, the rest train."""
    split_of = {v: "train" for v in voices}
    split_of.update({v: "test" for v in voices[-2:]})
    split_of[voices[-3]] = "val"
    clips = []
    for text in sorted(set(texts)):
        h = zlib.crc32(text.encode("utf-8"))
        picks = random.Random(h).sample(voices, TTS_VOICES_PER_TEXT)
        for v in picks:
            clips.append(Clip(
                id=f"tts:{v}:{h:08x}", source="tts", speaker=v, split=split_of[v],
                text=text, label=NATIVE_LABEL, load_pcm16=lambda v=v, t=text: synth(v, t),
            ))
    return clips


# --- all sources ----------------------------------------------------------------

def iter_clips(sources: set[str]) -> Iterator[Clip]:
    so = speechocean_clips() if {"speechocean", "tts"} & sources else []
    if "speechocean" in sources:
        yield from so
    if "tts" in sources:
        yield from tts_clips([c.text for c in so if c.split == "train"])
    if "librispeech" in sources:
        yield from librispeech_clips()
    if "saa" in sources:
        yield from saa_clips()
