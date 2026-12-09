"""Tests for training source manifests (inference/training/sources.py)."""

import io
import json
import os
import sys
import tempfile
import unittest
import wave

import numpy as np
import pandas as pd

sys.path.insert(0, "/app")
sys.path.insert(0, "/training")

import sources  # noqa: E402


def _wav_bytes(seconds: float = 0.5) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(np.zeros(int(16000 * seconds), dtype="<i2").tobytes())
    return buf.getvalue()


def _make_speechocean(root: str) -> None:
    scores = {}
    for split, spks in (("train", range(1, 21)), ("test", range(21, 26))):
        os.makedirs(os.path.join(root, split))
        wav_scp, utt2spk = [], []
        for s in spks:
            spk = f"{s:04d}"
            os.makedirs(os.path.join(root, "WAVE", f"SPEAKER{spk}"), exist_ok=True)
            for u in range(2):
                utt = f"{spk}{u:05d}"
                rel = f"WAVE/SPEAKER{spk}/{utt}.WAV"
                with open(os.path.join(root, rel), "wb") as fh:
                    fh.write(_wav_bytes())
                wav_scp.append(f"{utt} {rel}")
                utt2spk.append(f"{utt} {spk}")
                scores[utt] = {"accuracy": 5 + (s % 5), "text": f"WE CALL IT BEAR {s}", "words": []}
        with open(os.path.join(root, split, "wav.scp"), "w") as fh:
            fh.write("\n".join(wav_scp) + "\n")
        with open(os.path.join(root, split, "utt2spk"), "w") as fh:
            fh.write("\n".join(utt2spk) + "\n")
    os.makedirs(os.path.join(root, "resource"))
    with open(os.path.join(root, "resource", "scores.json"), "w") as fh:
        json.dump(scores, fh)


def _make_librispeech(root: str) -> None:
    lines = {
        "1-10-0000": "THIS IS A SHORT ONE",                      # 5 words: keep
        "1-10-0001": "TOO SHORT NOW",                            # 3 words: drop
        "1-10-0002": " ".join(["WORD"] * 30),                    # 30 words: drop
        "1-10-0003": " ".join(["WORD"] * 25),                    # 25 words: keep
    }
    for spk in range(1, 11):
        d = os.path.join(root, "dev-clean", str(spk), "10")
        os.makedirs(d)
        with open(os.path.join(d, f"{spk}-10.trans.txt"), "w") as fh:
            for uid, txt in lines.items():
                uid = uid.replace("1-", f"{spk}-", 1)
                fh.write(f"{uid} {txt}\n")
                open(os.path.join(d, f"{uid}.flac"), "wb").close()


def _make_saa(data_dir: str) -> None:
    rows = [
        {"id": f"english{i}", "accent": "english", "audio": {"bytes": _wav_bytes(), "path": "x.mp3"}}
        for i in range(1, 11)
    ] + [{"id": "mandarin1", "accent": "mandarin", "audio": {"bytes": _wav_bytes(), "path": "y.mp3"}}]
    pd.DataFrame(rows).to_parquet(os.path.join(data_dir, "original-00000-of-00001.parquet"))


class TestSources(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        base = cls.tmp.name
        cls.so_root = os.path.join(base, "so")
        cls.ls_root = os.path.join(base, "ls")
        cls.saa_dir = os.path.join(base, "saa")
        os.makedirs(cls.saa_dir)
        _make_speechocean(cls.so_root)
        _make_librispeech(cls.ls_root)
        _make_saa(cls.saa_dir)
        cls.so = sources.speechocean_clips(cls.so_root)
        cls.ls = sources.librispeech_clips(cls.ls_root)
        cls.saa = sources.saa_clips(cls.saa_dir)
        voices = [f"v{i}" for i in range(10)]
        texts = [f"we call it bear number {i}" for i in range(50)]
        cls.tts = sources.tts_clips(texts, voices, synth=lambda v, t: b"")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def all_clips(self):
        return self.so + self.ls + self.saa + self.tts

    def test_ids_unique_and_prefixed(self) -> None:
        ids = [c.id for c in self.all_clips()]
        self.assertEqual(len(ids), len(set(ids)))
        prefix = {"speechocean": "so:", "tts": "tts:", "librispeech": "ls:", "saa": "saa:"}
        for c in self.all_clips():
            self.assertTrue(c.id.startswith(prefix[c.source]), c.id)

    def test_librispeech_word_filter(self) -> None:
        for c in self.ls:
            self.assertGreaterEqual(len(c.text.split()), 4)
            self.assertLessEqual(len(c.text.split()), 25)
        self.assertEqual(len(self.ls), 2 * 10)

    def test_speaker_splits_disjoint(self) -> None:
        for src in ("speechocean", "librispeech", "saa", "tts"):
            seen: dict[str, str] = {}
            for c in self.all_clips():
                if c.source != src:
                    continue
                self.assertEqual(seen.setdefault(c.speaker, c.split), c.split, (src, c.speaker))

    def test_speechocean_official_test_kept(self) -> None:
        test_spks = {c.speaker for c in self.so if c.split == "test"}
        self.assertEqual(test_spks, {f"{s:04d}" for s in range(21, 26)})
        self.assertTrue(any(c.split == "val" for c in self.so))

    def test_split_deterministic(self) -> None:
        again = sources.librispeech_clips(self.ls_root)
        self.assertEqual([(c.id, c.split) for c in again], [(c.id, c.split) for c in self.ls])

    def test_natives_label_10(self) -> None:
        for c in self.ls + self.saa + self.tts:
            self.assertEqual(c.label, 10.0)
        self.assertTrue(all(c.text == sources.SAA_PARAGRAPH for c in self.saa))
        self.assertEqual(len(self.saa), 10)  # non-english rows excluded

    def test_tts_voice_splits(self) -> None:
        by_split: dict[str, set] = {}
        for c in self.tts:
            by_split.setdefault(c.split, set()).add(c.speaker)
        # Last two voices held out for test, the one before for val.
        self.assertEqual(by_split["test"], {"v8", "v9"})
        self.assertEqual(by_split["val"], {"v7"})
        self.assertEqual(len(sources.TTS_VOICES[-2:]), 2)
        # Each text is spoken by exactly 2 voices.
        per_text: dict[str, int] = {}
        for c in self.tts:
            per_text[c.text] = per_text.get(c.text, 0) + 1
        self.assertEqual(set(per_text.values()), {2})

    def test_speechocean_label_and_loader(self) -> None:
        c = self.so[0]
        self.assertTrue(0.0 <= c.label <= 10.0)
        pcm = c.load_pcm16()
        self.assertEqual(len(pcm) % 2, 0)
        self.assertGreater(len(pcm), 0)


if __name__ == "__main__":
    unittest.main()
