"""Tests for the resumable dataset builder (inference/training/build_dataset.py)."""

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, "/app")
sys.path.insert(0, "/training")

import build_dataset  # noqa: E402
from sources import Clip  # noqa: E402

TEXT = "Please call Stella and ask her to bring these things"
# A plausible, slightly accented transcript of TEXT.
IPA = "p l i s k ɔ l s t ɛ l ə æ n d æ s k h ɜ t u b ɹ ɪ ŋ d i z θ ɪ ŋ z"


def _clip(cid: str, fail: bool = False) -> Clip:
    def load() -> bytes:
        if fail:
            raise RuntimeError("corrupt audio")
        return b"\x00\x01" * 8000

    return Clip(id=cid, source="speechocean", speaker="0001", split="train",
                text=TEXT, label=7.0, load_pcm16=load)


class FakeTranscriber:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, pcm: bytes) -> str:
        self.calls += 1
        return IPA


def _rows(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


class TestBuildDataset(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tr = os.path.join(self.tmp.name, "transcripts.jsonl")
        self.ft = os.path.join(self.tmp.name, "features.jsonl")
        self.aug = lambda pcm, seed: pcm  # augmentation is tested elsewhere

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_variants_written(self) -> None:
        fake = FakeTranscriber()
        build_dataset.build_transcripts([_clip("so:a"), _clip("so:b")], self.tr, fake, augment_fn=self.aug)
        rows = _rows(self.tr)
        self.assertEqual(len(rows), 2 * (1 + build_dataset.AUG_COPIES))
        self.assertEqual({(r["id"], r["variant"]) for r in rows},
                         {(c, v) for c in ("so:a", "so:b") for v in range(3)})
        for key in ("id", "variant", "source", "speaker", "split", "text", "label", "actual_ipa"):
            self.assertIn(key, rows[0])

    def test_resume_skips_done(self) -> None:
        clips = [_clip("so:a"), _clip("so:b")]
        build_dataset.build_transcripts(clips, self.tr, FakeTranscriber(), augment_fn=self.aug)
        again = FakeTranscriber()
        n_new, n_err = build_dataset.build_transcripts(clips, self.tr, again, augment_fn=self.aug)
        self.assertEqual((n_new, n_err, again.calls), (0, 0, 0))
        self.assertEqual(len(_rows(self.tr)), 6)

    def test_bad_clip_skipped(self) -> None:
        clips = [_clip("so:a"), _clip("so:bad", fail=True), _clip("so:c")]
        n_new, n_err = build_dataset.build_transcripts(clips, self.tr, FakeTranscriber(), augment_fn=self.aug)
        self.assertEqual(n_err, 1)
        self.assertEqual({r["id"] for r in _rows(self.tr)}, {"so:a", "so:c"})

    def test_features_only_no_model(self) -> None:
        build_dataset.build_transcripts([_clip("so:a")], self.tr, FakeTranscriber(), augment_fn=self.aug)
        n = build_dataset.build_features(self.tr, self.ft)
        self.assertEqual(n, 3)
        row = _rows(self.ft)[0]
        for key in ("tokens", "mean_dev", "frac_ins", "frac_del", "dp_score",
                    "dev_rate", "n_expected", "n_actual", "label", "split"):
            self.assertIn(key, row)
        self.assertGreater(row["n_expected"], 0)

    def test_variant_seed_stable(self) -> None:
        self.assertEqual(build_dataset.variant_seed("so:a", 1), build_dataset.variant_seed("so:a", 1))
        self.assertNotEqual(build_dataset.variant_seed("so:a", 1), build_dataset.variant_seed("so:a", 2))


if __name__ == "__main__":
    unittest.main()
