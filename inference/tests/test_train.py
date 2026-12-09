"""Tests for proficiency v2 training/eval (inference/training/train_proficiency.py)."""

import json
import os
import random
import sys
import tempfile
import unittest

sys.path.insert(0, "/app")
sys.path.insert(0, "/training")

import train_proficiency as tp  # noqa: E402
from app import accent  # noqa: E402

DEV = ["S:θ>s", "S:ð>d", "D:h", "I:ə", "S:ɹ>l", "S:v>w", "D:t", "I:ɪ"]


def _row(rid, source, speaker, split, label, variant=0, rng=None):
    rng = rng or random.Random(hash(rid) & 0xFFFF)
    n_exp = rng.randint(10, 60)
    n_dev = max(0, int((10 - label) / 10 * n_exp * rng.uniform(0.6, 1.4)))
    toks = ["M:k"] * (n_exp - min(n_dev, n_exp)) + [rng.choice(DEV) for _ in range(n_dev)]
    rng.shuffle(toks)
    return {
        "id": rid, "variant": variant, "source": source, "speaker": speaker, "split": split,
        "text": "x", "label": float(label), "actual_ipa": "x", "tokens": toks,
        "mean_dev": 0.05 * n_dev / max(n_exp, 1), "frac_ins": 0.02, "frac_del": 0.03,
        "dp_score": max(0.0, 1 - n_dev / max(n_exp, 1)), "dev_rate": n_dev / max(n_exp, 1),
        "n_expected": n_exp, "n_actual": n_exp,
    }


def synthetic_rows(seed=0):
    rng = random.Random(seed)
    rows = []
    for split, n_spk in (("train", 8), ("val", 2), ("test", 3)):
        for s in range(n_spk):
            spk = f"{split}{s}"
            base = rng.uniform(4, 9.5)
            for u in range(4):
                for v in range(3):
                    rows.append(_row(f"so:{spk}-{u}", "speechocean", spk, split,
                                     round(min(10, max(0, base + rng.uniform(-1, 1)))), v, rng))
        for src in ("tts", "librispeech", "saa"):
            for s in range(2):
                spk = f"{src}-{split}{s}"
                for u in range(3):
                    for v in range(3):
                        rows.append(_row(f"{src}:{spk}-{u}", src, spk, split, 10.0, v, rng))
    return rows


class TestTrain(unittest.TestCase):
    def test_native_weighting(self) -> None:
        rows = [r for r in synthetic_rows() if r["split"] == "train"]
        w = tp.row_weights(rows)
        learner = sum(wi for wi, r in zip(w, rows) if r["source"] == "speechocean")
        native = sum(wi for wi, r in zip(w, rows) if r["source"] != "speechocean")
        self.assertAlmostEqual(learner, native, delta=0.01 * learner)
        per_src = {s: sum(wi for wi, r in zip(w, rows) if r["source"] == s)
                   for s in ("tts", "librispeech", "saa")}
        for v in per_src.values():
            self.assertAlmostEqual(v, native / 3, delta=0.01 * native)

    def test_no_speaker_leakage(self) -> None:
        splits = tp.split_rows(synthetic_rows())
        for src in ("speechocean", "tts", "librispeech", "saa"):
            spk = {s: {r["speaker"] for r in splits[s] if r["source"] == src} for s in splits}
            self.assertTrue(spk["train"].isdisjoint(spk["val"]))
            self.assertTrue(spk["train"].isdisjoint(spk["test"]))
            self.assertTrue(spk["val"].isdisjoint(spk["test"]))

    def test_combine_rows(self) -> None:
        rows = [_row(f"so:a-{i}", "speechocean", "a", "train", 6 + i) for i in range(3)]
        c = tp.combine_rows(rows)
        self.assertEqual(c["n_expected"], sum(r["n_expected"] for r in rows))
        self.assertEqual(len(c["tokens"]), sum(len(r["tokens"]) for r in rows))
        self.assertAlmostEqual(c["label"], 7.0)
        n_dev = sum(1 for r in rows for t in r["tokens"] if not t.startswith("M:"))
        self.assertAlmostEqual(c["dev_rate"], n_dev / c["n_expected"])

    def test_pass_bar_logic(self) -> None:
        good = {
            "clean": {
                "speechocean_utterances": {"pearson": 0.60, "dp_score_pearson": 0.48},
                "speechocean_passages": {"pearson": 0.80},
                "natives": {"tts": {"share_ge_9": 0.9}, "librispeech": {"share_ge_9": 0.86},
                            "saa": {"share_ge_9": 0.95}},
            },
            "augmented": {"speechocean_utterances": {"pearson": 0.57}},
        }
        res = tp.pass_bar(good)
        self.assertTrue(all(res.values()), res)
        bad = json.loads(json.dumps(good))
        bad["clean"]["speechocean_utterances"]["pearson"] = 0.47  # below dp score and 0.55
        bad["clean"]["natives"]["librispeech"]["share_ge_9"] = 0.80
        bad["augmented"]["speechocean_utterances"]["pearson"] = 0.40
        res = tp.pass_bar(bad)
        self.assertFalse(res["utterance_pearson_gt_0.55"])
        self.assertFalse(res["utterance_pearson_gt_dp_score"])
        self.assertFalse(res["natives_librispeech_ge_9_share_ge_0.85"])
        self.assertTrue(res["natives_tts_ge_9_share_ge_0.85"])
        self.assertTrue(res["passage_pearson_ge_0.79"])

    def test_min_phonemes_rule(self) -> None:
        curve = {"10": {"mae": 2.5, "native_share_ge_9": 0.5},
                 "20": {"mae": 1.4, "native_share_ge_9": 0.82},
                 "40": {"mae": 1.2, "native_share_ge_9": 0.9},
                 "80": {"mae": 1.0, "native_share_ge_9": 0.95},
                 "160": {"mae": 0.9, "native_share_ge_9": 0.97}}
        self.assertEqual(tp.choose_min_phonemes(curve), 20)
        curve["40"]["mae"] = 1.6  # a worse bucket above 20 pushes the gate past it
        self.assertEqual(tp.choose_min_phonemes(curve), 80)
        self.assertEqual(tp.choose_min_phonemes({k: {"mae": 0.5, "native_share_ge_9": 1.0}
                                                 for k in curve}), 10)

    def test_end_to_end_tiny(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            feats = os.path.join(d, "features.jsonl")
            with open(feats, "w", encoding="utf-8") as fh:
                for r in synthetic_rows():
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            ckpt, ev = os.path.join(d, "p.pt"), os.path.join(d, "e.json")
            tp.run(feats, ckpt, ev, epochs=2, seeds=[1, 2], device="cpu")
            ens = accent.RatingEnsemble.load(ckpt)
            self.assertEqual(len(ens.members), 2)
            with open(ev, encoding="utf-8") as fh:
                m = json.load(fh)
        for cond in ("clean", "augmented"):
            for key in ("speechocean_utterances", "speechocean_passages"):
                for k in ("n", "pearson", "spearman", "mae", "tier_accuracy", "tier_macro_f1",
                          "majority_baseline", "dp_score_pearson"):
                    self.assertIn(k, m[cond][key], (cond, key, k))
            for src in ("tts", "librispeech", "saa"):
                self.assertEqual(set(m[cond]["natives"][src]), {"n", "share_ge_9", "mean_rating"})
            self.assertIn("learner_false_near_native", m[cond])
        self.assertIn("length_curve", m)
        self.assertIn("min_phonemes", m)
        self.assertIn("pass_bar", m)
        self.assertEqual(ens.min_phonemes, m["min_phonemes"])


if __name__ == "__main__":
    unittest.main()
