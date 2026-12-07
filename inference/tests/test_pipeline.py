"""Unit tests for Native inference, DP alignment, and speechocean762 helpers."""

import os
import sys
import unittest

import torch

sys.path.insert(0, "/app")
sys.path.insert(0, "/training")

from fastapi import HTTPException  # noqa: E402

from app import accent, main, scoring  # noqa: E402
import eval_speechocean  # noqa: E402
import train_proficiency  # noqa: E402


class TestAccentAndScoring(unittest.TestCase):
    def test_accent_net_all_pad_no_nan(self) -> None:
        model = accent.AccentNet(vocab_size=16, n_classes=3)
        model.eval()
        ids = torch.tensor([[accent.PAD, accent.PAD], [2, 3]])
        scalars = torch.zeros((2, accent.AccentNet.N_SCALARS))
        logits = model(ids, scalars)
        self.assertEqual(logits.shape, (2, 3))
        self.assertFalse(torch.isnan(logits).any().item())

    def test_compute_deviation_features(self) -> None:
        expected = ["h", "ə", "l", "oʊ"]
        actual = ["h", "ə", "l", "o"]
        pairs = scoring._align(expected, actual, {}, del_cost=1.0)
        tokens, mean_dev, frac_ins, frac_del = accent.compute_deviation_features(
            pairs, expected, actual, {}, scoring._positional_cost
        )
        self.assertEqual(len(tokens), len(pairs))
        self.assertGreaterEqual(mean_dev, 0.0)
        self.assertGreaterEqual(frac_ins, 0.0)
        self.assertLessEqual(frac_ins, 1.0)
        self.assertGreaterEqual(frac_del, 0.0)
        self.assertLessEqual(frac_del, 1.0)
        self.assertEqual(tokens, accent.pairs_to_tokens(pairs, expected, actual, {}, scoring._positional_cost))

    def test_scoring_general_american(self) -> None:
        res = scoring.score("hello world", "h ə l oʊ w ɜː l d")
        self.assertGreater(res["score"], 0.8)
        self.assertEqual(len(res["words"]), 2)
        for w in res["words"]:
            self.assertGreaterEqual(w["score"], 0.0)
            self.assertLessEqual(w["score"], 1.0)

    def test_speechocean_disjoint_speakers(self) -> None:
        data_dir = os.environ.get("SPEECHOCEAN_DIR", "/speechocean762")
        if not os.path.isdir(data_dir):
            self.skipTest("speechocean762 not mounted")
        tr = eval_speechocean.load_manifest(data_dir, "train")
        te = eval_speechocean.load_manifest(data_dir, "test")
        self.assertEqual(len(tr), 2500)
        self.assertEqual(len(te), 2500)
        self.assertTrue({r[2] for r in tr}.isdisjoint({r[2] for r in te}))
        pcm = eval_speechocean.read_pcm16(tr[0][3])
        self.assertGreater(len(pcm), 0)
        self.assertEqual(len(pcm) % 2, 0)

    def test_proficiency_helpers(self) -> None:
        self.assertEqual(train_proficiency.accuracy_to_label(10), "near-native")
        self.assertEqual(train_proficiency.accuracy_to_label(8), "moderate")
        self.assertEqual(train_proficiency.accuracy_to_label(5), "strong-accent")
        merged = train_proficiency.combine_utterances(
            [
                {
                    "speaker": "0001",
                    "tokens": ["M:w", "S:e>a"],
                    "mean_dev": 0.25,
                    "human_accuracy": 8,
                },
                {
                    "speaker": "0001",
                    "tokens": ["M:t", "D:s"],
                    "mean_dev": 0.0,
                    "human_accuracy": 10,
                },
            ]
        )
        self.assertEqual(merged["label"], "near-native")
        self.assertEqual(len(merged["tokens"]), 4)

    def test_checkpoints_and_endpoints(self) -> None:
        if not (
            os.path.exists(accent.CHECKPOINT_PATH)
            and os.path.exists(accent.PROFICIENCY_CHECKPOINT_PATH)
        ):
            self.skipTest("trained checkpoints not present")

        req = main.ScoreRequest(
            text="Please call Stella and ask her to bring these things with her from the store.",
            actualIpa="p l iː z k ɔː l s t ɛ l ə æ n d æ s k h ɜː t ə b ɹ ɪ ŋ ð iː z θ ɪ ŋ z w ɪ θ h ɜː f ɹ ʌ m ð ə s t ɔː ɹ",
        )
        accent_res = main.classify_accent_ep(req)
        self.assertIn("accent", accent_res)
        self.assertIn("strength", accent_res)
        self.assertIn(accent_res["strength"]["level"], ("mild", "moderate", "strong"))
        self.assertGreaterEqual(accent_res["strength"]["score"], 0.0)
        self.assertLessEqual(accent_res["strength"]["score"], 1.0)
        self.assertIn("proficiency", accent_res)
        self.assertIn(
            accent_res["proficiency"]["level"],
            ("near-native", "moderate", "strong-accent"),
        )
        self.assertAlmostEqual(
            sum(accent_res["proficiency"]["probabilities"].values()), 1.0, places=2
        )

        prof_res = main.proficiency_ep(req)
        self.assertEqual(prof_res["proficiency"]["level"], accent_res["proficiency"]["level"])
        self.assertEqual(prof_res["strength"], accent_res["strength"])

        short_req = main.ScoreRequest(text="hello", actualIpa="h ə")
        with self.assertRaises(HTTPException) as ctx:
            main.classify_accent_ep(short_req)
        self.assertEqual(ctx.exception.status_code, 400)
        # /proficiency accepts shorter utterances (>= 1 phoneme).
        short_prof = main.proficiency_ep(short_req)
        self.assertIn("proficiency", short_prof)


if __name__ == "__main__":
    unittest.main()
