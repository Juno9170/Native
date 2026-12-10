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

    PASSAGE20 = (
        "The quick brown fox jumps over the lazy dog while seven bright "
        "children quietly watch from behind the old wooden garden fence"
    )

    def _ipa_of_first(self, text: str, n_words: int) -> str:
        _, word_tokens, _, _ = scoring._expected_for(text)
        return " ".join(" ".join(t) for t in word_tokens[:n_words])

    def test_features_stop_early(self) -> None:
        # Reader stops after 8 of 20 words: unread words are NOT deletions.
        f = accent.extract_features(self.PASSAGE20, self._ipa_of_first(self.PASSAGE20, 8))
        self.assertLess(f.frac_del, 0.05)
        _, word_tokens, _, _ = scoring._expected_for(self.PASSAGE20)
        n_first8 = sum(len(t) for t in word_tokens[:8])
        self.assertLessEqual(f.n_expected, n_first8 + len(word_tokens[8]))
        self.assertLess(f.dev_rate, 0.1)

    def test_features_ignore_edge_sounds(self) -> None:
        # A breath/click before or after the reading is not pronunciation;
        # an extra sound inside the passage still is.
        ipa = self._ipa_of_first(self.PASSAGE20, 20)
        clean = accent.extract_features(self.PASSAGE20, ipa)
        edged = accent.extract_features(self.PASSAGE20, "h ʌ " + ipa + " h")
        self.assertEqual(edged, clean)
        toks = ipa.split()
        inner = " ".join(toks[:10] + ["ə"] + toks[10:])
        self.assertGreater(accent.extract_features(self.PASSAGE20, inner).frac_ins, 0)

    def test_features_silence(self) -> None:
        f = accent.extract_features(self.PASSAGE20, "")
        self.assertEqual(f.n_actual, 0)
        self.assertEqual(f.n_expected, 0)
        self.assertEqual(f.tokens, [])

    def test_features_match_score(self) -> None:
        ipa = self._ipa_of_first(self.PASSAGE20, 20).replace("ð", "d")
        f = accent.extract_features(self.PASSAGE20, ipa)
        self.assertEqual(f.dp_score, scoring.score(self.PASSAGE20, ipa)["score"])
        self.assertGreater(f.dev_rate, 0.0)
        self.assertTrue(any(t.startswith("S:ð>") for t in f.tokens))

    def test_features_no_words_raises(self) -> None:
        with self.assertRaises(ValueError):
            accent.extract_features("123 !!!", "h ə")

    def test_rating_strength_tier_agree(self) -> None:
        # Gauge (rating/tier) and accent card (strength) must never disagree,
        # including right at the rounding boundaries.
        level_for_tier = {"near-native": "mild", "moderate": "moderate", "strong-accent": "strong"}
        self.assertEqual(accent.rating_to_strength(10.0), 0.0)
        self.assertEqual(accent.rating_to_strength(9.0), 0.2)
        self.assertEqual(accent.rating_to_strength(5.0), 1.0)
        prev = -1.0
        for r10 in range(100, 49, -1):
            r = r10 / 10
            s = accent.rating_to_strength(r)
            self.assertGreaterEqual(s, prev)  # monotone: lower rating -> stronger
            prev = s
        for r10 in list(range(0, 101)) + [896, 899, 901, 695, 699, 701]:
            r = r10 / 10 if r10 <= 100 else r10 / 100
            res = accent.rating_response(r)
            tier = res["rating"]["tier"]
            self.assertEqual(tier, train_proficiency.accuracy_to_label(res["rating"]["score"]))
            self.assertEqual(res["strength"]["level"], level_for_tier[tier])
            self.assertEqual(res["strength"]["score"], accent.rating_to_strength(res["rating"]["score"]))


class _DevRateMember(torch.nn.Module):
    """Deterministic stand-in for a trained RatingNet: 10 - 20 * dev_rate."""

    def forward(self, type_ids, exp_ids, act_ids, dist, scalars):
        return (10.0 - 20.0 * scalars[:, 5]).clamp(0.0, 10.0)


class TestEndpoints(unittest.TestCase):
    TEXT = TestAccentAndScoring.PASSAGE20

    def setUp(self) -> None:
        enc = accent.TokenEncoder.build([["S:θ>s", "D:h"]], min_freq=1)
        self.ens = accent.RatingEnsemble(enc, [_DevRateMember()], min_phonemes=20)
        self._saved = accent._proficiency_classifier
        accent._proficiency_classifier = self.ens

    def tearDown(self) -> None:
        accent._proficiency_classifier = self._saved

    def _ipa(self, n_words: int, swap: tuple[str, str] | None = None) -> str:
        _, word_tokens, _, _ = scoring._expected_for(self.TEXT)
        ipa = " ".join(" ".join(t) for t in word_tokens[:n_words])
        return ipa.replace(*swap) if swap else ipa

    def _status(self, text: str, ipa: str) -> int:
        with self.assertRaises(HTTPException) as ctx:
            main.classify_accent_ep(main.ScoreRequest(text=text, actualIpa=ipa))
        return ctx.exception.status_code

    def test_classify_short_400(self) -> None:
        # 4 words read (~14 phonemes): past the 10-phoneme speech floor but
        # below the model's min_phonemes gate (20 expected tokens).
        self.assertGreaterEqual(len(self._ipa(4).split()), 10)
        self.assertEqual(self._status(self.TEXT, self._ipa(4)), 400)

    def test_classify_silence_400(self) -> None:
        self.assertEqual(self._status(self.TEXT, ""), 400)

    def test_classify_no_words_400(self) -> None:
        self.assertEqual(self._status("123 !!!", "h ə l oʊ w ɜː l d h ə l oʊ"), 400)

    def test_classify_response_shape(self) -> None:
        res = main.classify_accent_ep(main.ScoreRequest(text=self.TEXT, actualIpa=self._ipa(20, ("ð", "d"))))
        self.assertEqual(set(res), {"rating", "strength"})
        level_for_tier = {"near-native": "mild", "moderate": "moderate", "strong-accent": "strong"}
        self.assertEqual(res["strength"]["level"], level_for_tier[res["rating"]["tier"]])
        self.assertEqual(main.proficiency_ep(main.ScoreRequest(text=self.TEXT, actualIpa=self._ipa(20))).keys(),
                         {"rating", "strength"})

    def test_stop_early_not_strong(self) -> None:
        res = main.classify_accent_ep(main.ScoreRequest(text=self.TEXT, actualIpa=self._ipa(12)))
        self.assertNotEqual(res["strength"]["level"], "strong")
        self.assertEqual(res["rating"]["tier"], "near-native")

    def test_unavailable_503(self) -> None:
        accent._proficiency_classifier = None
        saved = accent.PROFICIENCY_CHECKPOINT_PATH
        accent.PROFICIENCY_CHECKPOINT_PATH = "/nonexistent/proficiency.pt"
        try:
            self.assertEqual(self._status(self.TEXT, self._ipa(20)), 503)
        finally:
            accent.PROFICIENCY_CHECKPOINT_PATH = saved


class TestModelV2(unittest.TestCase):
    def _encoder(self):
        return accent.TokenEncoder.build([["S:θ>s", "D:h", "I:ə", "S:ð>d", "M:t"]] * 3, min_freq=1)

    def _features(self, tokens):
        return accent.Features(tokens=tokens, mean_dev=0.2, frac_ins=0.1, frac_del=0.1,
                               dp_score=0.8, dev_rate=0.3, n_expected=40, n_actual=38)

    def test_parse_token(self) -> None:
        self.assertEqual(accent.parse_token("S:θ>s"), (0, "θ", "s"))
        self.assertEqual(accent.parse_token("D:h"), (1, "h", ""))
        self.assertEqual(accent.parse_token("I:ə"), (2, "", "ə"))

    def test_unseen_substitution_not_unk(self) -> None:
        enc = self._encoder()
        # θ>d never occurred, but both phones are known.
        type_ids, exp_ids, act_ids, dist = enc.encode(["S:θ>d"])
        self.assertNotEqual(int(exp_ids[0]), accent.UNK)
        self.assertNotEqual(int(act_ids[0]), accent.UNK)
        self.assertEqual(int(exp_ids[0]), enc.phones["θ"])
        self.assertEqual(int(act_ids[0]), enc.phones["d"])
        self.assertGreater(float(dist[0]), 0.0)
        # Match tokens are dropped.
        self.assertEqual(len(enc.encode(["M:t", "D:h"])[0]), 1)

    def test_ratingnet_range_and_no_nan(self) -> None:
        enc = self._encoder()
        net = accent.RatingNet(len(enc.phones))
        net.eval()
        batch = accent.collate_encoded([enc.encode([]), enc.encode(["S:θ>s", "D:h"])])
        scalars = torch.zeros((2, accent.N_SCALARS))
        out = net(*batch, scalars)
        self.assertEqual(out.shape, (2,))
        self.assertFalse(torch.isnan(out).any().item())
        self.assertTrue(((out >= 0) & (out <= 10)).all().item())

    def test_long_input_cropped(self) -> None:
        enc = self._encoder()
        toks = ["S:θ>s", "D:h", "I:ə", "S:ð>d"] * 500
        ens = accent.RatingEnsemble(enc, [accent.RatingNet(len(enc.phones)).eval()], min_phonemes=10)
        self.assertEqual(len(enc.encode(toks)[0]), accent.MAX_LEN)
        self.assertAlmostEqual(ens.predict(self._features(toks)),
                               ens.predict(self._features(toks[: accent.MAX_LEN])), places=5)

    def test_scalar_vector(self) -> None:
        v = accent.scalar_vector(self._features(["S:θ>s", "D:h", "M:t", "M:k"]))
        self.assertEqual(len(v), accent.N_SCALARS)
        self.assertAlmostEqual(v[3], 0.25)  # frac_sub over all tokens
        self.assertAlmostEqual(v[4], 0.8)   # dp_score

    def test_rating_response_consistency(self) -> None:
        r = accent.rating_response(10.0)
        self.assertEqual(r["rating"], {"score": 10.0, "outOf": 10, "tier": "near-native"})
        self.assertEqual(r["strength"], {"level": "mild", "score": 0.0})
        r = accent.rating_response(6.96)  # rounds to 7.0 -> moderate
        self.assertEqual(r["rating"]["tier"], "moderate")
        self.assertEqual(r["strength"]["level"], "moderate")
        self.assertEqual(set(r), {"rating", "strength"})

    def test_ensemble_save_load_roundtrip(self) -> None:
        import tempfile
        enc = self._encoder()
        ens = accent.RatingEnsemble(enc, [accent.RatingNet(len(enc.phones)).eval() for _ in range(2)], min_phonemes=24)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "p.pt")
            ens.save(path, eval_metrics={"x": 1})
            back = accent.RatingEnsemble.load(path)
        self.assertEqual(back.min_phonemes, 24)
        f = self._features(["S:θ>s", "D:h"])
        self.assertAlmostEqual(back.predict(f), ens.predict(f), places=5)

    def test_predict_fast_on_cpu(self) -> None:
        import time
        enc = self._encoder()
        ens = accent.RatingEnsemble(enc, [accent.RatingNet(len(enc.phones)).eval() for _ in range(5)], min_phonemes=10)
        f = self._features(["S:θ>s", "D:h", "I:ə", "S:ð>d"] * 40)  # ~200-word passage's deviations
        ens.predict(f)
        times = []
        for _ in range(20):
            t0 = time.perf_counter()
            ens.predict(f)
            times.append(time.perf_counter() - t0)
        # Median: robust to load spikes from other processes on the host. The
        # spec budget is 10 ms on an idle host; LATENCY_BUDGET_MS loosens it
        # only while a heavy job (dataset extraction) shares the CPU.
        budget = float(os.environ.get("LATENCY_BUDGET_MS", "10")) / 1000
        self.assertLess(sorted(times)[len(times) // 2], budget)


if __name__ == "__main__":
    unittest.main()
