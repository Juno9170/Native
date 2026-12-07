"""Extract features from speechocean762 and evaluate Native's DP scorer.

Reads 16 kHz mono WAV audio from speechocean762 (train and test splits), runs
Wav2Vec2 phoneme transcription + DP alignment/scoring against General American
(espeak-ng en-us), caches per-utterance features + human expert labels to
/training/speechocean_features.jsonl, and computes sentence-level and word-level
correlation/error metrics against human expert scores.

Idempotent: utterances already present in speechocean_features.jsonl are skipped.
"""

import argparse
import json
import multiprocessing
import os
import subprocess
import sys
import time
import wave

import numpy as np
import torch

sys.path.insert(0, os.environ.get("NATIVE_APP_DIR", "/app"))
from app import accent, scoring, transcribe  # noqa: E402

DATA_DIR = os.environ.get("SPEECHOCEAN_DIR", "/speechocean762")
OUT_PATH = os.environ.get(
    "SPEECHOCEAN_FEATURES", "/training/speechocean_features.jsonl"
)
EVAL_PATH = os.environ.get("SPEECHOCEAN_EVAL", "/training/speechocean_eval.json")


def read_pcm16(wav_path: str) -> bytes:
    """Read 16 kHz mono s16le WAV directly; fall back to ffmpeg if format differs."""
    with wave.open(wav_path, "rb") as wf:
        if (
            wf.getnchannels() == 1
            and wf.getsampwidth() == 2
            and wf.getframerate() == 16000
        ):
            return wf.readframes(wf.getnframes())
    proc = subprocess.run(
        [
            "ffmpeg", "-v", "error", "-i", wav_path,
            "-f", "s16le", "-ac", "1", "-ar", "16000", "pipe:1",
        ],
        capture_output=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.decode()[:200])
    return proc.stdout


def load_kaldi_map(path: str) -> dict[str, str]:
    mapping: dict[str, str] = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            parts = line.strip().split(None, 1)
            if len(parts) == 2:
                mapping[parts[0]] = parts[1]
    return mapping


def load_manifest(data_dir: str, split: str) -> list[tuple[str, str, str, str]]:
    """Return [(utt_id, split, speaker, abs_wav_path), ...] interleaved
    round-robin by speaker so partial runs cover all speakers evenly."""
    wav_scp = load_kaldi_map(os.path.join(data_dir, split, "wav.scp"))
    utt2spk = load_kaldi_map(os.path.join(data_dir, split, "utt2spk"))
    by_spk: dict[str, list[tuple[str, str, str, str]]] = {}
    for utt_id, rel_wav in sorted(wav_scp.items()):
        spk = utt2spk[utt_id]
        by_spk.setdefault(spk, []).append(
            (utt_id, split, spk, os.path.join(data_dir, rel_wav))
        )
    rows: list[tuple[str, str, str, str]] = []
    spks = sorted(by_spk)
    max_len = max((len(v) for v in by_spk.values()), default=0)
    for i in range(max_len):
        for spk in spks:
            if i < len(by_spk[spk]):
                rows.append(by_spk[spk][i])
    return rows


def _average_ranks(x: np.ndarray) -> np.ndarray:
    """Compute 1-based average ranks for Spearman correlation (handles ties)."""
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    sorted_x = x[order]
    i = 0
    n = len(x)
    while i < n:
        j = i + 1
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or np.std(a) == 0.0 or np.std(b) == 0.0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2:
        return 0.0
    return _pearson(_average_ranks(a), _average_ranks(b))


def regression_metrics(pred: np.ndarray, target: np.ndarray) -> dict[str, float]:
    diff = pred - target
    return {
        "n": int(len(target)),
        "pearson_r": round(_pearson(pred, target), 4),
        "spearman_rho": round(_spearman(pred, target), 4),
        "mae": round(float(np.mean(np.abs(diff))), 4),
        "rmse": round(float(np.sqrt(np.mean(diff ** 2))), 4),
    }


def evaluate_rows(rows: list[dict]) -> dict:
    """Compute sentence-level and word-level DP scorer metrics per split."""
    report: dict = {}
    for split in ("train", "test"):
        sub = [r for r in rows if r["split"] == split]
        if not sub:
            continue
        dp_10 = np.array([r["dp_score"] * 10.0 for r in sub], dtype=np.float64)
        hum_acc = np.array([r["human_accuracy"] for r in sub], dtype=np.float64)
        hum_tot = np.array([r["human_total"] for r in sub], dtype=np.float64)

        w_pred: list[float] = []
        w_true: list[float] = []
        matched_utts = 0
        for r in sub:
            dp_words = r["dp_words"]
            hum_words = r["human_word_accuracy"]
            if len(dp_words) == len(hum_words) and [
                w["word"].upper() for w in dp_words
            ] == r["human_word_texts"]:
                matched_utts += 1
                for dw, hw in zip(dp_words, hum_words):
                    w_pred.append(dw["score"] * 10.0)
                    w_true.append(float(hw))

        report[split] = {
            "utterances": len(sub),
            "speakers": len({r["speaker"] for r in sub}),
            "sentence_vs_accuracy": regression_metrics(dp_10, hum_acc),
            "sentence_vs_total": regression_metrics(dp_10, hum_tot),
            "word_level": {
                "matched_utterances": matched_utts,
                **regression_metrics(
                    np.array(w_pred, dtype=np.float64),
                    np.array(w_true, dtype=np.float64),
                ),
            },
        }
    return report


def _process_one(item: tuple[tuple[str, str, str, str], str, bool]) -> tuple[str, dict | None, str | None]:
    """Worker-safe single-utterance feature extraction."""
    (utt_id, split, spk, wav_path), text, denoise = item
    meta = _WORKER_SCORES[utt_id]
    try:
        pcm = read_pcm16(wav_path)
        ipa = transcribe.transcribe_pcm16(pcm, denoise=denoise)
        score_res = scoring.score(text, ipa)
        _, _, expected_tokens, alts = scoring._expected_for(text)
        actual_tokens = scoring.normalize_ipa(ipa).split()
        pairs = scoring._align(expected_tokens, actual_tokens, alts, del_cost=1.0)
        tokens, mean_dev, frac_ins, frac_del = accent.compute_deviation_features(
            pairs,
            expected_tokens,
            actual_tokens,
            alts,
            scoring._positional_cost,
        )
        record = {
            "id": utt_id,
            "split": split,
            "speaker": spk,
            "text": text,
            "actual_ipa": ipa,
            "dp_score": score_res["score"],
            "dp_words": [
                {"word": w["word"], "score": w["score"]} for w in score_res["words"]
            ],
            "human_accuracy": meta["accuracy"],
            "human_total": meta["total"],
            "human_fluency": meta["fluency"],
            "human_prosodic": meta["prosodic"],
            "human_completeness": meta["completeness"],
            "human_word_texts": [w["text"].upper() for w in meta["words"]],
            "human_word_accuracy": [w["accuracy"] for w in meta["words"]],
            "mean_dev": round(mean_dev, 4),
            "frac_ins": round(frac_ins, 4),
            "frac_del": round(frac_del, 4),
            "tokens": tokens,
        }
        return utt_id, record, None
    except Exception as exc:
        return utt_id, None, repr(exc)


_WORKER_SCORES: dict = {}


def _init_worker(scores_db: dict, num_threads: int) -> None:
    global _WORKER_SCORES
    _WORKER_SCORES = scores_db
    if num_threads > 0:
        torch.set_num_threads(num_threads)
    transcribe.load_model()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["all", "train", "test"], default="all")
    parser.add_argument("--limit", type=int, default=0, help="Max new utterances to process (0 = all)")
    parser.add_argument("--workers", type=int, default=1, help="Parallel worker processes")
    parser.add_argument("--threads", type=int, default=0, help="torch threads per worker (0 = default)")
    parser.add_argument("--denoise", action="store_true", help="Enable noisereduce before Wav2Vec2")
    parser.add_argument("--eval-only", action="store_true", help="Only evaluate existing features JSONL")
    args = parser.parse_args()

    scores_path = os.path.join(DATA_DIR, "resource", "scores.json")
    with open(scores_path, encoding="utf-8") as fh:
        scores_db = json.load(fh)

    train_rows = load_manifest(DATA_DIR, "train")
    test_rows = load_manifest(DATA_DIR, "test")
    train_spks = {r[2] for r in train_rows}
    test_spks = {r[2] for r in test_rows}
    assert train_spks.isdisjoint(test_spks), "train/test speakers must be disjoint"

    if not args.eval_only:
        manifest = (
            train_rows if args.split == "train"
            else test_rows if args.split == "test"
            else train_rows + test_rows
        )
        done: set[str] = set()
        if os.path.exists(OUT_PATH):
            with open(OUT_PATH, encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        done.add(json.loads(line)["id"])
        print(
            f"already extracted: {len(done)} / {len(manifest)} (split={args.split})",
            flush=True,
        )

        todo = [row for row in manifest if row[0] not in done]
        if args.limit > 0:
            todo = todo[: args.limit]

        if todo:
            os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
            t0 = time.time()
            n_ok = n_err = 0
            tasks = [(row, scores_db[row[0]]["text"], args.denoise) for row in todo]

            def handle_result(idx: int, utt_id: str, record: dict | None, err: str | None, out) -> None:
                nonlocal n_ok, n_err
                if record is not None:
                    out.write(json.dumps(record) + "\n")
                    out.flush()
                    n_ok += 1
                else:
                    n_err += 1
                    print(f"[{idx}] {utt_id} ERROR {err}", flush=True)
                if idx % 25 == 0 or idx == len(todo):
                    elapsed = max(time.time() - t0, 1e-6)
                    rate = idx / elapsed
                    eta = (len(todo) - idx) / max(rate, 1e-6)
                    print(
                        f"[{idx}/{len(todo)}] ok={n_ok} err={n_err} "
                        f"rate={rate:.2f} utt/s eta={eta/60:.1f}m",
                        flush=True,
                    )

            with open(OUT_PATH, "a", encoding="utf-8") as out:
                if args.workers <= 1:
                    _init_worker(scores_db, args.threads)
                    for idx, task in enumerate(tasks, 1):
                        utt_id, record, err = _process_one(task)
                        handle_result(idx, utt_id, record, err, out)
                else:
                    ctx = multiprocessing.get_context("spawn")
                    # Recycle workers periodically: long-running CPU Wav2Vec2
                    # inference accumulates ~10 MB/utterance in C++/allocator heaps.
                    with ctx.Pool(
                        processes=args.workers,
                        initializer=_init_worker,
                        initargs=(scores_db, args.threads),
                        maxtasksperchild=100,
                    ) as pool:
                        for idx, (utt_id, record, err) in enumerate(
                            pool.imap_unordered(_process_one, tasks, chunksize=1), 1
                        ):
                            handle_result(idx, utt_id, record, err, out)

    if not os.path.exists(OUT_PATH):
        print("No extracted features found yet.", flush=True)
        return

    with open(OUT_PATH, encoding="utf-8") as fh:
        all_rows = [json.loads(line) for line in fh if line.strip()]

    report = evaluate_rows(all_rows)
    os.makedirs(os.path.dirname(EVAL_PATH), exist_ok=True)
    with open(EVAL_PATH, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print("\nDP Scorer Evaluation vs. speechocean762 Human Ratings:")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
