"""Build the proficiency-model dataset: clips -> (clean + augmented) audio ->
wav2vec2 transcript (cached) -> features.

  python /training/build_dataset.py [--sources speechocean,tts,librispeech,saa]
                                    [--limit N] [--workers 4] [--features-only]

Stage 1 (expensive, GPU): every clip's clean audio plus AUG_COPIES augmented
copies is transcribed with the app's own `transcribe_pcm16` using the
runtime DENOISE default, and appended to transcripts.jsonl. Resumable.
Stage 2 (cheap, CPU): features.jsonl is rebuilt from cached transcripts with
the same `accent.extract_features` the live endpoint uses, so feature code
can change without re-transcribing.
"""

import argparse
import json
import os
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from typing import Callable, Iterable

sys.path.insert(0, "/app")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from augment import AUG_COPIES, augment_pcm16  # noqa: E402

DERIVED = os.environ.get("DERIVED_DIR", "/training/derived")
TRANSCRIPTS = os.path.join(DERIVED, "transcripts.jsonl")
FEATURES = os.path.join(DERIVED, "features.jsonl")
ALL_SOURCES = ("speechocean", "tts", "librispeech", "saa")


def variant_seed(clip_id: str, variant: int) -> int:
    return zlib.crc32(f"{clip_id}#{variant}".encode("utf-8"))


def _done_keys(path: str) -> set[tuple[str, int]]:
    if not os.path.exists(path):
        return set()
    with open(path, encoding="utf-8") as fh:
        return {(r["id"], r["variant"]) for r in (json.loads(l) for l in fh if l.strip())}


def build_transcripts(
    clips: Iterable,
    out_path: str,
    transcribe_fn: Callable[[bytes], str],
    augment_fn: Callable[[bytes, int], bytes] = augment_pcm16,
    copies: int = AUG_COPIES,
    workers: int = 1,
    log: Callable[[str], None] = lambda s: print(s, flush=True),
) -> tuple[int, int]:
    """Transcribe clean + `copies` augmented variants of every clip not yet in
    out_path. Returns (new rows written, clips that failed)."""
    done = _done_keys(out_path)
    todo = [c for c in clips if any((c.id, v) not in done for v in range(copies + 1))]

    def work(clip):
        try:
            pcm = clip.load_pcm16()
            out = []
            for v in range(copies + 1):
                if (clip.id, v) in done:
                    continue
                audio = pcm if v == 0 else augment_fn(pcm, variant_seed(clip.id, v))
                out.append((v, transcribe_fn(audio)))
            return clip, out, None
        except Exception as exc:  # corrupt audio, ffmpeg failure, ...
            return clip, [], repr(exc)[:200]

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    n_new = n_err = 0
    t0 = time.time()
    with open(out_path, "a", encoding="utf-8") as fh, ThreadPoolExecutor(max(workers, 1)) as pool:
        for i, (clip, out, err) in enumerate(pool.map(work, todo), 1):
            if err:
                n_err += 1
                log(f"[{i}/{len(todo)}] {clip.id} ERROR {err}")
            for v, ipa in out:
                fh.write(json.dumps({
                    "id": clip.id, "variant": v, "source": clip.source,
                    "speaker": clip.speaker, "split": clip.split, "text": clip.text,
                    "label": clip.label, "actual_ipa": ipa,
                }, ensure_ascii=False) + "\n")
                n_new += 1
            fh.flush()
            if i % 50 == 0 or i == len(todo):
                rate = i / max(time.time() - t0, 1e-6)
                log(f"[{i}/{len(todo)}] rows+={n_new} err={n_err} "
                    f"{rate:.2f} clips/s eta={(len(todo) - i) / max(rate, 1e-6) / 60:.1f}m")
    return n_new, n_err


def _feature_line(line: str) -> str | None:
    from app import accent

    if not line.strip():
        return None
    row = json.loads(line)
    try:
        f = accent.extract_features(row["text"], row["actual_ipa"])
    except ValueError:
        return None
    return json.dumps({**row, **asdict(f)}, ensure_ascii=False) + "\n"


def build_features(transcripts_path: str, features_path: str, processes: int = 1) -> int:
    """Recompute features.jsonl from cached transcripts (order preserved). Returns rows written."""
    n = 0
    tmp = features_path + ".part"
    with open(transcripts_path, encoding="utf-8") as src, open(tmp, "w", encoding="utf-8") as dst:
        if processes <= 1:
            results = map(_feature_line, src)
            pool = None
        else:
            import multiprocessing as mp

            pool = mp.get_context("fork").Pool(processes, maxtasksperchild=64)
            results = pool.imap(_feature_line, src, chunksize=8)
        try:
            for out in results:
                if out is not None:
                    dst.write(out)
                    n += 1
        finally:
            if pool is not None:
                pool.close()
                pool.join()
    os.replace(tmp, features_path)
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default=",".join(ALL_SOURCES))
    ap.add_argument("--limit", type=int, default=0, help="max clips per run (0 = all)")
    ap.add_argument("--workers", type=int, default=4, help="threads (denoise runs in parallel; GPU is serialized)")
    ap.add_argument("--features-only", action="store_true")
    args = ap.parse_args()

    if not args.features_only:
        import sources as src
        from app import transcribe

        transcribe.load_model()
        clips = list(src.iter_clips(set(args.sources.split(","))))
        if args.limit:
            clips = clips[: args.limit]
        print(f"clips: {len(clips)} (+{AUG_COPIES} augmented each)", flush=True)
        n_new, n_err = build_transcripts(clips, TRANSCRIPTS, transcribe.transcribe_pcm16, workers=args.workers)
        print(f"transcripts: +{n_new} rows, {n_err} failed clips", flush=True)
    n = build_features(TRANSCRIPTS, FEATURES, processes=int(os.environ.get("FEATURE_PROCS", "4")))
    print(f"features: {n} rows -> {FEATURES}", flush=True)


if __name__ == "__main__":
    main()
