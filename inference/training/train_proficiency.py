"""Train the v2 proficiency model: a 0..10 rating regressor.

Input: /training/derived/features.jsonl (build_dataset.py) — SpeechOcean762
learners (expert sentence accuracy) plus native anchors (Piper TTS,
LibriSpeech, SAA; label 10.0), each clip as clean + augmented variants.

  python /training/train_proficiency.py [--epochs 40] [--seeds 42,43,44]

Outputs /training/checkpoints/proficiency.pt (format 2, RatingEnsemble) and
/training/proficiency_eval.json (clean vs augmented metrics, native shares,
length curve, chosen min_phonemes, pass bar).
"""

import argparse
import json
import math
import os
import random
import sys
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import f1_score

sys.path.insert(0, os.environ.get("NATIVE_APP_DIR", "/app"))
from app.accent import (  # noqa: E402
    Features,
    RatingEnsemble,
    RatingNet,
    TokenEncoder,
    accuracy_to_tier,
    collate_encoded,
    scalar_vector,
)

FEATURES = os.environ.get("PROFICIENCY_FEATURES", "/training/derived/features.jsonl")
CKPT = os.environ.get("PROFICIENCY_CKPT", "/training/checkpoints/proficiency.pt")
EVAL_OUT = os.environ.get("PROFICIENCY_EVAL", "/training/proficiency_eval.json")

LEARNER = "speechocean"
NATIVE_SOURCES = ("tts", "librispeech", "saa")
SEEDS = [42, 43, 44]
EPOCHS, PATIENCE, BATCH, LR, WD = 40, 10, 64, 1e-3, 1e-4
HUBER_DELTA = 1.0
CROP_MIN, TOK_DROPOUT = 0.6, 0.05
PASSAGES_PER_SPEAKER = 8
TIERS = ["near-native", "moderate", "strong-accent"]
BUCKETS = [10, 20, 40, 80, 160]
GATE_MAX_MAE, GATE_MIN_NATIVE_SHARE = 1.5, 0.8
FEATURE_KEYS = ("tokens", "mean_dev", "frac_ins", "frac_del", "dp_score",
                "dev_rate", "n_expected", "n_actual")


# --- legacy helpers (v1 tier labels; still used by tests/eval tooling) -------

def accuracy_to_label(acc: float) -> str:
    return accuracy_to_tier(acc)


def combine_utterances(utts: list[dict]) -> dict:
    """v1: merge one speaker's utterances (tokens/mean_dev/human_accuracy)."""
    tokens = [t for u in utts for t in u["tokens"]]
    matched = [sum(1 for t in u["tokens"] if t[:2] in ("M:", "S:")) for u in utts]
    tot = sum(matched)
    mean_acc = float(np.mean([u["human_accuracy"] for u in utts]))
    n = max(len(tokens), 1)
    return {
        "speaker": utts[0]["speaker"], "tokens": tokens,
        "mean_dev": sum(u["mean_dev"] * m for u, m in zip(utts, matched)) / tot if tot else 1.0,
        "frac_ins": sum(t.startswith("I:") for t in tokens) / n,
        "frac_del": sum(t.startswith("D:") for t in tokens) / n,
        "human_accuracy": mean_acc, "label": accuracy_to_label(mean_acc),
    }


# --- data ----------------------------------------------------------------------

def split_rows(rows: list[dict]) -> dict[str, list[dict]]:
    """Group rows by split; refuse speaker leakage across splits."""
    out: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    seen: dict[tuple[str, str], str] = {}
    for r in rows:
        key = (r["source"], r["speaker"])
        if seen.setdefault(key, r["split"]) != r["split"]:
            raise ValueError(f"speaker {key} appears in {seen[key]} and {r['split']}")
        out[r["split"]].append(r)
    return out


def combine_rows(rows: list[dict]) -> dict:
    """Concatenate one speaker's utterances (same variant) into a passage."""
    tokens = [t for r in rows for t in r["tokens"]]
    n_tok = max(len(tokens), 1)
    n_exp = sum(r["n_expected"] for r in rows)
    matched = [sum(1 for t in r["tokens"] if t[:2] in ("M:", "S:")) for r in rows]
    tot = sum(matched)
    n_dev = sum(1 for t in tokens if not t.startswith("M:"))
    return {
        **{k: rows[0][k] for k in ("source", "speaker", "split", "variant")},
        "id": "+".join(r["id"] for r in rows),
        "tokens": tokens,
        "mean_dev": sum(r["mean_dev"] * m for r, m in zip(rows, matched)) / tot if tot else 1.0,
        "frac_ins": sum(t.startswith("I:") for t in tokens) / n_tok,
        "frac_del": sum(t.startswith("D:") for t in tokens) / n_tok,
        "dp_score": sum(r["dp_score"] * r["n_expected"] for r in rows) / max(n_exp, 1),
        "dev_rate": n_dev / max(n_exp, 1),
        "n_expected": n_exp,
        "n_actual": sum(r["n_actual"] for r in rows),
        "label": float(np.mean([r["label"] for r in rows])),
        "passage": True,
    }


def _groups(rows: list[dict]) -> dict[tuple, list[dict]]:
    g: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        g[(r["source"], r["speaker"], r["variant"])].append(r)
    return g


def make_passages(rows: list[dict], rng: random.Random, per_speaker: int) -> list[dict]:
    """Per (source, speaker, variant): the full passage plus `per_speaker`
    random 4–12 utterance passages. Every source gets passages, so passage
    length can never separate natives from learners."""
    out = []
    groups = _groups(rows)
    for key in sorted(groups):
        utts = sorted(groups[key], key=lambda r: r["id"])
        if len(utts) < 2:
            continue
        out.append(combine_rows(utts))
        for _ in range(per_speaker):
            k = rng.randint(min(4, len(utts)), min(12, len(utts)))
            out.append(combine_rows(rng.sample(utts, k)))
    return out


def row_weights(rows: list[dict]) -> list[float]:
    """Learners weigh 1 each; natives share a total equal to the learners',
    split equally between the native sources present."""
    learners = sum(1 for r in rows if r["source"] == LEARNER)
    counts = Counter(r["source"] for r in rows if r["source"] != LEARNER)
    per_src = learners / max(len(counts), 1)
    return [1.0 if r["source"] == LEARNER else per_src / counts[r["source"]] for r in rows]


def _features(r: dict) -> Features:
    return Features(**{k: r[k] for k in FEATURE_KEYS})


# --- model ----------------------------------------------------------------------

def _encode_all(enc: TokenEncoder, rows: list[dict]):
    items = [enc.encode(r["tokens"]) for r in rows]
    scalars = torch.tensor([scalar_vector(_features(r)) for r in rows], dtype=torch.float32)
    return items, scalars


def _augment(item, rng: random.Random):
    t, e, a, d = item
    n = len(t)
    if n > 8:
        w = rng.randint(max(4, int(CROP_MIN * n)), n)
        s = rng.randint(0, n - w)
        t, e, a, d = t[s:s + w], e[s:s + w], a[s:s + w], d[s:s + w]
    keep = torch.tensor([rng.random() > TOK_DROPOUT for _ in range(len(t))])
    if keep.any():
        t, e, a, d = t[keep], e[keep], a[keep], d[keep]
    return t, e, a, d


def predict(members: list[RatingNet], enc_items, scalars, device: str) -> np.ndarray:
    preds = np.zeros(len(enc_items))
    with torch.inference_mode():
        for m in members:
            m.eval().to(device)
            for i in range(0, len(enc_items), 256):
                batch = [x.to(device) for x in collate_encoded(enc_items[i:i + 256])]
                preds[i:i + 256] += m(*batch, scalars[i:i + 256].to(device)).cpu().numpy()
            m.to("cpu")
    return preds / len(members)


def train_member(seed: int, enc: TokenEncoder, train, val_sets, epochs: int, device: str) -> RatingNet:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    items, scalars, labels, weights = train
    model = RatingNet(len(enc.phones)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    best, best_state, bad = math.inf, None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        order = list(range(len(items)))
        rng.shuffle(order)
        for i in range(0, len(order), BATCH):
            idx = order[i:i + BATCH]
            batch = [x.to(device) for x in collate_encoded([_augment(items[j], rng) for j in idx])]
            out = model(*batch, scalars[idx].to(device))
            loss = F.huber_loss(out, labels[idx].to(device), delta=HUBER_DELTA, reduction="none")
            w = weights[idx].to(device)
            loss = (loss * w).sum() / w.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        # Validation: mean of learner MAE and native MAE (both matter equally).
        maes = [float(np.mean(np.abs(predict([model], vi, vs, device) - vy.numpy())))
                for vi, vs, vy in val_sets if len(vi)]
        score = float(np.mean(maes)) if maes else -epoch
        model.to(device)
        if score < best:
            best, bad = score, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
        print(f"  seed {seed} epoch {epoch:3d} val={score:.3f} best={best:.3f}", flush=True)
    model = RatingNet(len(enc.phones))
    model.load_state_dict(best_state)
    return model.eval()


# --- evaluation ------------------------------------------------------------------

def _safe_corr(fn, a, b) -> float:
    if len(a) < 2 or np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    return float(fn(a, b)[0])


def regression_report(pred: np.ndarray, rows: list[dict]) -> dict:
    y = np.array([r["label"] for r in rows], dtype=float)
    dp = np.array([r["dp_score"] for r in rows], dtype=float)
    true_t = [accuracy_to_tier(v) for v in y]
    pred_t = [accuracy_to_tier(round(float(v), 1)) for v in pred]
    return {
        "n": len(rows),
        "pearson": round(_safe_corr(pearsonr, pred, y), 4),
        "spearman": round(_safe_corr(spearmanr, pred, y), 4),
        "mae": round(float(np.mean(np.abs(pred - y))), 4) if len(rows) else 0.0,
        "tier_accuracy": round(float(np.mean([a == b for a, b in zip(true_t, pred_t)])), 4) if rows else 0.0,
        "tier_macro_f1": round(float(f1_score(true_t, pred_t, labels=TIERS, average="macro", zero_division=0)), 4) if rows else 0.0,
        "majority_baseline": round(max(Counter(true_t).values()) / len(true_t), 4) if rows else 0.0,
        "dp_score_pearson": round(_safe_corr(pearsonr, dp, y), 4),
    }


def native_report(pred: np.ndarray) -> dict:
    r = np.round(pred, 1)
    return {"n": int(len(pred)),
            "share_ge_9": round(float(np.mean(r >= 9.0)), 4) if len(pred) else 0.0,
            "mean_rating": round(float(np.mean(pred)), 3) if len(pred) else 0.0}


def _bucket(n: int) -> str:
    return str(max([b for b in BUCKETS if b <= n] or [BUCKETS[0]]))


def choose_min_phonemes(curve: dict) -> int:
    """Smallest bucket edge from which every longer bucket has MAE ≤ 1.5 and
    native ≥9 share ≥ 0.8 (floor 10; the largest edge if none qualifies)."""
    def ok(b):
        c = curve.get(str(b))
        return c is None or (c["mae"] <= GATE_MAX_MAE and c["native_share_ge_9"] >= GATE_MIN_NATIVE_SHARE)

    for i, b in enumerate(BUCKETS):
        if all(ok(x) for x in BUCKETS[i:]):
            return b
    return BUCKETS[-1]


def pass_bar(m: dict) -> dict[str, bool]:
    c, a = m["clean"], m["augmented"]
    utt = c["speechocean_utterances"]["pearson"]
    res = {
        "utterance_pearson_gt_0.55": utt > 0.55,
        "utterance_pearson_gt_dp_score": utt > c["speechocean_utterances"]["dp_score_pearson"],
        "passage_pearson_ge_0.79": c["speechocean_passages"]["pearson"] >= 0.79,
        "augmented_within_0.05": utt - a["speechocean_utterances"]["pearson"] <= 0.05,
    }
    for src, v in c["natives"].items():
        res[f"natives_{src}_ge_9_share_ge_0.85"] = v["share_ge_9"] >= 0.85
    return res


def evaluate(members, enc, test_rows: list[dict], device: str) -> dict:
    out: dict = {}
    curve_rows: dict[str, list] = defaultdict(list)
    for cond, keep in (("clean", lambda v: v == 0), ("augmented", lambda v: v > 0)):
        rows = [r for r in test_rows if keep(r["variant"])]
        learners = [r for r in rows if r["source"] == LEARNER]
        passages = [combine_rows(g) for _, g in sorted(_groups(learners).items())]
        res: dict = {}
        for name, rs in (("speechocean_utterances", learners), ("speechocean_passages", passages)):
            p = predict(members, *_encode_all(enc, rs), device) if rs else np.array([])
            res[name] = regression_report(p, rs)
            if cond == "clean":
                curve_rows["learner"] += list(zip(rs, p))
        p_utt = predict(members, *_encode_all(enc, learners), device) if learners else np.array([])
        sub9 = [pv for r, pv in zip(learners, p_utt) if r["label"] < 9.0]
        res["learner_false_near_native"] = round(float(np.mean(np.round(sub9, 1) >= 9.0)), 4) if sub9 else 0.0
        res["natives"] = {}
        for src in NATIVE_SOURCES:
            rs = [r for r in rows if r["source"] == src]
            p = predict(members, *_encode_all(enc, rs), device) if rs else np.array([])
            res["natives"][src] = native_report(p)
            if cond == "clean":
                curve_rows["native"] += list(zip(rs, p))
        out[cond] = res

    curve = {}
    for b in BUCKETS:
        lr = [(r, p) for r, p in curve_rows["learner"] if _bucket(r["n_expected"]) == str(b)]
        nr = [p for r, p in curve_rows["native"] if _bucket(r["n_expected"]) == str(b)]
        if not lr and not nr:
            continue
        curve[str(b)] = {
            "n_learner": len(lr), "n_native": len(nr),
            "mae": round(float(np.mean([abs(p - r["label"]) for r, p in lr])), 4) if lr else 0.0,
            "native_share_ge_9": round(float(np.mean(np.round(nr, 1) >= 9.0)), 4) if nr else 1.0,
        }
    out["length_curve"] = curve
    out["min_phonemes"] = choose_min_phonemes(curve)
    out["pass_bar"] = pass_bar(out)
    return out


# --- entry point ------------------------------------------------------------------

def _load(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def run(features_path: str = FEATURES, ckpt_path: str = CKPT, eval_path: str = EVAL_OUT,
        epochs: int = EPOCHS, seeds: list[int] = SEEDS, device: str | None = None) -> dict:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    rng = random.Random(42)
    splits = split_rows(_load(features_path))
    train_rows = splits["train"] + make_passages(splits["train"], rng, PASSAGES_PER_SPEAKER)
    print(f"train samples={len(train_rows)} val={len(splits['val'])} test={len(splits['test'])} "
          f"device={device}", flush=True)
    print("train by source:", dict(Counter(r["source"] for r in train_rows)), flush=True)

    enc = TokenEncoder.build([r["tokens"] for r in train_rows], min_freq=2)
    items, scalars = _encode_all(enc, train_rows)
    train = (items, scalars,
             torch.tensor([r["label"] for r in train_rows], dtype=torch.float32),
             torch.tensor(row_weights(train_rows), dtype=torch.float32))
    val_sets = []
    for pick in (lambda r: r["source"] == LEARNER, lambda r: r["source"] != LEARNER):
        vr = [r for r in splits["val"] if pick(r)]
        vi, vs = _encode_all(enc, vr) if vr else ([], torch.zeros((0, 7)))
        val_sets.append((vi, vs, torch.tensor([r["label"] for r in vr], dtype=torch.float32)))

    members = [train_member(s, enc, train, val_sets, epochs, device) for s in seeds]
    metrics = evaluate(members, enc, splits["test"], device)
    ens = RatingEnsemble(enc, members, min_phonemes=metrics["min_phonemes"])
    os.makedirs(os.path.dirname(ckpt_path) or ".", exist_ok=True)
    ens.save(ckpt_path, eval_metrics=metrics)
    with open(eval_path, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    print(json.dumps(metrics, indent=2), flush=True)
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    args = ap.parse_args()
    run(epochs=args.epochs, seeds=[int(s) for s in args.seeds.split(",")])


if __name__ == "__main__":
    main()
