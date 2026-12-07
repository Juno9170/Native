"""Train the supervised nativeness / proficiency Transformer on speechocean762.

Consumes /training/speechocean_features.jsonl (produced by eval_speechocean.py),
strictly preserving speechocean762's disjoint train/test speaker split.

Labels (from 5-expert human accuracy in 0..10):
  - near-native   (accuracy >= 9.0)
  - moderate      (7.0 <= accuracy < 9.0)
  - strong-accent (accuracy < 7.0)

Trains AccentNet over S:/D:/I: deviation tokens + [mean_dev, frac_ins, frac_del,
frac_sub] with speaker-level train/val split, class-weighted cross-entropy +
label smoothing, cosine LR schedule, and early stopping on validation macro-F1.
Evaluates on both held-out test utterances and speaker-concatenated test
passages, and saves /training/checkpoints/proficiency.pt.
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
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.environ.get("NATIVE_APP_DIR", "/app"))
from app.accent import (  # noqa: E402
    AccentNet,
    PAD,
    deviation_only,
    encode,
    scalar_features,
)

FEATURES_PATH = os.environ.get(
    "SPEECHOCEAN_FEATURES", "/training/speechocean_features.jsonl"
)
OUT_DIR = os.environ.get("PROFICIENCY_OUT_DIR", "/training/checkpoints")
EVAL_OUT = os.environ.get("PROFICIENCY_EVAL", "/training/proficiency_eval.json")

SEED = 42
VOCAB_MIN_FREQ = 2
VOCAB_MAX = 3000

EPOCHS = 120
BATCH = 32
LR = 1e-3
LABEL_SMOOTHING = 0.05
PATIENCE = 15
CROP_MIN = 0.6
TOK_DROPOUT = 0.05

LABELS = ["near-native", "moderate", "strong-accent"]


def accuracy_to_label(acc: float) -> str:
    if acc >= 9.0:
        return "near-native"
    if acc >= 7.0:
        return "moderate"
    return "strong-accent"


def combine_utterances(utts: list[dict]) -> dict:
    """Merge multiple utterances from one speaker into a passage-length sample."""
    tokens: list[str] = []
    weighted_dev = 0.0
    total_matched = 0
    for u in utts:
        tokens.extend(u["tokens"])
        matched = sum(
            1 for t in u["tokens"] if t.startswith("M:") or t.startswith("S:")
        )
        weighted_dev += u["mean_dev"] * matched
        total_matched += matched
    n = max(len(tokens), 1)
    n_ins = sum(1 for t in tokens if t.startswith("I:"))
    n_del = sum(1 for t in tokens if t.startswith("D:"))
    mean_dev = weighted_dev / total_matched if total_matched else 1.0
    mean_acc = float(np.mean([u["human_accuracy"] for u in utts]))
    return {
        "speaker": utts[0]["speaker"],
        "tokens": tokens,
        "mean_dev": mean_dev,
        "frac_ins": n_ins / n,
        "frac_del": n_del / n,
        "human_accuracy": mean_acc,
        "label": accuracy_to_label(mean_acc),
    }


def make_speaker_chunks(
    rows: list[dict], rng: random.Random, chunks_per_speaker: int = 8
) -> list[dict]:
    """Create multi-utterance passage samples within each speaker (no leakage)."""
    by_spk: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_spk[r["speaker"]].append(r)

    out: list[dict] = []
    for spk in sorted(by_spk):
        utts = by_spk[spk]
        if len(utts) < 2:
            continue
        # Always include the full speaker passage once.
        out.append(combine_utterances(utts))
        for _ in range(chunks_per_speaker):
            k = rng.randint(min(4, len(utts)), min(12, len(utts)))
            out.append(combine_utterances(rng.sample(utts, k)))
    return out


def build_vocab(rows: list[dict]) -> dict[str, int]:
    freq = Counter(t for r in rows for t in deviation_only(r["tokens"]))
    vocab = {"<pad>": PAD, "<unk>": 1}
    for tok, c in freq.most_common(VOCAB_MAX):
        if c >= VOCAB_MIN_FREQ:
            vocab[tok] = len(vocab)
    return vocab


def augment(ids: list[int], rng: random.Random) -> list[int]:
    n = len(ids)
    if n > 8:
        w = rng.randint(max(4, int(CROP_MIN * n)), n)
        start = rng.randint(0, n - w)
        ids = ids[start : start + w]
    return [t for t in ids if rng.random() > TOK_DROPOUT] or [PAD]


def collate(batch_ids, batch_scalars):
    n = max(len(b) for b in batch_ids)
    out = torch.full((len(batch_ids), n), PAD, dtype=torch.long)
    for i, b in enumerate(batch_ids):
        out[i, : len(b)] = torch.tensor(b, dtype=torch.long)
    return out, torch.tensor(batch_scalars, dtype=torch.float32)


def run_epoch(model, data, scalars, y, rng, opt=None, class_w=None):
    train = opt is not None
    model.train() if train else model.eval()
    order = list(range(len(data)))
    rng.shuffle(order)
    total_loss, preds, gold = 0.0, [], []
    for i in range(0, len(order), BATCH):
        idx = order[i : i + BATCH]
        ids = [augment(data[j], rng) if train else data[j] for j in idx]
        x, sc = collate(ids, [scalars[j] for j in idx])
        yb = torch.tensor([y[j] for j in idx], dtype=torch.long)
        with torch.set_grad_enabled(train):
            logits = model(x, sc)
            loss = nn.functional.cross_entropy(
                logits, yb, weight=class_w, label_smoothing=LABEL_SMOOTHING
            )
            if train:
                opt.zero_grad()
                loss.backward()
                opt.step()
        total_loss += float(loss) * len(idx)
        preds.extend(logits.argmax(-1).tolist())
        gold.extend(yb.tolist())
    return total_loss / max(len(data), 1), preds, gold


@torch.no_grad()
def predict_probs(model, data, scalars) -> np.ndarray:
    model.eval()
    outs = []
    for i in range(0, len(data), BATCH):
        x, sc = collate(data[i : i + BATCH], scalars[i : i + BATCH])
        outs.append(torch.softmax(model(x, sc), dim=-1).cpu().numpy())
    return np.concatenate(outs, axis=0)


def evaluate_split(name: str, model, rows: list[dict], vocab: dict[str, int]) -> dict:
    if not rows:
        return {}
    data = [encode(r["tokens"], vocab) for r in rows]
    scalars = [
        scalar_features(r["tokens"], r["mean_dev"], r["frac_ins"], r["frac_del"])
        for r in rows
    ]
    y_true = np.array([LABELS.index(r["label"]) for r in rows], dtype=np.int64)
    probs = predict_probs(model, data, scalars)
    y_pred = probs.argmax(axis=-1)

    acc = float(np.mean(y_true == y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    # Multi-class Brier score: mean squared error of probability vector vs one-hot.
    one_hot = np.eye(len(LABELS), dtype=np.float64)[y_true]
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))

    # Expected nativeness score in [4.0, 9.5] correlated against human accuracy.
    tier_centers = np.array([9.5, 7.8, 5.0], dtype=np.float64)
    pred_score = probs @ tier_centers
    hum_acc = np.array([r["human_accuracy"] for r in rows], dtype=np.float64)
    pearson = (
        float(np.corrcoef(pred_score, hum_acc)[0, 1])
        if len(rows) > 1 and np.std(pred_score) > 0 and np.std(hum_acc) > 0
        else 0.0
    )

    print(f"\n=== {name} (n={len(rows)}) ===")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=list(range(len(LABELS))),
            target_names=LABELS,
            digits=3,
            zero_division=0,
        )
    )
    print(
        f"accuracy={acc:.3f} macroF1={macro_f1:.3f} brier={brier:.4f} "
        f"expected_score_pearson={pearson:.4f}"
    )
    return {
        "n": int(len(rows)),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "brier_score": round(brier, 4),
        "expected_score_pearson": round(pearson, 4),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=list(range(len(LABELS)))
        ).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-grouped", action="store_true", help="Skip speaker-grouped training passages")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()

    torch.manual_seed(SEED)
    rng = random.Random(SEED)

    with open(FEATURES_PATH, encoding="utf-8") as fh:
        raw_rows = [json.loads(line) for line in fh if line.strip()]
    for r in raw_rows:
        r["label"] = accuracy_to_label(r["human_accuracy"])

    train_all = [r for r in raw_rows if r["split"] == "train"]
    test_utts = [r for r in raw_rows if r["split"] == "test"]
    assert train_all and test_utts, "Need both train and test splits extracted"

    # Speaker-level stratified split of train speakers -> train / val (zero speaker leakage).
    spk_accs: dict[str, list[float]] = defaultdict(list)
    for r in train_all:
        spk_accs[r["speaker"]].append(r["human_accuracy"])
    speakers = sorted(spk_accs)
    spk_labels = [accuracy_to_label(float(np.mean(spk_accs[s]))) for s in speakers]
    # Fall back to unstratified if a speaker-mean tier has <2 speakers.
    strat = spk_labels if min(Counter(spk_labels).values()) >= 2 else None
    tr_spks, va_spks = train_test_split(
        speakers, test_size=0.15, random_state=SEED, stratify=strat
    )
    tr_spk_set, va_spk_set = set(tr_spks), set(va_spks)

    tr_utts = [r for r in train_all if r["speaker"] in tr_spk_set]
    va_utts = [r for r in train_all if r["speaker"] in va_spk_set]

    tr_rows = list(tr_utts)
    if not args.no_grouped:
        tr_rows.extend(make_speaker_chunks(tr_utts, rng, chunks_per_speaker=8))

    vocab = build_vocab(tr_rows)
    print(
        f"train_samples={len(tr_rows)} (utts={len(tr_utts)}), "
        f"val_utts={len(va_utts)}, test_utts={len(test_utts)}, vocab={len(vocab)}"
    )
    print("train class counts:", dict(Counter(r["label"] for r in tr_rows)))

    def encode_rows(rows):
        d = [encode(r["tokens"], vocab) for r in rows]
        sc = [
            scalar_features(r["tokens"], r["mean_dev"], r["frac_ins"], r["frac_del"])
            for r in rows
        ]
        y = [LABELS.index(r["label"]) for r in rows]
        return d, sc, y

    d_tr, sc_tr, y_tr = encode_rows(tr_rows)
    d_va, sc_va, y_va = encode_rows(va_utts)

    freq = Counter(y_tr)
    w = torch.tensor(
        [1.0 / math.sqrt(max(freq[c], 1)) for c in range(len(LABELS))],
        dtype=torch.float32,
    )
    w = w / w.mean()

    model = AccentNet(len(vocab), len(LABELS))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_f1, best_state, best_epoch, bad = -1.0, None, 0, 0
    for epoch in range(1, args.epochs + 1):
        loss, _, _ = run_epoch(model, d_tr, sc_tr, y_tr, rng, opt=opt, class_w=w)
        sched.step()
        _, preds, gold = run_epoch(model, d_va, sc_va, y_va, rng)
        f1 = float(f1_score(gold, preds, average="macro", zero_division=0))
        acc = float(np.mean(np.array(gold) == np.array(preds)))
        if epoch % 5 == 0 or epoch < 10:
            print(
                f"epoch {epoch:3d} loss={loss:.4f} val_acc={acc:.3f} val_macroF1={f1:.3f}",
                flush=True,
            )
        if f1 > best_f1:
            best_f1, best_epoch = f1, epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= PATIENCE:
                print(f"early stop (best val_macroF1={best_f1:.3f} @ epoch {best_epoch})")
                break

    model.load_state_dict(best_state)

    # Evaluate on held-out test utterances and speaker-concatenated test passages.
    test_by_spk: dict[str, list[dict]] = defaultdict(list)
    for r in test_utts:
        test_by_spk[r["speaker"]].append(r)
    test_passages = [
        combine_utterances(test_by_spk[spk]) for spk in sorted(test_by_spk)
    ]

    metrics = {
        "labels": LABELS,
        "best_epoch": best_epoch,
        "val_macro_f1": round(best_f1, 4),
        "test_utterances": evaluate_split("Test Utterances", model, test_utts, vocab),
        "test_speaker_passages": evaluate_split(
            "Test Speaker Passages", model, test_passages, vocab
        ),
    }

    os.makedirs(OUT_DIR, exist_ok=True)
    ckpt_path = os.path.join(OUT_DIR, "proficiency.pt")
    torch.save(
        {
            "state_dict": best_state,
            "vocab": vocab,
            "labels": LABELS,
            "config": {},
            "eval_metrics": metrics,
        },
        ckpt_path,
    )
    with open(EVAL_OUT, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    print(f"\nsaved {ckpt_path} and {EVAL_OUT}")


if __name__ == "__main__":
    main()
