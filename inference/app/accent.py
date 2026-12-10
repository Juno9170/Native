"""Accent classification from phoneme-deviation sequences.

The classifier consumes the same material the scorer produces: the DP
alignment between expected IPA (espeak, from the user's text) and actual
IPA (wav2vec2, from their speech), rendered as a deviation-token sequence:

  M:<p>     matched phoneme
  S:<e>><a> substitution (expected e, heard a)
  D:<p>     deleted expected phoneme
  I:<p>     inserted spoken phoneme

This is deliberately text-independent: the model learns systematic
deviation PATTERNS (e.g. S:θ>s, D:h, I:ə), not the passage, so it
transfers to arbitrary user-typed text.

Scope: every rated learner in the training data (speechocean762) is a
Mandarin speaker, so the app does NOT identify which accent is heard. It
predicts a 0..10 SpeechOcean-scale rating (natives anchored at 10) with a
small ensemble (RatingEnsemble) trained by
inference/training/train_proficiency.py; tier and strength derive from that
rating. Only the REACHED part of the passage counts (extract_features), so
stopping early is not an accent. Without a format-2 checkpoint the model is
unavailable and the endpoints report 503.
"""

import math
import os
import threading
from dataclasses import dataclass

import torch
import torch.nn as nn

PROFICIENCY_CHECKPOINT_PATH = os.environ.get(
    "PROFICIENCY_CHECKPOINT", "/training/checkpoints/proficiency.pt"
)

PAD, UNK = 0, 1
MAX_LEN = 512


def compute_deviation_features(
    pairs: list[tuple[int | None, int | None]],
    expected: list[str],
    actual: list[str],
    alts: dict[int, list[str]],
    positional_cost,
) -> tuple[list[str], float, float, float]:
    """Convert DP alignment pairs into deviation tokens (M:/S:/D:/I:) and
    global summary stats (mean_dev, frac_ins, frac_del)."""
    tokens: list[str] = []
    costs: list[float] = []
    n_ins = n_del = 0
    for e, a in pairs:
        if e is not None and a is not None:
            c = positional_cost(e, expected, alts, actual[a])
            costs.append(c)
            if c == 0.0:
                tokens.append(f"M:{expected[e]}")
            else:
                tokens.append(f"S:{expected[e]}>{actual[a]}")
        elif e is not None:
            n_del += 1
            tokens.append(f"D:{expected[e]}")
        else:
            n_ins += 1
            tokens.append(f"I:{actual[a]}")
    n = max(len(pairs), 1)
    mean_dev = sum(costs) / len(costs) if costs else 1.0
    return tokens, mean_dev, n_ins / n, n_del / n


@dataclass
class Features:
    """Everything the proficiency model sees, computed identically at train
    time (training/build_dataset.py) and at runtime (/classify-accent)."""

    tokens: list[str]  # M/S/D/I over the REACHED region only
    mean_dev: float
    frac_ins: float
    frac_del: float
    dp_score: float  # scoring.score(text, actual_ipa)["score"]
    dev_rate: float  # (#S+#D+#I) / max(#expected tokens in reached region, 1)
    n_expected: int  # expected tokens in the reached region
    n_actual: int


def extract_features(text: str, actual_ipa: str) -> Features:
    """Deviation features for `actual_ipa` read against `text`. Text after
    the reader's frontier is ignored (stopping early is not an accent).
    Raises ValueError when the text has no scoreable words."""
    from . import scoring  # local: scoring imports nothing from here

    pairs, expected, actual, alts, last_tok = scoring.reached_region(text, actual_ipa)

    # Insertions before the first or after the last expected phoneme are
    # breaths, clicks or "uh"s around the reading, not pronunciation. Native
    # training clips have clean edges, so leaving them in taught the model
    # that one stray sound means "learner" (a perfect read + one edge sound
    # dropped 9.8 -> 8.9). Drop them and re-align the trimmed transcript.
    anchored = [a for e, a in pairs if e is not None and a is not None]
    if anchored and (min(anchored) > 0 or max(anchored) < len(actual) - 1):
        return extract_features(text, " ".join(actual[min(anchored):max(anchored) + 1]))

    tokens, mean_dev, frac_ins, frac_del = compute_deviation_features(
        pairs, expected, actual, alts, scoring._positional_cost
    )
    n_expected = last_tok + 1
    n_dev = sum(1 for t in tokens if not t.startswith("M:"))
    return Features(
        tokens=tokens,
        mean_dev=mean_dev,
        frac_ins=frac_ins,
        frac_del=frac_del,
        dp_score=scoring.score(text, actual_ipa)["score"],
        dev_rate=n_dev / max(n_expected, 1),
        n_expected=n_expected,
        n_actual=len(actual),
    )


_PROFICIENCY_TO_STRENGTH = {
    "near-native": ("mild", 0.0),
    "moderate": ("moderate", 0.5),
    "strong-accent": ("strong", 1.0),
}

def accuracy_to_tier(acc: float) -> str:
    """Same thresholds as train_proficiency.accuracy_to_label."""
    if acc >= 9.0:
        return "near-native"
    if acc >= 7.0:
        return "moderate"
    return "strong-accent"


_RATING_MAX = 10.0  # native target
_RATING_MIN = 5.0  # "strong accent" saturates here


def rating_to_strength(rating: float) -> float:
    """Accent strength 0..1 as the inverse of the 0..10 rating:
    10 -> 0.0 (native), 5 or below -> 1.0 (strong). Monotone in the rating,
    so it always agrees with the tier."""
    s = (_RATING_MAX - rating) / (_RATING_MAX - _RATING_MIN)
    return round(min(max(s, 0.0), 1.0), 3)


def rating_response(rating: float) -> dict:
    """User-facing result from a 0..10 rating. Tier, strength level and
    strength score all derive from the DISPLAYED (rounded) rating."""
    r = round(float(rating), 1)
    tier = accuracy_to_tier(r)
    return {
        "rating": {"score": r, "outOf": 10, "tier": tier},
        "strength": {"level": _PROFICIENCY_TO_STRENGTH[tier][0], "score": rating_to_strength(r)},
    }


# --- v2: factorised-token rating regressor ---------------------------------

N_SCALARS = 7  # see scalar_vector
_TYPE_IDS = {"S": 0, "D": 1, "I": 2}
NONE_PHONE = 2  # phone id for "no phone" (D has no actual, I has no expected)


def parse_token(tok: str) -> tuple[int, str, str]:
    """'S:e>a' -> (0, e, a); 'D:e' -> (1, e, ''); 'I:a' -> (2, '', a)."""
    kind, _, body = tok.partition(":")
    if kind == "S":
        e, _, a = body.partition(">")
        return 0, e, a
    if kind == "D":
        return 1, body, ""
    return 2, "", body


def scalar_vector(f: "Features") -> list[float]:
    """[mean_dev, frac_ins, frac_del, frac_sub, dp_score, dev_rate, log1p(n_expected)]."""
    n = max(len(f.tokens), 1)
    frac_sub = sum(1 for t in f.tokens if t.startswith("S:")) / n
    return [f.mean_dev, f.frac_ins, f.frac_del, frac_sub, f.dp_score, f.dev_rate,
            math.log1p(f.n_expected)]


class TokenEncoder:
    """Deviation tokens -> (type, expected phone, actual phone, distance).
    Type ids are shifted by one so 0 is padding."""

    def __init__(self, phones: dict[str, int]):
        self.phones = phones

    @classmethod
    def build(cls, token_lists, min_freq: int = 2) -> "TokenEncoder":
        from collections import Counter

        freq: Counter = Counter()
        for toks in token_lists:
            for t in toks:
                if t.startswith("M:"):
                    continue
                _, e, a = parse_token(t)
                freq.update(p for p in (e, a) if p)
        phones = {"<pad>": PAD, "<unk>": UNK, "<none>": NONE_PHONE}
        for p, c in sorted(freq.items(), key=lambda kv: (-kv[1], kv[0])):
            if c >= min_freq:
                phones[p] = len(phones)
        return cls(phones)

    def _pid(self, p: str) -> int:
        return NONE_PHONE if not p else self.phones.get(p, UNK)

    def encode(self, tokens: list[str]):
        from . import scoring

        rows = [parse_token(t) for t in tokens if not t.startswith("M:")][:MAX_LEN]
        if not rows:
            z = torch.zeros(1, dtype=torch.long)
            return z, z.clone(), z.clone(), torch.zeros(1)
        type_ids = torch.tensor([k + 1 for k, _, _ in rows], dtype=torch.long)
        exp_ids = torch.tensor([self._pid(e) for _, e, _ in rows], dtype=torch.long)
        act_ids = torch.tensor([self._pid(a) for _, _, a in rows], dtype=torch.long)
        dist = torch.tensor(
            [scoring._subst_cost(e, a) if k == 0 else 1.0 for k, e, a in rows],
            dtype=torch.float32,
        )
        return type_ids, exp_ids, act_ids, dist


def collate_encoded(items):
    """List of TokenEncoder.encode outputs -> right-padded batch tensors."""
    n = max(len(it[0]) for it in items)
    out = [torch.zeros((len(items), n), dtype=torch.long) for _ in range(3)]
    dist = torch.zeros((len(items), n))
    for i, (t, e, a, d) in enumerate(items):
        out[0][i, : len(t)] = t
        out[1][i, : len(e)] = e
        out[2][i, : len(a)] = a
        dist[i, : len(d)] = d
    return out[0], out[1], out[2], dist


class RatingNet(nn.Module):
    """Factorised token embedding (type + expected + actual + distance) ->
    2-layer transformer -> attention pooling -> [pooled, scalars] -> 0..10."""

    def __init__(self, n_phones: int, n_scalars: int = N_SCALARS, d_model: int = 128,
                 nhead: int = 4, num_layers: int = 2, dim_ff: int = 256, dropout: float = 0.2):
        super().__init__()
        self.type_emb = nn.Embedding(4, d_model, padding_idx=PAD)
        self.exp_emb = nn.Embedding(n_phones, d_model, padding_idx=PAD)
        self.act_emb = nn.Embedding(n_phones, d_model, padding_idx=PAD)
        self.dist_proj = nn.Linear(1, d_model)
        self.pos = nn.Embedding(MAX_LEN, d_model)
        layer = nn.TransformerEncoderLayer(d_model, nhead, dim_ff, dropout,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
        self.attn = nn.Linear(d_model, 1)
        self.scalar_norm = nn.LayerNorm(n_scalars)
        self.head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(d_model + n_scalars, d_model), nn.GELU(),
            nn.Linear(d_model, 1),
        )

    def forward(self, type_ids, exp_ids, act_ids, dist, scalars) -> torch.Tensor:
        mask = type_ids == PAD  # True = padding
        no_tok = mask.all(dim=1)
        safe = mask.clone()
        safe[no_tok, 0] = False  # avoid all-masked rows (NaN); zeroed below
        pos = torch.arange(type_ids.size(1), device=type_ids.device).clamp(max=MAX_LEN - 1)
        x = (self.type_emb(type_ids) + self.exp_emb(exp_ids) + self.act_emb(act_ids)
             + self.dist_proj(dist.unsqueeze(-1)) + self.pos(pos))
        x = self.encoder(x, src_key_padding_mask=safe)
        w = self.attn(x).squeeze(-1).masked_fill(safe, float("-inf"))
        pooled = (torch.softmax(w, dim=1).unsqueeze(-1) * x).sum(dim=1)
        pooled = pooled.masked_fill(no_tok.unsqueeze(-1), 0.0)
        h = torch.cat([pooled, self.scalar_norm(scalars)], dim=1)
        return 10.0 * torch.sigmoid(self.head(h).squeeze(-1))


class RatingEnsemble:
    """Mean of several RatingNets sharing one TokenEncoder."""

    FORMAT = 2

    def __init__(self, encoder: TokenEncoder, members: list[RatingNet], min_phonemes: int,
                 config: dict | None = None):
        self.encoder = encoder
        self.members = members
        self.min_phonemes = min_phonemes
        self.config = config or {}

    @torch.inference_mode()
    def predict(self, f: "Features") -> float:
        batch = collate_encoded([self.encoder.encode(f.tokens)])
        sc = torch.tensor([scalar_vector(f)], dtype=torch.float32)
        return float(sum(float(m(*batch, sc)[0]) for m in self.members) / len(self.members))

    def save(self, path: str, eval_metrics: dict | None = None) -> None:
        torch.save({
            "format": self.FORMAT,
            "phones": self.encoder.phones,
            "config": self.config,
            "members": [m.state_dict() for m in self.members],
            "min_phonemes": self.min_phonemes,
            "eval_metrics": eval_metrics or {},
        }, path)

    @classmethod
    def load(cls, path: str) -> "RatingEnsemble":
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if ckpt.get("format") != cls.FORMAT:
            raise ValueError(f"{path}: not a format-{cls.FORMAT} proficiency checkpoint")
        enc = TokenEncoder(ckpt["phones"])
        members = []
        for sd in ckpt["members"]:
            m = RatingNet(len(enc.phones), **ckpt["config"])
            m.load_state_dict(sd)
            members.append(m.eval())
        return cls(enc, members, ckpt["min_phonemes"], ckpt["config"])


_lock = threading.Lock()
_proficiency_classifier: "RatingEnsemble | None" = None


def get_proficiency_classifier() -> "RatingEnsemble | None":
    """Lazy-load the v2 proficiency checkpoint; None when it is missing or not
    format 2 (the endpoints then report 503 and the app hides the card)."""
    global _proficiency_classifier
    with _lock:
        if _proficiency_classifier is None and os.path.exists(PROFICIENCY_CHECKPOINT_PATH):
            try:
                _proficiency_classifier = RatingEnsemble.load(PROFICIENCY_CHECKPOINT_PATH)
            except ValueError as exc:
                print(f"proficiency model unavailable: {exc}", flush=True)
    return _proficiency_classifier
