# Native: Implementation and Training Notes

This document describes the current implementation, the training pipelines and
artifacts in the repository, and the major model-related changes recorded in
Git history. It reflects the code and checkpoints currently in this checkout.

## What the application does

Native is a browser-based English pronunciation practice tool. A user enters an
English passage (up to 200 words), reads it aloud, and receives an overall
pronunciation score, per-word scores, an IPA comparison, and an optional
Mandarin-accent strength estimate.

The application has three services:

1. **Frontend (`frontend/`)** — React and Vite provide the passage editor,
   microphone capture, live reading progress, and results view. Audio is
   captured with `getUserMedia` and an AudioWorklet, resampled to mono 16 kHz,
   converted to signed 16-bit PCM, and streamed over a WebSocket. The UI shows
   the Mandarin-accent strength level and a 0–100% strength meter.
2. **Backend (`backend/`)** — a Go WebSocket server accepts the passage and
   audio, requests interim transcriptions to move the live reading indicator,
   then requests a full transcription and score when recording ends. Accent
   strength estimation is best-effort: a failure does not prevent
   pronunciation results. The backend does not persist the audio.
3. **Inference (`inference/`)** — a Python/FastAPI service transcribes audio,
   aligns phonemes, scores pronunciation, and runs the optional accent-strength model.
   The configured recognizer is
   `facebook/wav2vec2-lv-60-espeak-cv-ft`; it outputs IPA-like phones. The model
   can run on CPU or CUDA. Audio may be denoised before transcription.

The main data path is:

```text
Browser audio → PCM16 WebSocket → Go backend → Python inference
    → wav2vec2 IPA → phoneme alignment / scoring / optional classification
    → final result to browser
```

The detailed wire format and endpoint contracts are in [`PROTOCOL.md`](PROTOCOL.md).

## Pronunciation scoring

The expected pronunciation is generated from the passage with espeak-ng's
`en-us` voice (General American). The actual pronunciation comes from the
wav2vec2 transcription. Both are normalized, then aligned at the phoneme level
using PanPhon feature edit distance.

The scorer finds the portion of the passage that appears to have been read,
scores that reached region, and treats unread text after the stopping point as
unattempted rather than as pronunciation errors. Insertions, deletions, and
phoneme substitutions contribute penalties. The overall result is normalized
to 0–1 and displayed as a percentage.

This percentage is an algorithmic similarity score, **not** speech-recognition
accuracy, a human grade, or a statistical confidence interval. It depends on
both the recognizer's IPA transcription and the chosen General American
reference. The scorer was evaluated against SpeechOcean762 expert ratings; in
the saved test report, utterance-level score correlation with expert accuracy
was Pearson `0.4802` and Spearman `0.5139`. Word-level correlation was lower:
Pearson `0.2235` and Spearman `0.2889`. These results indicate a useful but
imperfect practice signal, not a literal percent-correct measurement.

## Accent scope: Mandarin strength only

SpeechOcean762 contains only Mandarin-speaking learners, so the project no
longer tries to identify *which* accent is being spoken. The app assumes a
Mandarin speaker and estimates only **how strong the Mandarin accent is**. The
earlier Speech Accent Archive accent-type classifier (29 labels), its feature
extraction and training scripts, and its `accent.pt` checkpoint were removed.

### Features and runtime

[`inference/app/accent.py`](inference/app/accent.py) aligns the recognized IPA
with the passage's expected IPA and builds deviation tokens: substitutions
(`S:`), deletions (`D:`), and insertions (`I:`); exact matches (`M:`) are
dropped. Four summary values are added: mean phoneme deviation, insertion
fraction, deletion fraction, and substitution fraction. A small two-layer
transformer encoder over these features feeds the proficiency head below.
`/classify-accent` returns only `strength` and `proficiency`; there is no
accent label or "match" percentage.

## Proficiency model and evaluation

The separate proficiency model is trained by
[`inference/training/train_proficiency.py`](inference/training/train_proficiency.py)
on **SpeechOcean762** expert ratings. It predicts three pronunciation tiers:

- `near-native`: mean expert accuracy at least 9/10
- `moderate`: at least 7/10 and below 9/10
- `strong-accent`: below 7/10

Training uses speaker-level train/validation separation and preserves the
corpus's disjoint test speakers. In addition to individual utterances, training
creates multi-utterance samples per speaker. The saved
[`proficiency_eval.json`](inference/training/proficiency_eval.json) reports:

| Evaluation set | Samples | Accuracy | Macro-F1 | Expected score vs. human accuracy (Pearson) |
| --- | ---: | ---: | ---: | ---: |
| Held-out test utterances | 2,500 | 0.5604 | 0.5543 | 0.5512 |
| Concatenated test-speaker passages | 125 | 0.8400 | 0.6538 | 0.7868 |

The utterance-level Brier score is `0.5909`; the passage-level Brier score is
`0.2703`. The stronger passage result is based on longer, aggregated speech and
should not be assumed to predict the accuracy of a short user recording.

This model is the sole source of the accent-strength result. Its tiers map to
`mild` / `moderate` / `strong`, and the 0–1 strength score is the
probability-weighted expected severity across tiers (0 = near-native,
1 = strong accent). The results UI displays this alongside the pronunciation
score.

## Model-related changes recorded in Git

- **`9832823` — “Add IPA-deviation accent classifier, trained from scratch on
  SAA”** added the SAA accent-type classifier. It has since been removed in
  favor of Mandarin-accent strength only.
- **`7f4f9de` — “inference model”** added the SpeechOcean762-based proficiency
  model and its evaluation artifacts, extended inference handling for
  proficiency output, added a CPU Docker Compose setup, and added pipeline
  tests and documentation updates.

The broader implementation also includes live partial transcription and
fractional reader progress, with the final full-audio pass used for scoring.
These are separate from the offline training jobs: model training and feature
extraction are not performed during a user's recording session.

## Reproducing and running

The repository documents the local app startup in [`README.md`](README.md).
On a CPU-only host, use:

```bash
docker compose -f docker-compose.cpu.yml up --build
```

The first inference startup may download the wav2vec2 model. Training scripts
expect their source datasets/features at the paths documented in their headers;
those source datasets are not bundled with the application. The repository
contains the trained checkpoints and evaluation JSON files described above.
