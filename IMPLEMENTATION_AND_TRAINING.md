# Native: Implementation and Training Notes

This document describes the current implementation, the training pipelines and
artifacts in the repository, and the major model-related changes recorded in
Git history. It reflects the code and checkpoints currently in this checkout.

## What the application does

Native is a browser-based English pronunciation practice tool. A user enters an
English passage (up to 200 words), reads it aloud, and receives an overall
pronunciation score, per-word scores, an IPA comparison, and an optional accent
prediction.

The application has three services:

1. **Frontend (`frontend/`)** — React and Vite provide the passage editor,
   microphone capture, live reading progress, and results view. Audio is
   captured with `getUserMedia` and an AudioWorklet, resampled to mono 16 kHz,
   converted to signed 16-bit PCM, and streamed over a WebSocket. The UI shows
   the accent classifier's top label and score as a “match”; that displayed
   value is the classifier's top-class softmax output, not a calibrated
   probability of a person's identity.
2. **Backend (`backend/`)** — a Go WebSocket server accepts the passage and
   audio, requests interim transcriptions to move the live reading indicator,
   then requests a full transcription and score when recording ends. Accent
   classification is best-effort: a classification failure does not prevent
   pronunciation results. The backend does not persist the audio.
3. **Inference (`inference/`)** — a Python/FastAPI service transcribes audio,
   aligns phonemes, scores pronunciation, and runs the optional classifiers.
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

## Accent classifier

The accent-type model is implemented in
[`inference/app/accent.py`](inference/app/accent.py) and trained by
[`inference/training/train_accent.py`](inference/training/train_accent.py).
It is a small transformer trained from scratch on deviation features; it does
not classify directly from raw audio.

### Training data and features

[`inference/training/extract_features.py`](inference/training/extract_features.py)
describes the source as the **Speech Accent Archive (SAA)**. Its speakers read
the same elicitation paragraph. The script transcribes each recording with the
application's wav2vec2 model, compares that IPA with the expected `en-us`
phonemes, and writes the accent label and alignment-derived features to
`features.jsonl`.

The classifier input contains:

- Deviation tokens: substitutions (`S:`), deletions (`D:`), and insertions
  (`I:`). Exact-match (`M:`) tokens are removed so the model focuses on
  deviations rather than the shared paragraph.
- Four summary values: mean phoneme deviation, insertion fraction, deletion
  fraction, and substitution fraction.

The model uses a two-layer transformer encoder and a linear accent-class
head. The training script drops classes with fewer than 15 samples, caps the
English/native class at 250 samples, uses class-weighted cross-entropy and
label smoothing, and applies random sequence crops and token dropout. It uses
a stratified 85/15 sample split and selects the checkpoint by validation
macro-F1.

The active `accent.pt` checkpoint in this checkout has **29 labels**, including
Spanish, Mandarin, and English. Therefore, the running accent classifier is
not Mandarin-only. The checkpoint contains weights, vocabulary, labels, model
configuration, and strength calibration, but does not contain per-class sample
counts or saved validation metrics. The SAA feature data and the training
console report are not included as a reproducible evaluation artifact here, so
the model's Spanish-specific performance cannot be established from the
checkpoint alone.

### Runtime interpretation and limits

At runtime, the classifier aligns the recognized IPA with the passage's
expected IPA, creates the same deviation features, and applies a softmax over
the checkpoint's accent labels. The UI's displayed “match” is the highest
softmax value. It is a model score, **not calibrated evidence that someone is
from a country or has a particular first language**. Predictions may reflect
the phoneme recognizer's mistakes, the short sample, microphone conditions,
or patterns in the training data.

Accent strength is a separate estimate. The accent checkpoint calibrates a
deviation-based scalar against native and non-native training distributions.
If the optional proficiency checkpoint is present, its strength estimate
overrides that value in `/classify-accent`.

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

The proficiency model is distinct from accent-type classification: it predicts
human-rating-based pronunciation tiers, not Spanish/Mandarin/etc. The current
results UI primarily displays the accent-type prediction and the pronunciation
score; strength metadata may also be supplied by the proficiency model.

## Model-related changes recorded in Git

- **`9832823` — “Add IPA-deviation accent classifier, trained from scratch on
  SAA”** added SAA feature extraction and accent-model training, the accent
  checkpoint and inference endpoint, and backend/UI integration for displaying
  the optional accent result.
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
