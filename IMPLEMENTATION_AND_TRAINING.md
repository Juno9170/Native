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

[`inference/app/accent.py`](inference/app/accent.py) (`extract_features`)
aligns the recognized IPA with the passage's expected IPA **over the reached
region only** (the same fitting alignment the scorer uses), so stopping early
is not read as deleting the unread words. It emits deviation tokens
(`S:e>a`, `D:`, `I:`; matches are kept as `M:` for context) and seven scalars:
mean phoneme deviation, insertion/deletion/substitution fractions, the DP
score, the deviation rate and log length. Sounds before the first or after the last
aligned phoneme (breaths, clicks, "uh") are dropped. Training and the live
service call the same function, and training transcripts use the runtime's denoise setting.

`/classify-accent` and `/proficiency` both return `{rating, strength}`:
`rating.score` is 0–10 (one decimal), `rating.tier` is derived from it
(≥ 9.0 near-native, ≥ 7.0 moderate, else strong-accent) and
`strength.score = (10 − rating) / 5`, clamped to 0–1. Every field comes from
the one rounded rating, so the UI can no longer disagree with itself.
`/classify-accent` rejects recordings shorter than the model's calibrated
`min_phonemes` (currently 10).

## Proficiency model (v2) and evaluation

[`inference/training/train_proficiency.py`](inference/training/train_proficiency.py)
trains a **regressor** of the 0–10 SpeechOcean762 accuracy score (v1 was a
3-tier classifier). The model (`RatingEnsemble` in `accent.py`) averages
3 seeds of a small transformer: a factorised token embedding
(type + expected phone + actual phone + distance) with position embedding,
2 pre-norm encoder layers, attention pooling, concatenated with the
layer-normed scalars, then an MLP with output `10·sigmoid`. Huber loss.

### Data

[`inference/training/build_dataset.py`](inference/training/build_dataset.py)
transcribes every clip once (cached in `derived/transcripts.jsonl`) and then
computes features. Every clip gets 1 clean and 2 augmented variants (noise
5–30 dB SNR, reverb, laptop-mic band-limit, gain, Opus/MP3 round-trip, ±10%
tempo; [`augment.py`](inference/training/augment.py)) so the model is robust to
real microphones.

| Source | Role | Clips | Label |
| --- | --- | ---: | --- |
| SpeechOcean762 | Mandarin learners | 5,000 | expert accuracy 0–10 |
| Piper TTS (16 en_US voices) | native anchor, same texts as learners | 4,240 | 10 |
| LibriSpeech dev/test-clean (4–25 words) | native read speech | 3,782 | 10 |
| Speech Accent Archive (native English) | native paragraphs | 576 | 10 |

Natives are weighted so their total weight equals the learners'. Splits are by
speaker (SpeechOcean's official test speakers; held-out speakers and TTS voices
for the native sources), and passages are built for **all** sources so length
is not a shortcut.

### Results (held-out speakers, [`proficiency_eval.json`](inference/training/proficiency_eval.json))

| Metric | v1 | v2 clean | v2 augmented |
| --- | ---: | ---: | ---: |
| Learner utterances: Pearson vs. experts | 0.551 | **0.599** | 0.561 |
| Learner utterances: MAE (0–10) | – | 1.06 | 1.09 |
| Learner utterances: tier accuracy | 0.560 | 0.594 | 0.569 |
| Learner passages: Pearson | 0.787 | **0.855** | 0.841 |
| Learner passages: tier accuracy | 0.840 | 0.824 | 0.848 |
| Native TTS rated ≥ 9 | – | 96.0% | 91.3% |
| Native LibriSpeech rated ≥ 9 | – | 97.3% | 94.8% |
| Native SAA rated ≥ 9 | – | 99.1% | 99.1% |

The raw DP-score baseline reaches Pearson 0.483 (utterances) / 0.807
(passages), so the model adds real signal. All pass-bar checks hold
(utterance Pearson > 0.55 and > DP score; passage ≥ 0.79; augmented within
0.05 of clean; every native source ≥ 85% at ≥ 9).
Known weakness: about 21% of learner utterances whose experts scored below 9
are still rated ≥ 9. Short utterances are noisy; longer passages are reliable.

Reproduce (training container, see `docker-compose.train.yml`):

```bash
python /training/build_dataset.py            # transcripts + features
python /training/train_proficiency.py        # defaults: 3 seeds x 40 epochs
```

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
