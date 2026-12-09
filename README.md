# Native

A pronunciation trainer. Type up to 200 words (English), press record, read the
passage aloud, and get an IPA transcription of your speech plus a per-word
pronunciation score against a General American reference.

## Architecture

Three services — see `PROTOCOL.md` for the wire contracts.

- **frontend** (React + Vite + react-router, nginx) — text input, mic capture
  via AudioWorklet (pcm16, 16 kHz), WebSocket client, results view.
- **backend** (Go) — WebSocket endpoint, session management, streams audio
  chunks to the inference service and relays partial/final results.
- **inference** (Python + FastAPI) — denoise (noisereduce) → Wav2Vec2 phoneme
  model (`facebook/wav2vec2-lv-60-espeak-cv-ft`) → IPA; scoring via phonemizer
  (espeak-ng, `en-us`) + panphon feature edit distance.

## Run

Dev environment (Docker stack + Vite dev server on http://localhost:5173):

```bash
./dev.sh        # or double-click dev.bat on Windows
./dev.sh stop   # shut everything down
```

Uses the GPU (NVIDIA container toolkit) when `nvidia-smi` works, and
otherwise falls back to the CPU compose file automatically (laptops, macOS).
For the production build instead:

```bash
docker compose up --build                    # GPU host
docker compose -f docker-compose.cpu.yml up --build  # CPU host (macOS / no GPU)
```

Open http://localhost:3000. First start downloads the wav2vec2 model
(~1.2 GB) into the `hf-cache` volume — `GET` the backend's `/readyz` until it
reports ok.

No training or datasets are needed to run the app: the trained accent model
(`inference/training/checkpoints/proficiency.pt`) is in the repo and is loaded
at startup. Sample learner clips for demos are in [`demo/`](demo/README.md).

## Roadmap

- [x] Mandarin-accent rating (0–10) over transcribed phoneme sequences
      (custom transformer ensemble trained on speechocean762 learners plus
      native anchors from Piper TTS, LibriSpeech and the Speech Accent Archive,
      with noise/mic augmentation; accent *type* is not predicted). See
      IMPLEMENTATION_AND_TRAINING.md for results.
- [ ] More target dialects beyond General American.
