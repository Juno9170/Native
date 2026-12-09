# Native — internal wire contracts

Three services: `frontend` (React), `backend` (Go), `inference` (Python/FastAPI).
All audio on the wire is **PCM signed 16-bit little-endian, 16000 Hz, mono** ("pcm16").

## Client ↔ backend (WebSocket, `/ws`)

Client → server:

- Text frame JSON `{"type":"start","text":"<the passage, ≤200 words>"}` — opens a recording session.
- Binary frames — raw pcm16 chunks, sent continuously while recording.
- Text frame JSON `{"type":"stop"}` — recording finished; server begins final scoring.

Server → client (all text frames, JSON):

- `{"type":"ready"}` — ack of `start`, safe to stream audio.
- `{"type":"partial","ipa":"h ə l oʊ","processedSec":12.5,"wordIndex":4.6}` — interim transcription of a completed ~2.5 s chunk (appended chunk, not cumulative). `wordIndex` (optional) is FRACTIONAL reading progress: word index + fraction of that word's phonemes reached (4.6 = 60% through word 4; 5.0 = word 4 done, reading word 5). It comes from the cumulative-transcript alignment, the ground truth: it MAY decrease to recalibrate a run-ahead reader — apply it absolutely.
- `{"type":"progress","wordIndex":6.25}` — reader-position update from a "peek": a trailing ~2 s window transcribed every ~0.25 s of new audio (denoise off, own worker, stale peeks dropped). Peeks are not part of the scored transcript; the frame carries no `ipa`. Hints only: apply as a lower bound (never move backward on progress frames).
- `{"type":"finishing"}` — the server detected the last word of the passage and is ending the session automatically (≈0.7 s grace after detection). Client should stop the mic and show the scoring state; `final` follows. The client may still send `stop` first if the user finishes early or stops mid-passage.
- `{"type":"final","ipa":"...","expectedIpa":"...","score":0.87,"words":[{"word":"hello","expected":"həloʊ","ipa":"həlo","score":0.9}],"accent":{"rating":{"score":7.9,"outOf":10,"tier":"moderate"},"strength":{"level":"moderate","score":0.42}}}` — full-utterance result. `score` is 0..1 (1 = perfect match). `words[].ipa` is the aligned actual segment (may be empty). `accent` is OPTIONAL (absent when the model isn't trained or too little of the passage was read to judge). The speaker is assumed to be Mandarin (speechocean762 learners are Mandarin-only), so it reports only how strong the Mandarin accent is. `rating.score` is the predicted speechocean762-scale accuracy (0..10, one decimal; native speakers anchor at 10) and is the single source of truth: `rating.tier` (`near-native` ≥9.0, `moderate` ≥7.0, else `strong-accent`), `strength.level` (`mild|moderate|strong`, same tier) and `strength.score` (0..1, `(10 - rating)/5` clamped; 0 = native, 1 = strong accent) are all derived from the displayed rating, so they always agree. Only the part of the passage actually read counts — stopping early is not penalized.
- `{"type":"error","message":"..."}` — fatal for the session; client should reset UI.

## Backend ↔ inference (HTTP, base from env `INFERENCE_URL`, default `http://localhost:9000`)

- `GET /health` → `{"status":"ok","device":"cuda"|"cpu","model":"facebook/wav2vec2-lv-60-espeak-cv-ft"}`
- `POST /transcribe` — body: raw pcm16 bytes (`Content-Type: application/octet-stream`) → `{"ipa":"..."}`. IPA uses the espeak alphabet produced by the wav2vec2 model; words separated by spaces, phonemes may be space-separated. Optional query `?denoise=0|1` overrides the service's DENOISE default (reader peeks pass `denoise=0` — position-finding doesn't need spectral gating and it dominates peek latency).
- `POST /score` — JSON `{"text":"the passage","actualIpa":"..."}` → `{"expectedIpa":"...","score":0.87,"words":[{"word":"hello","expected":"həloʊ","ipa":"həlo","score":0.9}]}`. Target dialect: General American (espeak-ng `en-us`). Distance: panphon feature edit distance, normalized to 0..1.
- `POST /align` — JSON `{"text":"the passage","actualIpa":"...","mode":"prefix"|"window","fromWord":0,"maxWord":null}` → `{"wordIndex":4.6}` (fractional: word index + fraction of that word's phonemes reached); `-1` when nothing trustworthy matched. `prefix` (default): actualIpa is the cumulative transcript, fitting alignment; `maxWord` (when ≥0) hard-caps the answer — chunks arrive every ~2.5 s, so the position can physically advance only so far between them (backend passes last chunk position +12). `window`: actualIpa is a short trailing window (~2 s), aligned locally against the band of words `[fromWord, fromWord+14)` with a per-token drift penalty from the band start; the backend starts the band ~6 words behind the reader so the whole window stays alignable. Returns the end of the best-matching region, `-1` if the match is too poor (silence/noise). `maxWord` hard-caps the answer — regions ending past it aren't candidates; readers realistically skip ≤2 words between updates, so farther matches are duplicate-word coincidences. Cheap (expected phonemes are cached per text); called per chunk and per peek.
- `POST /classify-accent` — same JSON shape as `/score` → `{"rating":{"score":7.9,"outOf":10,"tier":"moderate"},"strength":{"level":"moderate","score":0.42}}`. Estimates Mandarin-accent strength only (no accent type); semantics as in the `final` frame above. A 5-model ensemble of small transformers over the deviation tokens (S/D/I: type, expected phone, heard phone, PanPhon distance) of the expected↔actual alignment within the reached region, plus global stats (incl. the `/score` similarity); trained on speechocean762 expert ratings with native anchors (Piper TTS, LibriSpeech, SAA) on augmented audio (inference/training/). Text-independent by construction. `503` until a format-2 `inference/training/checkpoints/proficiency.pt` exists (mounted at `/training`); `400` when the text has no scoreable words, the transcript has <10 phonemes, or fewer than the checkpoint's `min_phonemes` expected phonemes were read. Backend treats it as best-effort: failure never sinks a session.
- `POST /proficiency` — same request and response as `/classify-accent`, without the `min_phonemes` gate (≥1 phoneme). Diagnostics / offline use.

## Processing strategy (backend)

- While recording: every ≥2.5 s of new pcm16 → `POST /transcribe` → emit `partial`.
- On `stop`: transcribe the remaining tail, then re-transcribe the **full** audio once and `POST /score` with the original text + full IPA → emit `final`.
