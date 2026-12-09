"""FastAPI service implementing the Native backend <-> inference contract."""

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel

from . import accent, scoring, transcribe


@asynccontextmanager
async def lifespan(app: FastAPI):
    transcribe.load_model()
    yield


app = FastAPI(title="Native inference", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "device": transcribe.device.type,
        "model": transcribe.MODEL_NAME,
    }


@app.post("/transcribe")
async def transcribe_ep(request: Request, denoise: bool | None = None) -> dict:
    body = await request.body()
    if len(body) % 2 != 0:
        raise HTTPException(
            status_code=400, detail="pcm16 payload must have an even byte count"
        )
    # Off the event loop: denoise + transcription are blocking CPU/GPU work,
    # and a scored chunk must never starve the reader's peek requests.
    ipa = await run_in_threadpool(transcribe.transcribe_pcm16, body, denoise)
    return {"ipa": ipa}


class ScoreRequest(BaseModel):
    text: str
    actualIpa: str


class WordScore(BaseModel):
    word: str
    expected: str
    ipa: str
    score: float


class ScoreResponse(BaseModel):
    expectedIpa: str
    score: float
    words: list[WordScore]


@app.post("/score", response_model=ScoreResponse)
def score_ep(req: ScoreRequest) -> dict:
    try:
        return scoring.score(req.text, req.actualIpa)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


MIN_SPEECH_PHONEMES = 10  # below this the transcript is silence/noise


def _rate(req: ScoreRequest, gate: bool) -> dict:
    """Shared body of /classify-accent and /proficiency: features over the
    reached region (accent.extract_features, same code as training) -> 0..10
    rating -> {rating, strength}. `gate` applies the model's calibrated
    min_phonemes (too little read text to judge -> 400, card stays hidden)."""
    model = accent.get_proficiency_classifier()
    if model is None:
        raise HTTPException(status_code=503, detail="proficiency model not trained yet")
    try:
        f = accent.extract_features(req.text, req.actualIpa)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if f.n_actual < (MIN_SPEECH_PHONEMES if gate else 1) or (
        gate and f.n_expected < model.min_phonemes
    ):
        raise HTTPException(status_code=400, detail="not enough speech to classify")
    return accent.rating_response(model.predict(f))


@app.post("/classify-accent")
def classify_accent_ep(req: ScoreRequest) -> dict:
    """Mandarin-accent strength as a 0..10 SpeechOcean-scale rating. The app
    assumes a Mandarin speaker (speechocean762 is Mandarin-only), so no accent
    type is predicted. Same request shape as /score. 503 until the v2
    proficiency checkpoint exists; 400 when too little was read to judge."""
    return _rate(req, gate=True)


@app.post("/proficiency")
def proficiency_ep(req: ScoreRequest) -> dict:
    """Same model and response as /classify-accent, without the minimum-length
    gate (diagnostics / offline use)."""
    return _rate(req, gate=False)


class AlignRequest(BaseModel):
    text: str
    actualIpa: str
    # "prefix" (default): actual is the cumulative transcript; fitting
    # alignment, hard-capped at maxWord (chunks arrive every ~2.5 s, so the
    # position can physically advance only so far between them).
    # "window": actual is a short trailing window; local alignment against
    # the band of words starting at fromWord, never answering beyond maxWord
    # (readers realistically skip ≤2 words between updates; a further match
    # is a duplicate-word coincidence).
    mode: str = "prefix"
    fromWord: int = 0
    maxWord: int | None = None


@app.post("/align")
def align_ep(req: AlignRequest) -> dict:
    try:
        if req.mode == "window":
            return {
                "wordIndex": scoring.locate_window(
                    req.text, req.actualIpa, req.fromWord, max_word=req.maxWord
                )
            }
        return {
            "wordIndex": scoring.align_progress(
                req.text, req.actualIpa, max_word=req.maxWord
            )
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
