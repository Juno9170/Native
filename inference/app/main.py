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


def _align_request_features(
    req: ScoreRequest, min_phonemes: int = 1
) -> tuple[list[str], float, float, float]:
    """Validate request text/actualIpa and extract DP deviation features."""
    try:
        _, _, expected_tokens, alts = scoring._expected_for(req.text)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    actual_tokens = scoring.normalize_ipa(req.actualIpa).split()
    if len(actual_tokens) < min_phonemes:
        raise HTTPException(status_code=400, detail="not enough speech to classify")
    pairs = scoring._align(expected_tokens, actual_tokens, alts, del_cost=1.0)
    return accent.compute_deviation_features(
        pairs, expected_tokens, actual_tokens, alts, scoring._positional_cost
    )


@app.post("/classify-accent")
def classify_accent_ep(req: ScoreRequest) -> dict:
    """Accent type + strength from the deviation sequence between the
    expected IPA (espeak, from req.text) and the actual IPA (req.actualIpa).
    Same request shape as /score. 503 until a trained checkpoint exists."""
    clf = accent.get_classifier()
    if clf is None:
        raise HTTPException(
            status_code=503, detail="accent classifier not trained yet"
        )
    tokens, mean_dev, frac_ins, frac_del = _align_request_features(
        req, min_phonemes=10
    )
    res = clf.classify_tokens(tokens, mean_dev, frac_ins, frac_del)
    prof_clf = accent.get_proficiency_classifier()
    if prof_clf is not None:
        res.update(prof_clf.classify_tokens(tokens, mean_dev, frac_ins, frac_del))
    return res


@app.post("/proficiency")
def proficiency_ep(req: ScoreRequest) -> dict:
    """Supervised nativeness / proficiency tier classification trained on
    speechocean762 expert accuracy labels."""
    prof_clf = accent.get_proficiency_classifier()
    if prof_clf is None:
        raise HTTPException(
            status_code=503, detail="proficiency classifier not trained yet"
        )
    tokens, mean_dev, frac_ins, frac_del = _align_request_features(
        req, min_phonemes=1
    )
    return prof_clf.classify_tokens(tokens, mean_dev, frac_ins, frac_del)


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
