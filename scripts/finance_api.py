"""Local HTTP entry point for the synthetic finance demo."""

import logging
import os
from contextlib import asynccontextmanager
from time import perf_counter
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from finance_inference import load_predictor, predict, service_version
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from starlette.concurrency import run_in_threadpool

logger = logging.getLogger("uvicorn.error")
Text = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)
]


class Turn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: Literal["customer", "agent"]
    text: Text


class Query(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: Text = Field(
        examples=["When will I get cashback on my cashback debit card?"]
    )
    clarification: Text | None = None
    history: list[Turn] = Field(default_factory=list, max_length=8)
    previous_session: list[Turn] = Field(default_factory=list, max_length=8)


class ToolStatus(BaseModel):
    name: str
    status: str


class Prediction(BaseModel):
    request_id: str
    backend: str
    action: str
    text: str
    citations: list[str]
    missing: list[str]
    reason: str | None
    tools: list[ToolStatus]


@asynccontextmanager
async def lifespan(app):
    app.state.backend = os.getenv("FINANCE_BACKEND", "baseline")
    with load_predictor(app.state.backend) as predictor:
        app.state.predictor = predictor
        app.state.version = service_version(app.state.backend)
        yield


app = FastAPI(title="Finance MVP", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, exc: RequestValidationError):
    # The default validation response includes the original user input.
    return JSONResponse(status_code=422, content={"detail": "Invalid chat request"})


@app.get("/health")
async def health():
    return {
        "status": "ready",
        "backend": app.state.backend,
        "version": app.state.version,
    }


@app.post("/predict")
async def infer(query: Query) -> Prediction:
    request_id = uuid4().hex
    start = perf_counter()
    try:
        result = await run_in_threadpool(
            predict,
            app.state.predictor,
            query.message,
            [(turn.role, turn.text) for turn in query.history],
            [(turn.role, turn.text) for turn in query.previous_session],
            query.clarification,
            request_id=request_id,
            started=start,
        )
    except Exception as error:
        logger.error("request_id=%s error=%s", request_id, type(error).__name__)
        raise HTTPException(500, "Inference failed") from None
    logger.info(
        "request_id=%s backend=%s action=%s reason=%s tools=%s citations=%s elapsed_ms=%.2f",
        request_id,
        app.state.backend,
        result["action"],
        result["reason"],
        result["tools"],
        result["citations"],
        (perf_counter() - start) * 1000,
    )
    return Prediction(request_id=request_id, backend=app.state.backend, **result)
