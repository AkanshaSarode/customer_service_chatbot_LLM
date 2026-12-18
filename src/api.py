import hmac
import logging
import os
import time
from functools import lru_cache
from threading import Lock

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field

from .logging_config import setup_logger
from .langchain_helper import create_vector_db
from .llm_helper import (
    GeminiRequestError,
    InvalidLLMResponseError,
    answer_question,
    get_qa_chain,
)


app = FastAPI(title="Customer Service Chatbot API", version="1.0.0")
logger: logging.Logger = setup_logger("customer_service_api")


class RequestMetrics:
    def __init__(self) -> None:
        self._lock = Lock()
        self._total_requests = 0
        self._successful_requests = 0
        self._failed_requests = 0
        self._total_response_time = 0.0
        self._last_response_time = 0.0

    def record(self, status_code: int, duration: float) -> None:
        with self._lock:
            self._total_requests += 1
            if status_code < 400:
                self._successful_requests += 1
            else:
                self._failed_requests += 1
            self._total_response_time += duration
            self._last_response_time = duration

    def snapshot(self) -> dict[str, int | float]:
        with self._lock:
            average_response_time = (
                self._total_response_time / self._total_requests
                if self._total_requests
                else 0.0
            )
            return {
                "total_requests": self._total_requests,
                "successful_requests": self._successful_requests,
                "failed_requests": self._failed_requests,
                "average_response_time_seconds": average_response_time,
                "last_response_time_seconds": self._last_response_time,
            }


request_metrics = RequestMetrics()


class MonitoringResponse(BaseModel):
    total_requests: int
    successful_requests: int
    failed_requests: int
    average_response_time_seconds: float
    last_response_time_seconds: float
    health_status: str


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start_time = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        duration = time.perf_counter() - start_time
        request_metrics.record(status_code=500, duration=duration)
        logger.exception(
            "API request failed: %s %s",
            request.method,
            request.url.path,
        )
        raise

    duration = time.perf_counter() - start_time
    request_metrics.record(status_code=response.status_code, duration=duration)
    logger.info(
        "%s %s | Status: %s | Duration: %.3fs",
        request.method,
        request.url.path,
        response.status_code,
        duration,
    )
    return response


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)


class ChatResponse(BaseModel):
    answer: str


class KnowledgeBaseResponse(BaseModel):
    status: str
    documents: int


def require_api_token(authorization: str | None = Header(default=None)) -> None:
    expected_token = os.getenv("API_ACCESS_TOKEN")
    if not expected_token:
        raise HTTPException(
            status_code=503,
            detail="API_ACCESS_TOKEN is not configured.",
        )

    scheme, separator, supplied_token = (authorization or "").partition(" ")
    if (
        scheme.lower() != "bearer"
        or not separator
        or not hmac.compare_digest(
            supplied_token.encode("utf-8"),
            expected_token.encode("utf-8"),
        )
    ):
        raise HTTPException(
            status_code=401,
            detail="A valid bearer token is required.",
            headers={"WWW-Authenticate": "Bearer"},
        )


@lru_cache(maxsize=1)
def _get_qa_chain():
    return get_qa_chain()


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.get("/metrics", response_model=MonitoringResponse)
def monitoring_metrics():
    return {
        **request_metrics.snapshot(),
        "health_status": "healthy",
    }


@app.post(
    "/chat",
    response_model=ChatResponse,
    dependencies=[Depends(require_api_token)],
)
def chat(request: ChatRequest):
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question cannot be blank.")

    try:
        answer = answer_question(question, qa_chain=_get_qa_chain())
    except FileNotFoundError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (GeminiRequestError, InvalidLLMResponseError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return ChatResponse(answer=answer)


@app.post(
    "/knowledge-base/rebuild",
    response_model=KnowledgeBaseResponse,
    dependencies=[Depends(require_api_token)],
)
def rebuild_knowledge_base():
    try:
        document_count = create_vector_db()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    _get_qa_chain.cache_clear()
    return KnowledgeBaseResponse(status="created", documents=document_count)
