"""
API tóm tắt — POST /api/v1/summarize (PhoBERT extractive | Qwen abstractive).
"""

from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(*_a, **_k):  # type: ignore[misc]
        return False


# File .env ở thư mục gốc repo (cùng cấp với thư mục api/)
load_dotenv(Path(__file__).resolve().parent.parent / ".env")
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.fetch_url import FetchUrlError, fetch_plain_text_from_url
from api.schemas import (
    ErrorResponse,
    FetchTextRequest,
    FetchTextResponse,
    RagAskRequest,
    RagAskResponse,
    RagIngestRequest,
    RagIngestResponse,
    SummarizeMeta,
    SummarizeRequest,
    SummarizeResponse,
)
from api import services

logger = logging.getLogger(__name__)

API_PREFIX = "/api/v1"
MAX_BODY_BYTES = int(os.environ.get("MAX_BODY_BYTES", str(2 * 1024 * 1024)))
SUMMARIZE_API_KEY = os.environ.get("SUMMARIZE_API_KEY", "").strip()
CORS_ORIGINS = [
    o.strip()
    for o in os.environ.get(
        "CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    if o.strip()
]


def _error_json(code: str, message: str) -> dict[str, Any]:
    return {"error": {"code": code, "message": message}}


async def verify_api_key(request: Request) -> None:
    if not SUMMARIZE_API_KEY:
        return
    auth = request.headers.get("authorization") or ""
    if auth.lower().startswith("bearer "):
        token = auth[7:].strip()
        if token == SUMMARIZE_API_KEY:
            return
    x_key = request.headers.get("x-api-key") or ""
    if x_key == SUMMARIZE_API_KEY:
        return
    raise HTTPException(
        status_code=401,
        detail=_error_json("UNAUTHORIZED", "Thiếu hoặc sai API key / token."),
    )


async def check_body_size(request: Request) -> None:
    cl = request.headers.get("content-length")
    if cl is not None:
        try:
            n = int(cl)
        except ValueError:
            return
        if n > MAX_BODY_BYTES:
            raise HTTPException(
                status_code=413,
                detail=_error_json(
                    "PAYLOAD_TOO_LARGE",
                    f"Body vượt quá {MAX_BODY_BYTES} byte.",
                ),
            )


app = FastAPI(
    title="Text Summarization API",
    description=(
        "POST /api/v1/summarize — extractive (PhoBERT) hoặc abstractive (Qwen base / Qwen+LoRA finance / Gemma API), "
        "chọn model qua trường `model`. "
        "POST /api/v1/fetch-text — lấy văn bản thuần từ URL HTML."
    ),
    version="1.0",
)


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    msgs = exc.errors()
    first = msgs[0] if msgs else {}
    loc = ".".join(str(x) for x in first.get("loc", ()))
    msg = first.get("msg", "Dữ liệu không hợp lệ")
    message = f"{loc}: {msg}" if loc else msg
    return JSONResponse(
        status_code=400,
        content=_error_json("INVALID_BODY", message),
    )


@app.exception_handler(HTTPException)
async def http_handler(request: Request, exc: HTTPException) -> JSONResponse:
    if isinstance(exc.detail, dict):
        if "error" in exc.detail:
            return JSONResponse(status_code=exc.status_code, content=exc.detail)
        if "code" in exc.detail and "message" in exc.detail:
            return JSONResponse(
                status_code=exc.status_code,
                content={"error": exc.detail},
            )
    return JSONResponse(
        status_code=exc.status_code,
        content=_error_json(
            "INVALID_BODY" if exc.status_code < 500 else "MODEL_UNAVAILABLE",
            str(exc.detail),
        ),
    )


app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


async def _run_summarize(body: SummarizeRequest) -> SummarizeResponse:
    text, err = services.validate_input_text(body.text)
    if err == "TEXT_TOO_SHORT":
        raise HTTPException(
            status_code=400,
            detail=_error_json(
                "TEXT_TOO_SHORT",
                f"Văn bản quá ngắn (tối thiểu {services.MIN_INPUT_CHARS} ký tự).",
            ),
        )
    if err == "TEXT_TOO_LONG":
        raise HTTPException(
            status_code=400,
            detail=_error_json(
                "TEXT_TOO_LONG",
                f"Văn bản vượt quá {services.MAX_INPUT_CHARS} ký tự.",
            ),
        )

    length = body.length
    lang = body.language

    try:
        if body.type == "extractive":
            meta_alias, hf_id, phobert_backend = services.resolve_extractive_model(body.model)
        else:
            meta_alias, hf_id, qwen_adapter_id = services.resolve_abstractive_model(body.model)
    except KeyError as e:
        raise HTTPException(
            status_code=400,
            detail=_error_json(
                "INVALID_BODY",
                f"Model không được hỗ trợ: {e.args[0]!r}.",
            ),
        ) from e

    try:
        if body.type == "extractive":
            summary = await asyncio.wait_for(
                asyncio.to_thread(
                    services.extractive_summarize,
                    text,
                    length,
                    hf_id,
                    phobert_backend,
                ),
                timeout=services.INFERENCE_TIMEOUT_SEC,
            )
        else:
            summary = await asyncio.wait_for(
                asyncio.to_thread(
                    services.abstractive_summarize,
                    text,
                    length,
                    lang,
                    hf_id,
                    qwen_adapter_id,
                ),
                timeout=services.INFERENCE_TIMEOUT_SEC,
            )
        meta_model = meta_alias
    except asyncio.TimeoutError:
        raise HTTPException(
            status_code=504,
            detail=_error_json(
                "INFERENCE_TIMEOUT",
                f"Inference vượt quá {services.INFERENCE_TIMEOUT_SEC} giây.",
            ),
        ) from None
    except Exception as e:
        raise HTTPException(
            status_code=503,
            detail=_error_json(
                "MODEL_UNAVAILABLE",
                f"Model hoặc thiết bị không sẵn sàng: {e!s}",
            ),
        ) from e

    return SummarizeResponse(
        summary=summary,
        meta=SummarizeMeta(
            type=body.type,
            model=meta_model,
            length=length,
        ),
    )


@app.post(
    f"{API_PREFIX}/summarize",
    response_model=SummarizeResponse,
    responses={
        400: {"model": ErrorResponse},
        401: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
        504: {"model": ErrorResponse},
    },
)
async def summarize(
    body: SummarizeRequest,
    _: None = Depends(verify_api_key),
    __: None = Depends(check_body_size),
) -> SummarizeResponse:
    return await _run_summarize(body)


def _fetch_url_http_status(code: str) -> int:
    if code == "INVALID_URL":
        return 400
    if code == "FETCH_TIMEOUT":
        return 504
    return 503


@app.post(
    f"{API_PREFIX}/fetch-text",
    response_model=FetchTextResponse,
    responses={
        400: {"model": ErrorResponse},
        401: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
        504: {"model": ErrorResponse},
    },
)
async def fetch_text(
    body: FetchTextRequest,
    _: None = Depends(verify_api_key),
    __: None = Depends(check_body_size),
) -> FetchTextResponse:
    logger.info("POST /api/v1/fetch-text — url=%s", body.url[:200] + ("…" if len(body.url) > 200 else ""))
    try:
        text = await fetch_plain_text_from_url(body.url)
    except FetchUrlError as e:
        raise HTTPException(
            status_code=_fetch_url_http_status(e.code),
            detail=_error_json(e.code, e.message),
        ) from e
    return FetchTextResponse(text=text)


@app.post(
    f"{API_PREFIX}/rag/ingest",
    response_model=RagIngestResponse,
    responses={
        400: {"model": ErrorResponse},
        401: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
        504: {"model": ErrorResponse},
    },
)
async def rag_ingest(
    body: RagIngestRequest,
    _: None = Depends(verify_api_key),
    __: None = Depends(check_body_size),
) -> RagIngestResponse:
    text = body.text.strip()
    if len(text) < services.MIN_INPUT_CHARS:
        raise HTTPException(
            status_code=400,
            detail=_error_json(
                "TEXT_TOO_SHORT",
                f"Văn bản quá ngắn (tối thiểu {services.MIN_INPUT_CHARS} ký tự).",
            ),
        )
    if body.chunkOverlap >= body.chunkSize:
        raise HTTPException(
            status_code=400,
            detail=_error_json(
                "INVALID_BODY",
                "chunkOverlap phải nhỏ hơn chunkSize.",
            ),
        )

    payload = {
        "docId": body.docId,
        "text": text,
        "chunkSize": body.chunkSize,
        "chunkOverlap": body.chunkOverlap,
        "embeddingModel": body.embeddingModel,
        "collection": body.collection,
    }
    try:
        out = services.RagIngestService.ingest(payload)
    except Exception as e:
        logger.exception("RAG ingest lỗi")
        raise HTTPException(
            status_code=503,
            detail=_error_json("VECTOR_DB_UNAVAILABLE", f"Không thể index dữ liệu: {e!s}"),
        ) from e

    return RagIngestResponse(status=str(out["status"]), docId=str(out["docId"]), chunks=int(out["chunks"]))


@app.post(
    f"{API_PREFIX}/rag/ask",
    response_model=RagAskResponse,
    responses={
        400: {"model": ErrorResponse},
        401: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
        504: {"model": ErrorResponse},
    },
)
async def rag_ask(
    body: RagAskRequest,
    _: None = Depends(verify_api_key),
    __: None = Depends(check_body_size),
) -> RagAskResponse:
    question = body.question.strip()
    if len(question) < 3:
        raise HTTPException(
            status_code=400,
            detail=_error_json("INVALID_BODY", "question quá ngắn."),
        )
    payload = {
        "question": question,
        "docId": body.docId,
        "collection": body.collection,
        "topK": body.topK,
        "model": body.model,
        "embeddingModel": body.embeddingModel,
    }
    try:
        out = await asyncio.wait_for(
            asyncio.to_thread(services.RagQueryService.ask, payload),
            timeout=services.INFERENCE_TIMEOUT_SEC,
        )
    except TimeoutError:
        raise HTTPException(
            status_code=504,
            detail=_error_json("INFERENCE_TIMEOUT", "Hết thời gian xử lý truy vấn."),
        ) from None
    except asyncio.TimeoutError:
        raise HTTPException(
            status_code=504,
            detail=_error_json(
                "INFERENCE_TIMEOUT",
                f"Inference vượt quá {services.INFERENCE_TIMEOUT_SEC} giây.",
            ),
        ) from None
    except Exception as e:
        logger.exception("RAG ask lỗi")
        raise HTTPException(
            status_code=503,
            detail=_error_json("VECTOR_DB_UNAVAILABLE", f"Lỗi truy xuất dữ liệu: {e!s}"),
        ) from e

    if body.docId and not out["chunks"]:
        raise HTTPException(
            status_code=404,
            detail=_error_json("DOC_NOT_FOUND", f"Không tìm thấy dữ liệu cho docId='{body.docId}'."),
        )
    return RagAskResponse(answer=str(out["answer"]), chunks=out["chunks"])
