"""
API tóm tắt — POST /api/v1/summarize (PhoBERT extractive | Qwen abstractive | hybrid).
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

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from api import auth, history, services
from api.fetch_url import FetchUrlError, fetch_plain_text_from_url
from api.schemas import (
    AuthResponse,
    AuthUser,
    EvaluateJudgeRequest,
    EvaluateJudgeResponse,
    ErrorResponse,
    FetchTextRequest,
    FetchTextResponse,
    LoginRequest,
    RagAskRequest,
    RagAskResponse,
    RagIngestRequest,
    RagIngestResponse,
    RefreshTokenRequest,
    RegisterRequest,
    SummaryHistoryResponse,
    SummarizeMeta,
    SummarizeRequest,
    SummarizeResponse,
    TokenPair,
)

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
bearer_scheme = HTTPBearer(auto_error=False)
AUTH_COOKIE_ACCESS = (os.environ.get("AUTH_COOKIE_ACCESS") or "access_token").strip()
AUTH_COOKIE_REFRESH = (os.environ.get("AUTH_COOKIE_REFRESH") or "refresh_token").strip()
AUTH_COOKIE_SECURE = (os.environ.get("AUTH_COOKIE_SECURE") or "0").strip() == "1"
AUTH_COOKIE_SAMESITE = (os.environ.get("AUTH_COOKIE_SAMESITE") or "lax").strip().lower()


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


def _raise_auth_http(e: auth.AuthError) -> None:
    raise HTTPException(status_code=e.status_code, detail=_error_json(e.code, e.message))


def _extract_bearer_token(credentials: HTTPAuthorizationCredentials | None) -> str:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=401,
            detail=_error_json("UNAUTHORIZED", "Thiếu Bearer token."),
        )
    token = credentials.credentials.strip()
    if not token:
        raise HTTPException(
            status_code=401,
            detail=_error_json("UNAUTHORIZED", "Thiếu Bearer token."),
        )
    return token


def _resolve_access_token(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None,
) -> str:
    cookie_token = (request.cookies.get(AUTH_COOKIE_ACCESS) or "").strip()
    if cookie_token:
        return cookie_token
    return _extract_bearer_token(credentials)


def get_current_user(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> AuthUser:
    token = _resolve_access_token(request, credentials)
    try:
        user = auth.get_current_user_from_access_token(token)
    except auth.AuthError as e:
        _raise_auth_http(e)
    return AuthUser(**user)


def _extract_optional_user_from_request(request: Request) -> dict[str, Any] | None:
    cookie_token = (request.cookies.get(AUTH_COOKIE_ACCESS) or "").strip()
    if cookie_token:
        try:
            return auth.get_current_user_from_access_token(cookie_token)
        except Exception:
            pass
    auth_header = (request.headers.get("authorization") or "").strip()
    if not auth_header.lower().startswith("bearer "):
        return None
    token = auth_header[7:].strip()
    if not token:
        return None
    try:
        return auth.get_current_user_from_access_token(token)
    except Exception:
        # Không chặn summarize nếu token user không hợp lệ;
        # request vẫn có thể đang dùng API key qua x-api-key.
        return None


def _set_auth_cookies(response: Response, tokens: TokenPair) -> None:
    response.set_cookie(
        key=AUTH_COOKIE_ACCESS,
        value=tokens.accessToken,
        httponly=True,
        secure=AUTH_COOKIE_SECURE,
        samesite=AUTH_COOKIE_SAMESITE,
        max_age=tokens.expiresIn,
        path="/",
    )
    response.set_cookie(
        key=AUTH_COOKIE_REFRESH,
        value=tokens.refreshToken,
        httponly=True,
        secure=AUTH_COOKIE_SECURE,
        samesite=AUTH_COOKIE_SAMESITE,
        # refresh token expiry theo ngày, đồng bộ với config auth
        max_age=auth.REFRESH_TOKEN_EXPIRE_DAYS * 24 * 3600,
        path="/",
    )


app = FastAPI(
    title="Text Summarization API",
    description=(
        "POST /api/v1/summarize — extractive (PhoBERT) hoặc abstractive (Qwen base / Qwen+LoRA finance / Gemma API), "
        "hoặc hybrid (PhoBERT extractive + SLM abstractive), "
        "chọn model qua trường `model`. "
        "POST /api/v1/fetch-text — lấy văn bản thuần từ URL HTML."
    ),
    version="1.0",
)


@app.on_event("startup")
def on_startup() -> None:
    try:
        auth.init_auth_indexes()
    except auth.AuthError:
        logger.warning("Auth chưa sẵn sàng: thiếu cấu hình MongoDB/JWT.")
    except Exception:
        logger.exception("Không thể khởi tạo index auth.")
    try:
        history.init_history_indexes()
    except auth.AuthError:
        logger.warning("History chưa sẵn sàng: thiếu cấu hình MongoDB/JWT.")
    except Exception:
        logger.exception("Không thể khởi tạo index summary history.")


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
    hybrid_extractive_override = (body.hybridExtractiveModel or "").strip()
    hybrid_abstractive_override = (body.hybridAbstractiveModel or "").strip()

    try:
        if body.type == "extractive":
            meta_alias, hf_id, phobert_backend = services.resolve_extractive_model(body.model)
        elif body.type == "abstractive":
            meta_alias, hf_id, qwen_adapter_id = services.resolve_abstractive_model(body.model)
        else:
            meta_alias, hybrid_extractive_alias, hybrid_abstractive_alias = services.resolve_hybrid_model(body.model)
            if hybrid_extractive_override:
                services.resolve_extractive_model(hybrid_extractive_override)
                hybrid_extractive_alias = hybrid_extractive_override
            if hybrid_abstractive_override:
                services.resolve_abstractive_model(hybrid_abstractive_override)
                hybrid_abstractive_alias = hybrid_abstractive_override
            if hybrid_extractive_override or hybrid_abstractive_override:
                meta_alias = f"hybrid:{hybrid_extractive_alias}+{hybrid_abstractive_alias}"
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
        elif body.type == "abstractive":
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
        else:
            summary = await asyncio.wait_for(
                asyncio.to_thread(
                    services.hybrid_summarize,
                    text,
                    length,
                    lang,
                    hybrid_extractive_alias,
                    hybrid_abstractive_alias,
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


def _file_error_http_status(code: str) -> int:
    if code in {"UNSUPPORTED_FILE_TYPE", "FILE_PARSE_ERROR", "EMPTY_EXTRACTED_TEXT", "TEXT_TOO_SHORT", "EMPTY_FILE"}:
        return 400
    if code == "PAYLOAD_TOO_LARGE":
        return 413
    return 503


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
    request: Request,
    _: None = Depends(verify_api_key),
    __: None = Depends(check_body_size),
) -> SummarizeResponse:
    result = await _run_summarize(body)
    optional_user = _extract_optional_user_from_request(request)
    if optional_user is not None:
        try:
            history.save_summary_history(
                user=optional_user,
                request_payload=body.model_dump(),
                summary=result.summary,
                model_meta=result.meta.model_dump(),
            )
        except Exception:
            logger.exception("Không thể lưu lịch sử tóm tắt.")
    return result


@app.post(
    f"{API_PREFIX}/summarize/file",
    response_model=SummarizeResponse,
    responses={
        400: {"model": ErrorResponse},
        401: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
        504: {"model": ErrorResponse},
    },
)
async def summarize_file(
    request: Request,
    file: UploadFile = File(...),
    type: str = Form(...),
    length: str = Form("medium"),
    language: str = Form("vi"),
    model: str | None = Form(None),
    hybridExtractiveModel: str | None = Form(None),
    hybridAbstractiveModel: str | None = Form(None),
    _: None = Depends(verify_api_key),
) -> SummarizeResponse:
    raw = await file.read()
    if len(raw) > MAX_BODY_BYTES:
        raise HTTPException(
            status_code=413,
            detail=_error_json(
                "PAYLOAD_TOO_LARGE",
                f"Body vượt quá {MAX_BODY_BYTES} byte.",
            ),
        )

    try:
        extracted = services.extract_text_from_document(
            file_bytes=raw,
            filename=file.filename or "",
            content_type=file.content_type or "",
        )
    except services.FileTextExtractionError as e:
        raise HTTPException(
            status_code=_file_error_http_status(e.code),
            detail=_error_json(e.code, e.message),
        ) from e

    try:
        body = SummarizeRequest(
            type=type.strip(),  # type: ignore[arg-type]
            text=extracted,
            length=length.strip(),  # type: ignore[arg-type]
            language=language.strip(),  # type: ignore[arg-type]
            model=(model.strip() if model else None),
            hybridExtractiveModel=(hybridExtractiveModel.strip() if hybridExtractiveModel else None),
            hybridAbstractiveModel=(hybridAbstractiveModel.strip() if hybridAbstractiveModel else None),
        )
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=_error_json("INVALID_BODY", f"Dữ liệu form không hợp lệ: {e!s}"),
        ) from e

    result = await _run_summarize(body)
    optional_user = _extract_optional_user_from_request(request)
    if optional_user is not None:
        try:
            history.save_summary_history(
                user=optional_user,
                request_payload={
                    **body.model_dump(),
                    "sourceType": "file",
                    "fileName": file.filename or "",
                    "contentType": file.content_type or "",
                },
                summary=result.summary,
                model_meta=result.meta.model_dump(),
            )
        except Exception:
            logger.exception("Không thể lưu lịch sử tóm tắt file.")
    return result


@app.post(
    f"{API_PREFIX}/evaluate/judge",
    response_model=EvaluateJudgeResponse,
    responses={
        400: {"model": ErrorResponse},
        401: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
        504: {"model": ErrorResponse},
    },
)
async def evaluate_judge(
    body: EvaluateJudgeRequest,
    _: None = Depends(verify_api_key),
    __: None = Depends(check_body_size),
) -> EvaluateJudgeResponse:
    if not body.generateReference:
        raise HTTPException(
            status_code=400,
            detail=_error_json("INVALID_BODY", "Hiện endpoint chỉ hỗ trợ generateReference=true."),
        )
    try:
        generated = await asyncio.wait_for(
            asyncio.to_thread(
                services.generate_reference_summary,
                body.source,
                body.targetLength,
                body.language,
                "gemma3-27b-api-v1",
            ),
            timeout=services.INFERENCE_TIMEOUT_SEC,
        )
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
            detail=_error_json("MODEL_UNAVAILABLE", f"Không thể sinh reference: {e!s}"),
        ) from e
    metric_payload: dict[str, Any] | None = None
    if body.candidateSummary and body.candidateSummary.strip():
        selected_metrics = list(body.metrics or ["rouge", "bleu"])
        try:
            metric_payload = await asyncio.wait_for(
                asyncio.to_thread(
                    services.evaluate_text,
                    str(generated["referenceSummary"]),
                    body.candidateSummary.strip(),
                    (body.language or "vi").strip() or "vi",
                    selected_metrics,
                ),
                timeout=services.INFERENCE_TIMEOUT_SEC,
            )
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
                detail=_error_json("MODEL_UNAVAILABLE", f"Không thể tính metrics: {e!s}"),
            ) from e
    return EvaluateJudgeResponse(
        referenceSummary=str(generated["referenceSummary"]),
        metrics=(metric_payload or {}).get("scores", {}),
        meta={
            "referenceModel": str(generated["referenceModel"]),
            "language": str(generated["language"]),
            "generatedAt": str(generated["generatedAt"]),
            "metricVersions": ((metric_payload or {}).get("meta") or {}).get("metricVersions", {}),
            "computedAt": ((metric_payload or {}).get("meta") or {}).get("computedAt"),
        },
    )


@app.post(
    f"{API_PREFIX}/auth/register",
    response_model=AuthResponse,
    responses={
        400: {"model": ErrorResponse},
        409: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
)
def auth_register(body: RegisterRequest, response: Response) -> AuthResponse:
    try:
        user = auth.register_user(body.email, body.password, body.fullName)
    except auth.AuthError as e:
        _raise_auth_http(e)
    tokens = TokenPair(**auth.build_token_pair(user))
    _set_auth_cookies(response, tokens)
    return AuthResponse(user=AuthUser(**user), tokens=tokens)


@app.post(
    f"{API_PREFIX}/auth/login",
    response_model=AuthResponse,
    responses={
        400: {"model": ErrorResponse},
        401: {"model": ErrorResponse},
        403: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
)
def auth_login(body: LoginRequest, response: Response) -> AuthResponse:
    try:
        user = auth.login_user(body.email, body.password)
    except auth.AuthError as e:
        _raise_auth_http(e)
    tokens = TokenPair(**auth.build_token_pair(user))
    _set_auth_cookies(response, tokens)
    return AuthResponse(user=AuthUser(**user), tokens=tokens)


@app.post(
    f"{API_PREFIX}/auth/refresh",
    response_model=TokenPair,
    responses={
        401: {"model": ErrorResponse},
        403: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
)
def auth_refresh(body: RefreshTokenRequest, request: Request, response: Response) -> TokenPair:
    refresh_token = (body.refreshToken or "").strip()
    if not refresh_token:
        refresh_token = (request.cookies.get(AUTH_COOKIE_REFRESH) or "").strip()
    if not refresh_token:
        raise HTTPException(
            status_code=401,
            detail=_error_json("UNAUTHORIZED", "Thiếu refresh token."),
        )
    try:
        tokens = TokenPair(**auth.refresh_access_token(refresh_token))
    except auth.AuthError as e:
        _raise_auth_http(e)
    _set_auth_cookies(response, tokens)
    return tokens


@app.get(
    f"{API_PREFIX}/auth/me",
    response_model=AuthUser,
    responses={
        401: {"model": ErrorResponse},
        403: {"model": ErrorResponse},
    },
)
def auth_me(current_user: AuthUser = Depends(get_current_user)) -> AuthUser:
    return current_user


@app.get(
    f"{API_PREFIX}/history/summaries",
    response_model=SummaryHistoryResponse,
    responses={
        401: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
)
def get_my_summary_history(
    current_user: AuthUser = Depends(get_current_user),
    limit: int = 20,
    skip: int = 0,
) -> SummaryHistoryResponse:
    try:
        out = history.list_user_summary_history(current_user.id, limit=limit, skip=skip)
    except auth.AuthError as e:
        _raise_auth_http(e)
    except Exception as e:
        raise HTTPException(
            status_code=503,
            detail=_error_json("DB_UNAVAILABLE", f"Không thể lấy lịch sử tóm tắt: {e!s}"),
        ) from e
    return SummaryHistoryResponse(**out)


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
