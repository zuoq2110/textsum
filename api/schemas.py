from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class SummarizeRequest(BaseModel):
    type: Literal["extractive", "abstractive"] = Field(
        ...,
        description='PhoBERT extractive hoặc Qwen abstractive',
    )
    text: str = Field(..., min_length=1)
    length: Literal["short", "medium", "long"] = "medium"
    language: Literal["vi", "en"] = Field(
        default="vi",
        description="Chỉ áp dụng khi type=abstractive; extractive có thể bỏ qua.",
    )
    model: Optional[str] = Field(
        default=None,
        description=(
            "ID model UI. Extractive: phobert-extractive-v1 (cosine), "
            "phobert-finance-extractive-v1 (PhoBERTSummarizer finance HF). "
            "Abstractive: qwen-abstractive-v1, qwen-abstractive-finance-v1, gemma3-27b-api-v1."
        ),
    )


class SummarizeMeta(BaseModel):
    type: Literal["extractive", "abstractive"]
    model: str
    length: str


class SummarizeResponse(BaseModel):
    summary: str
    meta: SummarizeMeta


class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorDetail


class FetchTextRequest(BaseModel):
    url: str = Field(..., min_length=1, description="http hoặc https, trang HTML bài viết.")


class FetchTextResponse(BaseModel):
    text: str


class RagIngestRequest(BaseModel):
    docId: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)
    chunkSize: int = Field(default=800, ge=100, le=4000)
    chunkOverlap: int = Field(default=120, ge=0, le=2000)
    embeddingModel: str = Field(default="bge-m3", min_length=1)
    collection: str = Field(default="textsum-default", min_length=1)


class RagIngestResponse(BaseModel):
    status: str
    docId: str
    chunks: int


class RagChunk(BaseModel):
    id: str
    text: str
    score: float
    source: str


class RagAskRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    question: str = Field(..., min_length=1)
    docId: Optional[str] = None
    collection: str = Field(default="textsum-default", min_length=1)
    topK: int = Field(default=4, ge=1, le=20)
    model: str = Field(
        default="qwen-abstractive-v1",
        min_length=1,
        description="qwen-abstractive-v1 | qwen-abstractive-finance-v1 | gemma3-…",
    )
    embeddingModel: str = Field(default="bge-m3", min_length=1)


class RagAskResponse(BaseModel):
    answer: str
    chunks: list[RagChunk]
