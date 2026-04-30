from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class RegisterRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=254)
    password: str = Field(..., min_length=8, max_length=128)
    fullName: str = Field(..., min_length=1, max_length=120)


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=254)
    password: str = Field(..., min_length=1, max_length=128)


class RefreshTokenRequest(BaseModel):
    refreshToken: Optional[str] = Field(default=None, min_length=10)


class AuthUser(BaseModel):
    id: str
    email: str
    fullName: str
    isActive: bool = True


class TokenPair(BaseModel):
    accessToken: str
    refreshToken: str
    tokenType: Literal["bearer"] = "bearer"
    expiresIn: int = Field(..., ge=1, description="Số giây hết hạn của access token.")


class AuthResponse(BaseModel):
    user: AuthUser
    tokens: TokenPair


class SummaryHistoryItem(BaseModel):
    id: str
    userId: str
    email: str
    request: dict
    result: dict
    createdAt: str


class SummaryHistoryResponse(BaseModel):
    items: list[SummaryHistoryItem]
    total: int
    limit: int
    skip: int


class SummarizeRequest(BaseModel):
    type: Literal["extractive", "abstractive", "hybrid"] = Field(
        ...,
        description='PhoBERT extractive hoặc Qwen abstractive hoặc hybrid 2-stage',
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
            "Abstractive: qwen-abstractive-v1, qwen-abstractive-finance-v1, gemma3-27b-api-v1. "
            "Hybrid: hybrid-phobert-qwen-finance-v1."
        ),
    )
    hybridExtractiveModel: Optional[str] = Field(
        default=None,
        description=(
            "Chỉ dùng cho type=hybrid. "
            "Override model extractive (alias extractive), ví dụ: "
            "phobert-extractive-v1 | phobert-finance-extractive-v1."
        ),
    )
    hybridAbstractiveModel: Optional[str] = Field(
        default=None,
        description=(
            "Chỉ dùng cho type=hybrid. "
            "Override model abstractive (alias abstractive), ví dụ: "
            "qwen-abstractive-v1 | qwen-abstractive-finance-v1 | gemma3-27b-api-v1."
        ),
    )


class SummarizeMeta(BaseModel):
    type: Literal["extractive", "abstractive", "hybrid"]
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


EvaluateMetricName = Literal["rouge", "bleu", "bertscore"]


class PRFScore(BaseModel):
    p: float
    r: float
    f: float


class EvaluateScores(BaseModel):
    rouge1: Optional[PRFScore] = None
    rouge2: Optional[PRFScore] = None
    rougeL: Optional[PRFScore] = None
    bleu: Optional[float] = None
    bertscore: Optional[PRFScore] = None


JudgeTargetLength = Literal["short", "medium", "long"]


class EvaluateJudgeRequest(BaseModel):
    source: str = Field(..., min_length=30, max_length=100000)
    candidateSummary: Optional[str] = Field(default=None, min_length=3, max_length=100000)
    language: str = Field(default="vi", min_length=2, max_length=10)
    targetLength: JudgeTargetLength = "medium"
    metrics: Optional[list[EvaluateMetricName]] = None
    generateReference: bool = True
    includeCritique: bool = False


class EvaluateJudgeMeta(BaseModel):
    referenceModel: str
    language: str
    generatedAt: str
    metricVersions: dict[str, str] = Field(default_factory=dict)
    computedAt: Optional[str] = None


class EvaluateJudgeResponse(BaseModel):
    referenceSummary: str
    metrics: EvaluateScores
    meta: EvaluateJudgeMeta
