from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

# Alias abstractive kèm quy mô tham số (~) — đồng bộ với api/services.py ABSTRACTIVE_MODEL_PARAM_HINTS.
_ABSTRACTIVE_MODELS_DOC = (
    "Abstractive (~ = ước lượng sau fine-tune): "
    "qwen2.5-0.5b-abstractive-v1 (~0.5B Qwen2.5 base); "
    "qwen2.5-3b-abstractive-finance-v1 (~3B Qwen2.5 + LoRA finance); "
    "llama3.2-3b-abstractive-finance-v1 (~3B Llama-3.2 + LoRA finance); "
    "qwen2.5-7b-abstractive-finance-v1 (~7B Qwen2.5 + LoRA finance); "
    "gemini-2.5-flash-lite-v1 (API cloud Gemini, không load local); "
    "gemini-3.1-flash-lite-v1 (API cloud Gemini 3.1 Flash Lite, không load local). "
    "Alias cũ: qwen-abstractive-v1, qwen-abstractive-finance-v1, llama3.2-abstractive-finance-v1, qwen7b-abstractive-finance-v1."
)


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
    role: Literal["user", "admin"] = "user"
    lastLoginAt: Optional[str] = None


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
            f"{_ABSTRACTIVE_MODELS_DOC} "
            "Hybrid: hybrid-phobert-qwen-finance-v1 (extractive PhoBERT finance → abstractive Qwen2.5-3B finance)."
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
            "qwen2.5-0.5b-abstractive-v1 (~0.5B) | qwen2.5-3b-abstractive-finance-v1 (~3B) | "
            "llama3.2-3b-abstractive-finance-v1 (~3B) | qwen2.5-7b-abstractive-finance-v1 (~7B) | "
            "gemini-2.5-flash-lite-v1 (API cloud) | "
            "gemini-3.1-flash-lite-v1 (API cloud Gemini 3.1 Flash Lite)."
        ),
    )
    includeSentiment: bool = Field(
        default=False,
        description=(
            "Nếu true: sau khi tóm tắt, gọi PhoBERT finance sentiment (HF) trên văn bản summary. "
            "Repo mặc định: PHOBERT_FINANCE_SENTIMENT_MODEL."
        ),
    )


class SummarizeMeta(BaseModel):
    type: Literal["extractive", "abstractive", "hybrid"]
    model: str
    length: str


class SummarySentiment(BaseModel):
    """Cảm xúc của bản tóm tắt (3 lớp: negative / neutral / positive)."""

    label: str = Field(..., description="Nhãn dự đoán (theo id2label của model HF).")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Xác suất softmax của nhãn được chọn.")
    scores: dict[str, float] = Field(
        ...,
        description="Xác suất theo từng nhãn (khóa là tên lớp từ model).",
    )
    model: str = Field(..., description="Repo Hugging Face dùng để suy luận.")


class SummarizeResponse(BaseModel):
    summary: str
    meta: SummarizeMeta
    sentiment: Optional[SummarySentiment] = Field(
        default=None,
        description="Chỉ có khi includeSentiment=true và suy luận thành công.",
    )


class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorDetail


class FetchTextRequest(BaseModel):
    url: str = Field(..., min_length=1, description="http hoặc https, trang HTML bài viết.")


class FetchTextResponse(BaseModel):
    text: str


TopicLabel = Literal[
    "bat_dong_san",
    "chung_khoan",
    "ngan_hang",
    "vang_ngoai_te",
    "tai_chinh_khac",
    "xa_hoi_khac",
]


class LinkAnalyzeRequest(BaseModel):
    urls: list[str] = Field(..., min_length=1, max_length=50)
    similarityThreshold: float = Field(default=0.6, ge=0.0, le=1.0)


class LinkAnalyzeItem(BaseModel):
    url: str
    textLength: int
    topic: TopicLabel
    isFinance: bool
    financeScore: float = Field(..., ge=0.0, le=1.0)


class LinkCluster(BaseModel):
    clusterId: int
    urlIndexes: list[int]
    avgSimilarity: float = Field(..., ge=0.0, le=1.0)
    topic: TopicLabel
    isFinance: bool
    correlationScore: float = Field(..., ge=0.0, le=100.0)


class LinkAnalyzeResponse(BaseModel):
    items: list[LinkAnalyzeItem]
    clusters: list[LinkCluster]
    overallCorrelationScore: float = Field(..., ge=0.0, le=100.0)
    warnings: list[str] = Field(default_factory=list)


class LinkSummarizeRequest(BaseModel):
    urls: list[str] = Field(..., min_length=1, max_length=50)
    similarityThreshold: float = Field(default=0.6, ge=0.0, le=1.0)
    mode: Literal["auto", "single-cluster", "multi-cluster"] = "auto"
    targetClusterIds: Optional[list[int]] = None
    type: Literal["extractive", "abstractive", "hybrid"] = "hybrid"
    length: Literal["short", "medium", "long"] = "medium"
    language: Literal["vi", "en"] = "vi"
    model: Optional[str] = None
    hybridExtractiveModel: Optional[str] = None
    hybridAbstractiveModel: Optional[str] = None
    includeSentiment: bool = False


class LinkSummaryItem(BaseModel):
    clusterId: int
    urlIndexes: list[int]
    topic: TopicLabel
    correlationScore: float = Field(..., ge=0.0, le=100.0)
    summary: str
    summaryMarked: Optional[str] = Field(
        default=None,
        description="Bản tóm tắt có marker [Lx] cho từng đoạn theo từng link trong cụm.",
    )
    markers: list[dict[str, object]] = Field(
        default_factory=list,
        description="Map marker -> link để FE hover hiển thị URL.",
    )
    segments: list[dict[str, object]] = Field(
        default_factory=list,
        description="Danh sách đoạn tóm tắt theo từng link trong cụm.",
    )
    meta: SummarizeMeta
    sentiment: Optional[SummarySentiment] = None


class LinkSummarizeResponse(BaseModel):
    analysis: LinkAnalyzeResponse
    summaries: list[LinkSummaryItem]
    warnings: list[str] = Field(default_factory=list)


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
        default="qwen2.5-0.5b-abstractive-v1",
        min_length=1,
        description=_ABSTRACTIVE_MODELS_DOC,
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


FactCheckStatus = Literal["pass", "warn", "fail"]
FactCheckVerdict = Literal["supported", "unsupported", "uncertain"]


class FactCheckRegexItem(BaseModel):
    text: str
    type: str
    normalized: str
    reason: Optional[str] = None


class FactCheckRegexResult(BaseModel):
    matched: list[FactCheckRegexItem] = Field(default_factory=list)
    unmatched: list[FactCheckRegexItem] = Field(default_factory=list)
    suspicious: list[FactCheckRegexItem] = Field(default_factory=list)
    sourceFactCount: int = 0
    summaryFactCount: int = 0


class FactCheckLlmItem(BaseModel):
    claim: str
    claimType: str = "other"
    verdict: FactCheckVerdict
    evidenceQuote: str = ""
    reason: str = ""


class FactCheckIssue(BaseModel):
    level: Literal["error", "warning"]
    source: Literal["regex", "llm"]
    message: str
    detail: str = ""


class FactCheckMeta(BaseModel):
    language: str
    useLlm: bool
    llmInvoked: bool = False
    llmResultCount: int = 0
    llmModel: Optional[str] = None
    llmApiModel: Optional[str] = Field(
        default=None,
        description="Tên model thực tế gửi lên Google API (vd gemini-3.1-flash-lite).",
    )
    checkedAt: str
    pipeline: Literal["regex", "regex+llm"]


class FactCheckRequest(BaseModel):
    source: str = Field(..., min_length=30, max_length=100000, description="Văn bản gốc.")
    summary: str = Field(..., min_length=3, max_length=100000, description="Bản tóm tắt cần hậu kiểm.")
    language: str = Field(default="vi", min_length=2, max_length=10)
    useLlm: bool = Field(
        default=True,
        description="Bật bước 2: LLM xác minh các claim nghi ngờ từ regex.",
    )
    model: str = Field(
        default="gemini-3.1-flash-lite-v1",
        description="Model Gemini API cho bước LLM.",
    )


class FactCheckResponse(BaseModel):
    status: FactCheckStatus
    regex: FactCheckRegexResult
    llmVerifications: Optional[list[FactCheckLlmItem]] = None
    issues: list[FactCheckIssue] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    meta: FactCheckMeta


# Admin schemas
class AdminDashboardStats(BaseModel):
    totalUsers: int
    totalSummaries: int
    todaySummaries: int
    activeUsers: int
    modelUsage: dict[str, int]


class AdminUserItem(BaseModel):
    id: str
    email: str
    fullName: str
    role: Literal["user", "admin"]
    isActive: bool
    createdAt: str
    lastLoginAt: Optional[str]
    summaryCount: int


class AdminUsersResponse(BaseModel):
    users: list[AdminUserItem]
    total: int
    limit: int
    offset: int


class AdminUpdateRoleRequest(BaseModel):
    role: Literal["user", "admin"]


class AdminUpdateRoleResponse(BaseModel):
    id: str
    role: str


class AdminUpdateStatusRequest(BaseModel):
    isActive: bool


class AdminUpdateStatusResponse(BaseModel):
    id: str
    isActive: bool


class AdminDeleteUserResponse(BaseModel):
    success: bool
    message: str


class AdminSummaryItem(BaseModel):
    id: str
    userId: str
    userName: str
    userEmail: str
    mode: str
    source: str
    summary: str
    wordCount: int
    createdAt: str


class AdminSummariesResponse(BaseModel):
    summaries: list[AdminSummaryItem]
    total: int
    stats: dict[str, int]


class AdminSummaryDetail(BaseModel):
    id: str
    userId: str
    user: dict[str, str]
    mode: str
    length: str
    lang: str
    source: str
    summary: str
    sentiment: Optional[dict[str, Any]]
    extractiveModelId: Optional[str]
    abstractiveModelId: Optional[str]
    wordCount: int
    createdAt: str


class AdminDeleteSummaryResponse(BaseModel):
    success: bool
    message: str


class AdminBulkDeleteRequest(BaseModel):
    summaryIds: list[str] = Field(..., min_length=1)


class AdminBulkDeleteResponse(BaseModel):
    success: bool
    deleted: int
    message: str


class AdminAnalyticsSummaryItem(BaseModel):
    date: str
    summaries: int
    users: int


class AdminAnalyticsSummariesResponse(BaseModel):
    data: list[AdminAnalyticsSummaryItem]


class AdminActivityItem(BaseModel):
    id: str
    type: Literal["user_registered", "user_login", "summary_created"]
    userId: str
    userName: str
    userEmail: str
    metadata: dict[str, Any]
    createdAt: str


class AdminActivitiesResponse(BaseModel):
    activities: list[AdminActivityItem]
    total: int
