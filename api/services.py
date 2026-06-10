"""
Tóm tắt extractive (PhoBERT từ Hugging Face) và abstractive (Qwen từ Hugging Face).
Routing checkpoint theo alias `model` (ID UI) → ID Hugging Face.
"""

from __future__ import annotations

import os
import re
import math
from datetime import datetime, timezone
from dataclasses import dataclass
from functools import lru_cache
from importlib import metadata
from io import BytesIO

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer
from peft import PeftConfig, PeftModel

from api.phobert_finance_extractive import run_finance_extractive_summarize

# --- Cấu hình môi trường ---
PHOBERT_MODEL_ID = os.environ.get("PHOBERT_MODEL", "vinai/phobert-base")
_ph_fin_raw = os.environ.get("PHOBERT_FINANCE_MODEL")
PHOBERT_FINANCE_REPO_ID = (
    "duong2110/phobert_finance_vi" if _ph_fin_raw is None else _ph_fin_raw.strip()
)
PHOBERT_FINANCE_SUBFOLDER = (
    os.environ.get("PHOBERT_FINANCE_SUBFOLDER") or "phobert_finance_summarizer"
).strip()
QWEN_MODEL_ID = os.environ.get("QWEN_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
# Repo PEFT cho alias qwen-abstractive-finance-v1 (để trống = tắt alias finance).
QWEN_FINANCE_ADAPTER_ID = (
    os.environ.get("QWEN_FINANCE_ADAPTER") or "duong2110/qwen2.5-3b-instruct-finance-adapter"
).strip()
LLAMA_FINANCE_ADAPTER_ID = (
    os.environ.get("LLAMA_FINANCE_ADAPTER")
    or "duong2110/llama3.2-3b-instruct-finance-adapter"
).strip()
QWEN7B_FINANCE_ADAPTER_ID = (
    os.environ.get("QWEN7B_FINANCE_ADAPTER")
    or "duong2110/qwen2.5-7b-instruct-finance-adapter"
).strip()
GEMINI_MODEL_ID = (
    os.environ.get("GEMINI_MODEL")
    or os.environ.get("GEMMA3_MODEL")
    or "gemini-3.1-flash-lite"
).strip()
GEMINI_31_FLASH_LITE_MODEL_ID = (
    os.environ.get("GEMINI_31_FLASH_LITE_MODEL")
    or os.environ.get("GEMINI_3_1_FLASH_LITE_MODEL")
    or "gemini-3.1-flash-lite"
).strip()
# Phân loại cảm xúc trên bản tóm tắt (SequenceClassification PhoBERT). Để trống = tắt tính năng.
_ph_sent_raw = os.environ.get("PHOBERT_FINANCE_SENTIMENT_MODEL")
PHOBERT_FINANCE_SENTIMENT_REPO = (
    "duong2110/phobert-finance-sentiment" if _ph_sent_raw is None else _ph_sent_raw.strip()
)
SENTIMENT_MAX_LENGTH = int(os.environ.get("SENTIMENT_MAX_LENGTH", "256"))
# Đồng bộ với train (scripts/train_phobert_sentiment.py) và hàm predict local.
FINANCE_SENTIMENT_ID2LABEL: dict[int, str] = {0: "negative", 1: "neutral", 2: "positive"}

META_PHOBERT = os.environ.get("META_MODEL_EXTRACTIVE", "phobert-extractive-v1")
META_PHOBERT_FINANCE = os.environ.get(
    "META_MODEL_EXTRACTIVE_FINANCE", "phobert-finance-extractive-v1"
)
META_QWEN = os.environ.get("META_MODEL_ABSTRACTIVE", "qwen2.5-0.5b-abstractive-v1")
META_QWEN_FINANCE = os.environ.get(
    "META_MODEL_ABSTRACTIVE_FINANCE", "qwen2.5-3b-abstractive-finance-v1"
)
META_LLAMA_FINANCE = os.environ.get(
    "META_MODEL_ABSTRACTIVE_LLAMA_FINANCE", "llama3.2-3b-abstractive-finance-v1"
)
META_QWEN7B_FINANCE = os.environ.get(
    "META_MODEL_ABSTRACTIVE_QWEN7B_FINANCE", "qwen2.5-7b-abstractive-finance-v1"
)

# Mô tả alias abstractive cho OpenAPI / FE (tham số ~ ước lượng sau fine-tune LoRA).
ABSTRACTIVE_MODEL_PARAM_HINTS: dict[str, str] = {
    "qwen2.5-0.5b-abstractive-v1": "~0.5B (Qwen2.5-0.5B-Instruct, local HF)",
    "qwen2.5-3b-abstractive-finance-v1": "~3B (Qwen2.5-3B-Instruct + LoRA finance)",
    "llama3.2-3b-abstractive-finance-v1": "~3B (Llama-3.2-3B-Instruct + LoRA finance)",
    "qwen2.5-7b-abstractive-finance-v1": "~7B (Qwen2.5-7B-Instruct + LoRA finance)",
    "gemini-2.5-flash-lite-v1": "API cloud (Google Gemini 2.5 Flash Lite, không load local)",
    "gemini-3.1-flash-lite-v1": "API cloud (Google Gemini 3.1 Flash Lite, không load local)",
    # Alias cũ (deprecated) — vẫn resolve, không liệt kê riêng trong hint.
    "qwen-abstractive-v1": "~0.5B (alias cũ → qwen2.5-0.5b-abstractive-v1)",
    "qwen-abstractive-finance-v1": "~3B (alias cũ → qwen2.5-3b-abstractive-finance-v1)",
    "llama3.2-abstractive-finance-v1": "~3B (alias cũ → llama3.2-3b-abstractive-finance-v1)",
    "qwen7b-abstractive-finance-v1": "~7B (alias cũ → qwen2.5-7b-abstractive-finance-v1)",
}
META_GEMINI = os.environ.get(
    "META_MODEL_ABSTRACTIVE_GEMINI",
    os.environ.get("META_MODEL_ABSTRACTIVE_GEMMA3", "gemini-3.1-flash-lite-v1"),
)
META_HYBRID = os.environ.get("META_MODEL_HYBRID", "hybrid-phobert-qwen-finance-v1")
GOOGLE_API_KEY = (os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY") or "").strip()

MIN_INPUT_CHARS = int(os.environ.get("MIN_INPUT_CHARS", "80"))
MAX_INPUT_CHARS = int(os.environ.get("MAX_INPUT_CHARS", "48000"))

# Số câu chọn (extractive): (min, max) theo length
LENGTH_SENT_BOUNDS: dict[str, tuple[int, int]] = {
    "short": (2, 3),
    "medium": (3, 5),
    "long": (5, 8),
}

# max_new_tokens cho Qwen
LENGTH_MAX_NEW_TOKENS: dict[str, int] = {
    "short": 128,
    "medium": 256,
    "long": 512,
}

INFERENCE_TIMEOUT_SEC = float(os.environ.get("INFERENCE_TIMEOUT_SEC", "300"))
RAG_EMBEDDING_TIMEOUT_SEC = float(os.environ.get("RAG_EMBEDDING_TIMEOUT_SEC", "20"))
RAG_SEARCH_TIMEOUT_SEC = float(os.environ.get("RAG_SEARCH_TIMEOUT_SEC", "10"))


@dataclass
class Chunk:
    id: str
    text: str
    source: str
    chunk_index: int
    offset_start: int
    offset_end: int


@dataclass
class ChunkRef:
    id: str
    text: str
    score: float
    source: str


_VECTOR_DIM = 128
_VECTOR_STORE: dict[str, dict[str, list[tuple[Chunk, list[float]]]]] = {}


class FileTextExtractionError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _extractive_alias_map() -> dict[str, tuple[str, str]]:
    """
    Mỗi alias → (hf_model_id hoặc repo checkpoint, backend).
    backend: cosine | finance_nn
    """
    hf = PHOBERT_MODEL_ID
    m: dict[str, tuple[str, str]] = {
        "phobert-extractive-v1": (hf, "cosine"),
    }
    m[META_PHOBERT] = (hf, "cosine")
    if PHOBERT_FINANCE_REPO_ID:
        m["phobert-finance-extractive-v1"] = (PHOBERT_FINANCE_REPO_ID, "finance_nn")
        m[META_PHOBERT_FINANCE] = (PHOBERT_FINANCE_REPO_ID, "finance_nn")
    return m


def _abstractive_alias_map() -> dict[str, tuple[str, str]]:
    """
    Mỗi alias → (hf_model_id, qwen_adapter_id).
    Qwen: adapter rỗng = chỉ load hf_model_id; có adapter = base từ PeftConfig + LoRA.
    Gemini (Google API): dùng hf_model_id (= tên model Gemini), adapter luôn rỗng.
    """
    qwen_hf = QWEN_MODEL_ID
    gemini_hf = GEMINI_MODEL_ID
    m: dict[str, tuple[str, str]] = {
        "qwen2.5-0.5b-abstractive-v1": (qwen_hf, ""),
        "qwen-abstractive-v1": (qwen_hf, ""),  # deprecated → dùng qwen2.5-0.5b-abstractive-v1
        "gemini-2.5-flash-lite-v1": (gemini_hf, ""),
        "gemini-3.1-flash-lite-v1": (GEMINI_31_FLASH_LITE_MODEL_ID, ""),
        # Cho phép gọi trực tiếp bằng tên model Google (tiện cho FE / debug).
        "gemini-2.5-flash-lite": (gemini_hf, ""),
        "gemini-3.1-flash-lite": (GEMINI_31_FLASH_LITE_MODEL_ID, ""),
        # Aliases cũ (deprecated) — vẫn map sang Gemini 2.5 Flash Lite để tương thích ngược.
        "gemma3-abstractive-v1": (gemini_hf, ""),
        "gemma3-27b-api-v1": (gemini_hf, ""),
    }
    m[META_QWEN] = (qwen_hf, "")
    m[META_GEMINI] = (gemini_hf, "")
    # Alias trùng với GEMINI_MODEL_ID (cho phép set GEMINI_MODEL=... và gọi bằng tên đó).
    if gemini_hf and gemini_hf not in m:
        m[gemini_hf] = (gemini_hf, "")
    if GEMINI_31_FLASH_LITE_MODEL_ID and GEMINI_31_FLASH_LITE_MODEL_ID not in m:
        m[GEMINI_31_FLASH_LITE_MODEL_ID] = (GEMINI_31_FLASH_LITE_MODEL_ID, "")
    fin_ad = QWEN_FINANCE_ADAPTER_ID
    if fin_ad:
        fin_entry = ("", fin_ad)
        m["qwen2.5-3b-abstractive-finance-v1"] = fin_entry
        m["qwen-abstractive-finance-v1"] = fin_entry  # deprecated
        m[META_QWEN_FINANCE] = fin_entry
    llama_ad = LLAMA_FINANCE_ADAPTER_ID
    if llama_ad:
        llama_entry = ("", llama_ad)
        m["llama3.2-3b-abstractive-finance-v1"] = llama_entry
        m["llama3.2-abstractive-finance-v1"] = llama_entry  # deprecated
        m[META_LLAMA_FINANCE] = llama_entry
    qwen7b_ad = QWEN7B_FINANCE_ADAPTER_ID
    if qwen7b_ad:
        qwen7b_entry = ("", qwen7b_ad)
        m["qwen2.5-7b-abstractive-finance-v1"] = qwen7b_entry
        m["qwen7b-abstractive-finance-v1"] = qwen7b_entry  # deprecated
        m[META_QWEN7B_FINANCE] = qwen7b_entry
    return m


def abstractive_model_options_doc() -> str:
    """Chuỗi mô tả alias abstractive kèm quy mô tham số, dùng trong OpenAPI."""
    lines: list[str] = []
    for alias in sorted(_abstractive_alias_map().keys()):
        hint = ABSTRACTIVE_MODEL_PARAM_HINTS.get(alias)
        if hint:
            lines.append(f"{alias} ({hint})")
        elif alias.startswith("gemma") or alias in {
            "gemini-2.5-flash-lite",
            "gemini-3.1-flash-lite",
        }:
            continue
        else:
            lines.append(alias)
    return "; ".join(lines)


def resolve_extractive_model(model: str | None) -> tuple[str, str, str]:
    """Trả về (alias UI, huggingface_model_id hoặc repo finance, extractive_backend)."""
    alias = META_PHOBERT if model is None or not model.strip() else model.strip()
    m = _extractive_alias_map()
    if alias not in m:
        raise KeyError(alias)
    hf_id, backend = m[alias]
    return alias, hf_id, backend


def resolve_abstractive_model(model: str | None) -> tuple[str, str, str]:
    """Trả về (alias UI, huggingface_model_id, qwen_adapter_id)."""
    alias = META_QWEN if model is None or not model.strip() else model.strip()
    m = _abstractive_alias_map()
    if alias not in m:
        raise KeyError(alias)
    hf_id, ad = m[alias]
    return alias, hf_id, ad


def _hybrid_alias_map() -> dict[str, tuple[str, str]]:
    """
    Mỗi alias hybrid -> (extractive_alias, abstractive_alias).
    extractive_alias và abstractive_alias sẽ được resolve tiếp theo map tương ứng.
    """
    m: dict[str, tuple[str, str]] = {
        "hybrid-phobert-qwen-finance-v1": (
            "phobert-finance-extractive-v1",
            "qwen2.5-3b-abstractive-finance-v1",
        ),
    }
    m[META_HYBRID] = m["hybrid-phobert-qwen-finance-v1"]
    return m


def resolve_hybrid_model(model: str | None) -> tuple[str, str, str]:
    """Trả về (alias UI, extractive_alias, abstractive_alias)."""
    alias = META_HYBRID if model is None or not model.strip() else model.strip()
    m = _hybrid_alias_map()
    if alias not in m:
        raise KeyError(alias)
    extractive_alias, abstractive_alias = m[alias]
    return alias, extractive_alias, abstractive_alias


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@lru_cache(maxsize=8)
def _load_phobert(hf_model_id: str):
    device = _device()
    tokenizer = AutoTokenizer.from_pretrained(hf_model_id)
    model = AutoModel.from_pretrained(hf_model_id)
    model.eval()
    model.to(device)
    return tokenizer, model, device


@lru_cache(maxsize=4)
def _load_finance_sentiment(hf_model_id: str):
    """PhoBERT / HF sequence classification cho sentiment tài chính (3 lớp)."""
    device = _device()
    tokenizer = AutoTokenizer.from_pretrained(hf_model_id, use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained(hf_model_id)
    model.eval()
    model.to(device)
    return tokenizer, model, device


def classify_summary_sentiment(summary_text: str) -> dict[str, float | str | dict[str, float]]:
    """
    Trả về dict có khóa: label, confidence, scores, model.
    Ném ValueError nếu chưa cấu hình repo hoặc summary rỗng.
    """
    repo = PHOBERT_FINANCE_SENTIMENT_REPO
    if not repo:
        raise ValueError("PHOBERT_FINANCE_SENTIMENT_MODEL đang trống — tắt phân tích sentiment.")
    text = (summary_text or "").strip()
    if not text:
        raise ValueError("Bản tóm tắt rỗng, không thể phân loại cảm xúc.")

    tokenizer, model, device = _load_finance_sentiment(repo)
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=SENTIMENT_MAX_LENGTH,
        padding=True,
    ).to(device)
    with torch.no_grad():
        outputs = model(**inputs)

    logits = outputs.logits
    pred_id = int(torch.argmax(logits, dim=1).item())

    probs_t = F.softmax(logits, dim=-1).squeeze(0)
    probs = probs_t.cpu().tolist()

    label = FINANCE_SENTIMENT_ID2LABEL.get(pred_id, f"class_{pred_id}")
    scores: dict[str, float] = {
        FINANCE_SENTIMENT_ID2LABEL.get(i, str(i)): float(p) for i, p in enumerate(probs)
    }

    return {
        "label": label,
        "confidence": float(probs[pred_id]) if pred_id < len(probs) else 0.0,
        "scores": scores,
        "model": repo,
    }


@lru_cache(maxsize=8)
def _load_qwen(hf_model_id: str, adapter_id: str):
    """
    hf_model_id: ID HF dùng khi không có adapter (alias qwen → QWEN_MODEL).
    adapter_id: repo adapter PEFT; nếu khác rỗng thì base lấy từ adapter_config (base_model_name_or_path).
    """
    adapter_id = adapter_id or ""
    device = _device()
    if adapter_id:
        base_id = PeftConfig.from_pretrained(adapter_id).base_model_name_or_path
        tokenizer_src = adapter_id
    else:
        base_id = hf_model_id
        tokenizer_src = hf_model_id

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_src, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    base = AutoModelForCausalLM.from_pretrained(
        base_id,
        trust_remote_code=True,
        torch_dtype=dtype,
    )
    model = PeftModel.from_pretrained(base, adapter_id) if adapter_id else base
    model.eval()
    model.to(device)
    return tokenizer, model, device


def split_sentences(text: str) -> list[str]:
    """Tách câu đơn giản (tiếng Việt / Latin): theo . ! ? và xuống dòng."""
    t = text.strip()
    if not t:
        return []
    chunks = re.split(r"(?<=[.!?…])\s+|\n+", t)
    return [c.strip() for c in chunks if c.strip()]


def extractive_summarize(
    text: str,
    length: str,
    hf_model_id: str,
    extractive_backend: str = "cosine",
) -> str:
    """Extractive: cosine trên encoder PhoBERT, hoặc mạng PhoBERTSummarizer finance (HF)."""
    if extractive_backend == "finance_nn":
        return run_finance_extractive_summarize(
            text,
            length,
            hf_model_id,
            LENGTH_SENT_BOUNDS,
            subfolder=PHOBERT_FINANCE_SUBFOLDER,
        )

    tokenizer, model, device = _load_phobert(hf_model_id)
    sents = split_sentences(text)
    if len(sents) < 2:
        return text.strip()[:500].strip()

    lo, hi = LENGTH_SENT_BOUNDS.get(length, (3, 5))
    k = min(len(sents), max(lo, min(hi, len(sents))))

    embs: list[torch.Tensor] = []
    for s in sents:
        inputs = tokenizer(
            s,
            return_tensors="pt",
            truncation=True,
            max_length=256,
            padding=True,
        ).to(device)
        with torch.no_grad():
            out = model(**inputs)
        cls = out.last_hidden_state[:, 0, :].squeeze(0)
        embs.append(cls)

    stack = torch.stack(embs, dim=0)
    doc_mean = stack.mean(dim=0, keepdim=True)
    scores = F.cosine_similarity(stack, doc_mean.expand_as(stack), dim=1)

    order_by_score = scores.argsort(descending=True)
    top_idx = set(order_by_score[:k].tolist())
    selected = [sents[i] for i in range(len(sents)) if i in top_idx]
    return " ".join(selected)


def _build_abstractive_prompt(text: str, length: str, language: str) -> str:
    if language == "en":
        length_hint = {
            "short": "very brief",
            "medium": "moderate length",
            "long": "detailed",
        }.get(length, "moderate length")
        return (
            f"Summarize the following text in English ({length_hint}). "
            f"Output only the summary, no preamble:\n\n{text}"
        )
    length_hint = {
        "short": "rất ngắn",
        "medium": "vừa phải",
        "long": "đầy đủ hơn",
    }.get(length, "vừa phải")
    return (
        f"Hãy tóm tắt văn bản sau bằng tiếng Việt ({length_hint}). "
        f"Chỉ trả lời phần tóm tắt, không giải thích thêm:\n\n{text}"
    )


def abstractive_summarize(
    text: str,
    length: str,
    language: str,
    hf_model_id: str,
    qwen_adapter_id: str = "",
) -> str:
    user_content = _build_abstractive_prompt(text, length, language)
    max_new = LENGTH_MAX_NEW_TOKENS.get(length, 256)
    if _is_google_api_model(hf_model_id):
        raw = _run_google_genai_generation(
            user_content,
            hf_model_id,
            max_output_tokens=max_new,
        )
    else:
        tokenizer, model, device = _load_qwen(hf_model_id, qwen_adapter_id)
        raw = _run_qwen_generation(tokenizer, model, device, user_content, max_new_tokens=max_new)
    return raw


def hybrid_summarize(
    text: str,
    length: str,
    language: str,
    extractive_alias: str,
    abstractive_alias: str,
) -> str:
    """
    Hybrid 2-stage:
    1) PhoBERT extractive lấy ý chính.
    2) SLM abstractive viết lại thành bản tóm tắt mạch lạc.
    """
    _e_alias, e_hf_id, e_backend = resolve_extractive_model(extractive_alias)
    stage1 = extractive_summarize(text, length, e_hf_id, e_backend).strip()
    pivot = stage1 if len(stage1) >= 40 else text

    _a_alias, a_hf_id, a_adapter = resolve_abstractive_model(abstractive_alias)
    return abstractive_summarize(pivot, length, language, a_hf_id, a_adapter).strip()


def validate_input_text(text: str) -> tuple[str, str | None]:
    """
    Trả về (text_sạch, mã_lỗi hoặc None).
    Mã: TEXT_TOO_SHORT, TEXT_TOO_LONG
    """
    t = text.strip()
    if len(t) < MIN_INPUT_CHARS:
        return t, "TEXT_TOO_SHORT"
    if len(t) > MAX_INPUT_CHARS:
        return t, "TEXT_TOO_LONG"
    return t, None


def extract_text_from_document(file_bytes: bytes, filename: str, content_type: str = "") -> str:
    name = (filename or "").strip().lower()
    mime = (content_type or "").strip().lower()
    if not file_bytes:
        raise FileTextExtractionError("EMPTY_FILE", "File rỗng.")

    if name.endswith(".pdf") or mime == "application/pdf":
        return _extract_text_from_pdf(file_bytes)

    docx_mimes = {
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/msword",
    }
    if name.endswith(".docx") or mime in docx_mimes:
        return _extract_text_from_docx(file_bytes)

    txt_mimes = {
        "text/plain",
        "application/octet-stream",
    }
    if name.endswith(".txt") or mime in txt_mimes:
        return _extract_text_from_txt(file_bytes)

    raise FileTextExtractionError(
        "UNSUPPORTED_FILE_TYPE",
        "Chỉ hỗ trợ file PDF, Word (.docx) hoặc TXT (.txt).",
    )


def _extract_text_from_pdf(file_bytes: bytes) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as e:
        raise FileTextExtractionError(
            "MISSING_DEPENDENCY",
            "Thiếu thư viện pypdf để đọc PDF.",
        ) from e

    try:
        reader = PdfReader(BytesIO(file_bytes))
        pages = [((p.extract_text() or "").strip()) for p in reader.pages]
        text = "\n".join([p for p in pages if p]).strip()
    except Exception as e:
        raise FileTextExtractionError("FILE_PARSE_ERROR", f"Không đọc được nội dung PDF: {e!s}") from e
    if not text:
        raise FileTextExtractionError("EMPTY_EXTRACTED_TEXT", "Không trích xuất được nội dung từ PDF.")
    return text


def _extract_text_from_docx(file_bytes: bytes) -> str:
    try:
        from docx import Document
    except ImportError as e:
        raise FileTextExtractionError(
            "MISSING_DEPENDENCY",
            "Thiếu thư viện python-docx để đọc Word.",
        ) from e

    try:
        doc = Document(BytesIO(file_bytes))
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text and p.text.strip()]
        text = "\n".join(paragraphs).strip()
    except Exception as e:
        raise FileTextExtractionError("FILE_PARSE_ERROR", f"Không đọc được nội dung Word: {e!s}") from e
    if not text:
        raise FileTextExtractionError("EMPTY_EXTRACTED_TEXT", "Không trích xuất được nội dung từ Word.")
    return text


def _extract_text_from_txt(file_bytes: bytes) -> str:
    candidate_encodings = ("utf-8", "utf-8-sig", "cp1258", "latin-1")
    decoded = ""
    for enc in candidate_encodings:
        try:
            decoded = file_bytes.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if not decoded:
        raise FileTextExtractionError("FILE_PARSE_ERROR", "Không giải mã được nội dung TXT.")
    text = decoded.strip()
    if not text:
        raise FileTextExtractionError("EMPTY_EXTRACTED_TEXT", "Không trích xuất được nội dung từ TXT.")
    return text


def _norm_text(t: str) -> str:
    return " ".join(t.split())


def _tokenize_for_embed(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def _hash_embedding(text: str, dim: int = _VECTOR_DIM) -> list[float]:
    vec = [0.0] * dim
    for tok in _tokenize_for_embed(text):
        bucket = hash(tok) % dim
        vec[bucket] += 1.0
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        return vec
    return [v / norm for v in vec]


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b:
        return 0.0
    return float(sum(x * y for x, y in zip(a, b)))


_TOPIC_KEYWORDS: dict[str, tuple[str, ...]] = {
    "bat_dong_san": ("bất động sản", "nhà đất", "dự án", "chung cư", "đất nền"),
    "chung_khoan": ("chứng khoán", "cổ phiếu", "vn-index", "hose", "hastc", "upcom"),
    "ngan_hang": ("ngân hàng", "lãi suất", "tín dụng", "nợ xấu", "thanh khoản"),
    "vang_ngoai_te": ("giá vàng", "vàng sjc", "usd", "tỷ giá", "ngoại tệ", "usd/vnd"),
    "tai_chinh_khac": ("trái phiếu", "lạm phát", "cpi", "tài chính", "doanh thu", "lợi nhuận"),
}

_FINANCE_STRONG_KEYWORDS: tuple[str, ...] = (
    "chứng khoán",
    "cổ phiếu",
    "vn-index",
    "ngân hàng",
    "lãi suất",
    "tín dụng",
    "nợ xấu",
    "tỷ giá",
    "usd/vnd",
    "trái phiếu",
    "bất động sản",
    "đất nền",
)

_NON_FINANCE_HINTS: tuple[str, ...] = (
    "du lịch",
    "thể thao",
    "bóng đá",
    "u17",
    "giải đấu",
    "điểm đến",
    "lễ hội",
    "khách du lịch",
    "ẩm thực",
    "giải trí",
)


def classify_topic(text: str, url: str | None = None) -> dict[str, object]:
    lowered = (text or "").lower()
    url_low = (url or "").lower()
    topic_scores: dict[str, int] = {k: 0 for k in _TOPIC_KEYWORDS}
    for topic, kws in _TOPIC_KEYWORDS.items():
        for kw in kws:
            if kw in lowered:
                topic_scores[topic] += 1
    best_topic = max(topic_scores, key=topic_scores.get) if topic_scores else "xa_hoi_khac"
    best_score = topic_scores.get(best_topic, 0)
    total_hits = sum(topic_scores.values())
    if best_score <= 0:
        return {"topic": "xa_hoi_khac", "isFinance": False, "financeScore": 0.0}

    strong_finance_hits = sum(1 for kw in _FINANCE_STRONG_KEYWORDS if kw in lowered)
    non_finance_hits = sum(1 for kw in _NON_FINANCE_HINTS if kw in lowered)
    non_finance_url_hits = sum(
        1
        for seg in ("/du-lich/", "/the-thao/", "/giao-duc/", "/van-hoa/", "/giai-tri/", "/doi-song/")
        if seg in url_low
    )

    # Nếu URL đã chỉ rõ chuyên mục phi tài chính thì ưu tiên loại trừ,
    # trừ trường hợp nội dung có quá nhiều tín hiệu tài chính mạnh.
    if non_finance_url_hits >= 1 and strong_finance_hits < 2:
        return {"topic": "xa_hoi_khac", "isFinance": False, "financeScore": 0.0}

    # Chỉ coi là tài chính khi có đủ tín hiệu "đặc thù tài chính";
    # tránh false positive với bài du lịch/xã hội có từ "doanh thu", "thị trường", ...
    is_finance = (
        best_topic != "xa_hoi_khac"
        and (strong_finance_hits >= 1 or best_score >= 2)
        and not ((non_finance_hits + non_finance_url_hits) >= 2 and strong_finance_hits == 0)
    )
    if not is_finance:
        return {"topic": "xa_hoi_khac", "isFinance": False, "financeScore": 0.0}

    finance_score = float(best_score / max(1, total_hits + non_finance_hits))
    return {"topic": best_topic, "isFinance": is_finance, "financeScore": min(1.0, finance_score)}


def _cluster_by_similarity(
    vectors: list[list[float]],
    threshold: float,
    topics: list[str] | None = None,
    is_finance_flags: list[bool] | None = None,
) -> list[list[int]]:
    n = len(vectors)
    if n == 0:
        return []
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        for j in range(i + 1, n):
            # Chặn gộp cụm giữa bài tài chính và ngoài tài chính.
            if is_finance_flags is not None and is_finance_flags[i] != is_finance_flags[j]:
                continue

            pair_threshold = threshold
            # Cùng hệ tài chính nhưng khác topic thì siết ngưỡng chặt hơn để tránh "râu ông nọ cắm cằm bà kia".
            if topics is not None and topics[i] != topics[j]:
                pair_threshold = min(0.95, threshold + 0.15)

            if _cosine(vectors[i], vectors[j]) >= pair_threshold:
                union(i, j)

    groups: dict[int, list[int]] = {}
    for i in range(n):
        root = find(i)
        groups.setdefault(root, []).append(i)
    return sorted(groups.values(), key=lambda g: (-len(g), g[0]))


def analyze_link_documents(
    docs: list[dict[str, str]],
    similarity_threshold: float = 0.6,
) -> dict[str, object]:
    items: list[dict[str, object]] = []
    vectors: list[list[float]] = []
    for d in docs:
        text = (d.get("text") or "").strip()
        topic_out = classify_topic(text, url=str(d.get("url") or ""))
        items.append(
            {
                "url": str(d.get("url") or ""),
                "textLength": len(text),
                "topic": str(topic_out["topic"]),
                "isFinance": bool(topic_out["isFinance"]),
                "financeScore": float(topic_out["financeScore"]),
            }
        )
        vectors.append(_hash_embedding(text))

    n = len(vectors)
    pair_scores: list[float] = []
    for i in range(n):
        for j in range(i + 1, n):
            pair_scores.append(max(0.0, min(1.0, _cosine(vectors[i], vectors[j]))))
    overall = (sum(pair_scores) / len(pair_scores) * 100.0) if pair_scores else 100.0

    topics = [str(it["topic"]) for it in items]
    is_finance_flags = [bool(it["isFinance"]) for it in items]
    raw_clusters = _cluster_by_similarity(
        vectors,
        similarity_threshold,
        topics=topics,
        is_finance_flags=is_finance_flags,
    )
    clusters: list[dict[str, object]] = []
    warnings: list[str] = []
    for cid, idxs in enumerate(raw_clusters):
        local_scores: list[float] = []
        for i in range(len(idxs)):
            for j in range(i + 1, len(idxs)):
                local_scores.append(max(0.0, min(1.0, _cosine(vectors[idxs[i]], vectors[idxs[j]]))))
        avg_sim = sum(local_scores) / len(local_scores) if local_scores else 1.0

        topic_counter: dict[str, int] = {}
        for idx in idxs:
            tp = str(items[idx]["topic"])
            topic_counter[tp] = topic_counter.get(tp, 0) + 1
        cluster_topic = max(topic_counter, key=topic_counter.get) if topic_counter else "xa_hoi_khac"
        is_finance = cluster_topic != "xa_hoi_khac"
        if not is_finance:
            warnings.append(f"Cụm {cid} có nội dung ngoài tài chính.")
        clusters.append(
            {
                "clusterId": cid,
                "urlIndexes": idxs,
                "avgSimilarity": float(avg_sim),
                "topic": cluster_topic,
                "isFinance": is_finance,
                "correlationScore": float(avg_sim * 100.0),
            }
        )

    if len(clusters) > 1:
        warnings.append("Nội dung không đồng nhất, hệ thống đã tách thành nhiều cụm.")

    return {
        "items": items,
        "clusters": clusters,
        "overallCorrelationScore": float(max(0.0, min(100.0, overall))),
        "warnings": warnings,
    }


def split_into_chunks(text: str, chunk_size: int, overlap: int) -> list[dict[str, int | str]]:
    if chunk_size <= 0:
        return []
    if overlap >= chunk_size:
        overlap = max(0, chunk_size // 5)

    clean = _norm_text(text)
    if not clean:
        return []

    # Cắt theo đơn vị "từ" để tránh đứt đôi từ/cụm.
    words = clean.split(" ")
    if not words:
        return []

    # Quy đổi ngưỡng ký tự -> số từ mục tiêu, dùng độ dài từ trung bình.
    avg_word_len = max(1.0, sum(len(w) for w in words) / len(words))
    chars_per_word = avg_word_len + 1.0  # +1 cho khoảng trắng
    words_per_chunk = max(20, int(chunk_size / chars_per_word))
    overlap_words = max(0, int(overlap / chars_per_word))
    if overlap_words >= words_per_chunk:
        overlap_words = max(1, words_per_chunk // 4)

    chunks: list[dict[str, int | str]] = []
    idx = 0
    start_w = 0
    step_w = max(1, words_per_chunk - overlap_words)
    total_w = len(words)

    while start_w < total_w:
        end_w = min(total_w, start_w + words_per_chunk)

        # Ưu tiên kết thúc ở ranh giới câu gần cuối chunk.
        if end_w < total_w:
            best_end = end_w
            search_from = max(start_w + 1, end_w - 12)
            for i in range(end_w - 1, search_from - 1, -1):
                token = words[i].rstrip("\"')]}").strip()
                if token.endswith((".", "!", "?", "…", ":", ";")):
                    best_end = i + 1
                    break
            end_w = max(start_w + 1, best_end)

        piece_words = words[start_w:end_w]
        piece = " ".join(piece_words).strip()
        if piece:
            # offsetStart/offsetEnd tương đối theo chuỗi clean để giữ metadata contract.
            offset_start = len(" ".join(words[:start_w])) + (1 if start_w > 0 else 0)
            offset_end = offset_start + len(piece)
            chunks.append(
                {
                    "chunkIndex": idx,
                    "offsetStart": offset_start,
                    "offsetEnd": offset_end,
                    "text": piece,
                }
            )
            idx += 1

        if end_w >= total_w:
            break
        start_w += step_w

    return chunks


def embed_chunks(chunks: list[dict[str, int | str]], embedding_model: str) -> list[list[float]]:
    _ = embedding_model
    return [_hash_embedding(str(c["text"])) for c in chunks]


def upsert_vectors(
    collection: str,
    doc_id: str,
    chunks: list[dict[str, int | str]],
    vectors: list[list[float]],
) -> int:
    if collection not in _VECTOR_STORE:
        _VECTOR_STORE[collection] = {}
    doc_vectors: list[tuple[Chunk, list[float]]] = []
    for c, v in zip(chunks, vectors):
        chunk_index = int(c["chunkIndex"])
        chunk = Chunk(
            id=f"{doc_id}#{chunk_index}",
            text=str(c["text"]),
            source=doc_id,
            chunk_index=chunk_index,
            offset_start=int(c["offsetStart"]),
            offset_end=int(c["offsetEnd"]),
        )
        doc_vectors.append((chunk, v))
    _VECTOR_STORE[collection][doc_id] = doc_vectors
    return len(doc_vectors)


def ingest_document(payload: dict[str, object]) -> dict[str, object]:
    doc_id = str(payload["docId"])
    text = str(payload["text"])
    chunk_size = int(payload["chunkSize"])
    chunk_overlap = int(payload["chunkOverlap"])
    embedding_model = str(payload["embeddingModel"])
    collection = str(payload["collection"])

    chunks = split_into_chunks(text, chunk_size, chunk_overlap)
    vectors = embed_chunks(chunks, embedding_model)
    count = upsert_vectors(collection, doc_id, chunks, vectors)
    return {"status": "ok", "docId": doc_id, "chunks": count}


def embed_query(question: str, embedding_model: str) -> list[float]:
    _ = embedding_model
    return _hash_embedding(question)


def search_similar_chunks(
    collection: str,
    query_vec: list[float],
    top_k: int,
    doc_id: str | None = None,
) -> list[ChunkRef]:
    bucket = _VECTOR_STORE.get(collection, {})
    items: list[tuple[Chunk, list[float]]] = []
    if doc_id:
        items.extend(bucket.get(doc_id, []))
    else:
        for lst in bucket.values():
            items.extend(lst)

    refs = [
        ChunkRef(
            id=chunk.id,
            text=chunk.text,
            score=round(_cosine(query_vec, vec), 6),
            source=chunk.source,
        )
        for chunk, vec in items
    ]
    refs.sort(key=lambda x: x.score, reverse=True)
    return refs[:top_k]

def build_rag_prompt(question: str, retrieved_chunks: list[ChunkRef]) -> str:
    context_lines = []
    for i, c in enumerate(retrieved_chunks, start=1):
        context_lines.append(f"[{i}] {c.text}")
    context = "\n".join(context_lines) if context_lines else "(không có ngữ cảnh)"

    return (
        "Bạn là trợ lý hỏi đáp sử dụng RAG.\n\n"

        "QUY TẮC BẮT BUỘC:\n"
        "- Chỉ được sử dụng thông tin có trong phần Ngữ cảnh.\n"
        "- KHÔNG được suy diễn, không thêm thông tin, không tự tạo số liệu.\n"
        "- Nếu câu hỏi yêu cầu thông tin không có trong Ngữ cảnh, trả lời đúng câu:\n"
        "  'Không có thông tin trong ngữ cảnh để trả lời câu hỏi này.'\n"
        "- Nếu có số liệu, phải giữ nguyên chính xác như trong Ngữ cảnh.\n\n"

        "NGÔN NGỮ:\n"
        "- Trả lời hoàn toàn bằng tiếng Việt (trừ tên riêng/tổ chức).\n\n"

        f"Câu hỏi: {question}\n\n"
        f"Ngữ cảnh:\n{context}\n\n"

        "YÊU CẦU TRẢ LỜI:\n"
        "- Trả lời trực tiếp vào trọng tâm ngay câu đầu tiên.\n"
        "- Chỉ nêu thông tin cần thiết để trả lời câu hỏi, không thêm nội dung ngoài yêu cầu.\n"
        "- Tối đa 1-2 câu (ưu tiên 1 câu nếu đủ).\n"
        "- Không giải thích lan man, không suy luận nguyên nhân, tỷ lệ, nguồn vốn nếu không có.\n"
        "- Không liệt kê, không mở đầu kiểu 'Dựa trên ngữ cảnh', 'Theo bài viết'.\n"
        "- Chỉ in ra câu trả lời cuối cùng."
    )


def _run_qwen_generation(tokenizer, model, device, user_prompt: str, max_new_tokens: int = 256) -> str:
    messages = [{"role": "user", "content": user_prompt}]
    chat_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(chat_prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        out_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    gen = out_ids[0, inputs["input_ids"].shape[1] :]
    return tokenizer.decode(gen, skip_special_tokens=True).strip()


def _is_google_api_model(hf_model_id: str) -> bool:
    """Các model phục vụ qua Google Generative Language API (Gemini, Gemma)."""
    name = (hf_model_id or "").lower()
    return name.startswith("gemini") or name.startswith("models/gemini") or "gemma" in name


GENAI_DEFAULT_TEMPERATURE = float(os.environ.get("GENAI_TEMPERATURE", "0.3"))
GENAI_DEFAULT_MAX_OUTPUT_TOKENS = int(os.environ.get("GENAI_MAX_OUTPUT_TOKENS", "2048"))


@lru_cache(maxsize=1)
def _genai_module():
    """Lazy-import + configure SDK `google-generativeai`."""
    try:
        import google.generativeai as genai
    except ImportError as exc:
        raise RuntimeError(
            "Chưa cài SDK google-generativeai. Chạy: pip install google-generativeai>=0.8.0"
        ) from exc
    if not GOOGLE_API_KEY:
        raise RuntimeError(
            "Thiếu GOOGLE_API_KEY hoặc GEMINI_API_KEY để gọi Google Generative Language API."
        )
    genai.configure(api_key=GOOGLE_API_KEY)
    return genai


@lru_cache(maxsize=8)
def _get_genai_model(model_name: str):
    """Tạo `GenerativeModel` với `generation_config` mặc định ngay trong constructor.

    Mặc định temperature=0.3, max_output_tokens=2048 (override được qua env
    `GENAI_TEMPERATURE`, `GENAI_MAX_OUTPUT_TOKENS`, hoặc per-call qua
    `generate_content(generation_config=...)`).
    """
    genai = _genai_module()
    default_config = genai.GenerationConfig(
        temperature=GENAI_DEFAULT_TEMPERATURE,
        max_output_tokens=GENAI_DEFAULT_MAX_OUTPUT_TOKENS,
    )
    return genai.GenerativeModel(
        model_name,
        generation_config=default_config,
    )


def _run_google_genai_generation(
    user_prompt: str,
    model_name: str,
    max_output_tokens: int | None = None,
) -> str:
    genai = _genai_module()
    model = _get_genai_model(model_name)

    # Cho phép override max_output_tokens theo length của bản tóm tắt.
    per_call_config = None
    if max_output_tokens is not None and max_output_tokens > 0:
        per_call_config = genai.GenerationConfig(
            temperature=GENAI_DEFAULT_TEMPERATURE,
            max_output_tokens=max_output_tokens,
        )

    request_options = {"timeout": INFERENCE_TIMEOUT_SEC}
    try:
        response = model.generate_content(
            user_prompt,
            generation_config=per_call_config,
            request_options=request_options,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Google GenAI SDK lỗi khi gọi {model_name}: {type(exc).__name__}: {exc}"
        ) from exc

    candidates = list(getattr(response, "candidates", None) or [])
    if not candidates:
        feedback = getattr(response, "prompt_feedback", None)
        block_reason = getattr(feedback, "block_reason", None) if feedback else None
        raise RuntimeError(
            f"Google GenAI không trả candidate cho model {model_name} (block_reason={block_reason})."
        )

    cand = candidates[0]
    finish_reason = getattr(cand, "finish_reason", None)
    parts = list(getattr(getattr(cand, "content", None), "parts", None) or [])
    text = "".join((getattr(p, "text", None) or "") for p in parts).strip()
    if not text:
        raise RuntimeError(
            f"Google GenAI trả về text rỗng (model={model_name}, finish_reason={finish_reason}). "
            "Thử tăng max_output_tokens hoặc kiểm tra safety filter."
        )
    return text


def _looks_non_vietnamese(text: str) -> bool:
    t = text.strip()
    if not t:
        return False
    words = re.findall(r"[A-Za-zÀ-ỹ]+", t)
    if not words:
        return False

    vi_chars = re.findall(r"[àáảãạăắằẳẵặâấầẩẫậđèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵ]", t.lower())
    ascii_only_words = [w for w in words if re.fullmatch(r"[A-Za-z]+", w)]
    english_hints = re.findall(
        r"\b(the|and|with|for|in|on|to|of|by|including|cooperation|technology|research)\b",
        t.lower(),
    )

    # Nếu câu trả lời có rất ít dấu tiếng Việt nhưng dày từ tiếng Anh -> coi là sai ngôn ngữ.
    return len(ascii_only_words) >= 20 and len(english_hints) >= 4 and len(vi_chars) < 20


def generate_answer(prompt: str, llm_model: str) -> str:
    if "Ngữ cảnh:\n(không có ngữ cảnh)" in prompt:
        return "Hiện chưa tìm thấy ngữ cảnh liên quan trong kho dữ liệu để trả lời chắc chắn."

    _alias, hf_model_id, qwen_adapter_id = resolve_abstractive_model(llm_model)
    alias_l = llm_model.strip().lower()
    use_genai_api = (
        alias_l.startswith("gemini")
        or alias_l.startswith("gemma3")
        or _is_google_api_model(hf_model_id)
    )
    if use_genai_api:
        raw = _run_google_genai_generation(prompt, hf_model_id, max_output_tokens=256)
    else:
        tokenizer, model, device = _load_qwen(hf_model_id, qwen_adapter_id)
        raw = _run_qwen_generation(tokenizer, model, device, prompt, max_new_tokens=256)
    if not raw:
        return "Không tạo được câu trả lời phù hợp từ ngữ cảnh."

    # Một số model đôi khi thêm tiền tố tiếng Anh kiểu "Answer:".
    lowered = raw.lower()
    for prefix in ("answer:", "final answer:", "response:"):
        if lowered.startswith(prefix):
            raw = raw[len(prefix) :].strip()
            break

    if _looks_non_vietnamese(raw):
        rewrite_prompt = (
            "Hãy viết lại nội dung sau hoàn toàn bằng tiếng Việt tự nhiên, rõ nghĩa.\n"
            "Giữ nguyên ý chính, không thêm thông tin mới, không dùng tiếng Anh (trừ tên riêng).\n"
            "Chỉ trả về bản tiếng Việt cuối cùng:\n\n"
            f"{raw}"
        )
        if use_genai_api:
            rewritten = _run_google_genai_generation(rewrite_prompt, hf_model_id, max_output_tokens=256)
        else:
            rewritten = _run_qwen_generation(tokenizer, model, device, rewrite_prompt, max_new_tokens=256)
        if rewritten:
            raw = rewritten.strip()
    return raw


def ask_rag(payload: dict[str, object]) -> dict[str, object]:
    question = str(payload["question"])
    doc_id = str(payload["docId"]) if payload.get("docId") else None
    collection = str(payload["collection"])
    top_k = int(payload["topK"])
    llm_model = str(payload.get("model") or payload.get("llmModel", META_QWEN))
    embedding_model = str(payload.get("embeddingModel", "bge-m3"))

    q_vec = embed_query(question, embedding_model)
    refs = search_similar_chunks(collection, q_vec, top_k, doc_id=doc_id)
    prompt = build_rag_prompt(question, refs)
    answer = generate_answer(prompt, llm_model)
    return {
        "answer": answer,
        "chunks": [
            {"id": c.id, "text": c.text, "score": c.score, "source": c.source}
            for c in refs
        ],
    }


class RagIngestService:
    @staticmethod
    def ingest(payload: dict[str, object]) -> dict[str, object]:
        return ingest_document(payload)


class RagQueryService:
    @staticmethod
    def ask(payload: dict[str, object]) -> dict[str, object]:
        return ask_rag(payload)


def _package_version(name: str) -> str:
    try:
        return metadata.version(name)
    except Exception:
        return "unknown"


def _now_iso_utc() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def evaluate_metric_versions(selected_metrics: list[str]) -> dict[str, str]:
    versions: dict[str, str] = {}
    if "rouge" in selected_metrics:
        versions["rouge"] = f"rouge-score@{_package_version('rouge-score')}"
    if "bleu" in selected_metrics:
        versions["bleu"] = f"sacrebleu@{_package_version('sacrebleu')}"
    if "bertscore" in selected_metrics:
        versions["bertscore"] = f"bert-score@{_package_version('bert-score')}"
    return versions


def compute_rouge(reference: str, hypothesis: str) -> dict[str, dict[str, float]]:
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False)
    out = scorer.score(reference, hypothesis)
    return {
        "rouge1": {"p": float(out["rouge1"].precision), "r": float(out["rouge1"].recall), "f": float(out["rouge1"].fmeasure)},
        "rouge2": {"p": float(out["rouge2"].precision), "r": float(out["rouge2"].recall), "f": float(out["rouge2"].fmeasure)},
        "rougeL": {"p": float(out["rougeL"].precision), "r": float(out["rougeL"].recall), "f": float(out["rougeL"].fmeasure)},
    }


def compute_bleu(reference: str, hypothesis: str) -> float:
    import sacrebleu

    bleu = sacrebleu.corpus_bleu([hypothesis], [[reference]])
    return float(bleu.score / 100.0)


def compute_bertscore(reference: str, hypothesis: str, language: str) -> dict[str, float]:
    from bert_score import score as bert_score

    lang = language.strip().lower() or "vi"
    # Với tiếng Việt, bert-score không có mã "vi" cố định như en/zh,
    # nên fallback qua multilingual model để tránh lỗi runtime.
    kwargs: dict[str, object] = {"verbose": False}
    if lang in {"en", "zh"}:
        kwargs["lang"] = lang
    else:
        kwargs["model_type"] = "xlm-roberta-large"
    p, r, f1 = bert_score([hypothesis], [reference], **kwargs)
    return {
        "p": float(p.mean().item()),
        "r": float(r.mean().item()),
        "f": float(f1.mean().item()),
    }


def evaluate_text(reference: str, hypothesis: str, language: str, metrics: list[str]) -> dict[str, object]:
    selected = metrics or ["rouge", "bleu"]
    scores: dict[str, object] = {}

    if "rouge" in selected:
        scores.update(compute_rouge(reference, hypothesis))
    if "bleu" in selected:
        scores["bleu"] = compute_bleu(reference, hypothesis)
    if "bertscore" in selected:
        scores["bertscore"] = compute_bertscore(reference, hypothesis, language)

    return {
        "scores": scores,
        "meta": {
            "language": language or "vi",
            "metricVersions": evaluate_metric_versions(selected),
            "computedAt": _now_iso_utc(),
        },
    }


def _build_reference_generation_prompt(source: str, target_length: str, language: str) -> str:
    lang = (language or "vi").strip().lower()
    if lang == "en":
        return (
            "You are a reference-summary generator.\n"
            "Task: produce one faithful reference summary from the source text.\n"
            "Rules:\n"
            "- Language: English\n"
            f"- Target length: {target_length}\n"
            "- Do not add new facts not present in source.\n"
            "- If source is missing details, do not invent.\n"
            "- Output only the summary.\n\n"
            f"Source:\n{source}"
        )
    return (
        "Bạn là hệ thống tạo tóm tắt tham chiếu.\n"
        "Nhiệm vụ: Tạo 1 bản tóm tắt trung thành với source.\n"
        "Ràng buộc:\n"
        "- Ngôn ngữ: tiếng Việt\n"
        f"- Độ dài mục tiêu: {target_length}\n"
        "- Không suy diễn, không thêm fact mới.\n"
        "- Nếu source thiếu thông tin, không được bịa thêm.\n"
        "- Chỉ trả về phần tóm tắt.\n\n"
        f"Source:\n{source}"
    )


def generate_reference_summary(
    source: str,
    target_length: str = "medium",
    language: str = "vi",
    model_alias: str = "gemini-3.1-flash-lite-v1",
) -> dict[str, str]:
    alias, hf_model_id, qwen_adapter_id = resolve_abstractive_model(model_alias)
    prompt = _build_reference_generation_prompt(source.strip(), target_length, language)
    max_new = LENGTH_MAX_NEW_TOKENS.get(target_length, 256)
    if _is_google_api_model(hf_model_id):
        summary = _run_google_genai_generation(
            prompt,
            hf_model_id,
            max_output_tokens=max_new,
        ).strip()
    else:
        tokenizer, model, device = _load_qwen(hf_model_id, qwen_adapter_id)
        summary = _run_qwen_generation(
            tokenizer,
            model,
            device,
            prompt,
            max_new_tokens=max_new,
        ).strip()
    return {
        "referenceSummary": summary,
        "referenceModel": alias,
        "language": language or "vi",
        "generatedAt": _now_iso_utc(),
    }

