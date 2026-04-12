"""
Tóm tắt extractive (PhoBERT từ Hugging Face) và abstractive (Qwen từ Hugging Face).
Routing checkpoint theo alias `model` (ID UI) → ID Hugging Face.
"""

from __future__ import annotations

import os
import re
import math
from dataclasses import dataclass
from functools import lru_cache

import httpx
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer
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
GEMMA3_MODEL_ID = os.environ.get("GEMMA3_MODEL", "gemma-3-27b-it")

META_PHOBERT = os.environ.get("META_MODEL_EXTRACTIVE", "phobert-extractive-v1")
META_PHOBERT_FINANCE = os.environ.get(
    "META_MODEL_EXTRACTIVE_FINANCE", "phobert-finance-extractive-v1"
)
META_QWEN = os.environ.get("META_MODEL_ABSTRACTIVE", "qwen-abstractive-v1")
META_QWEN_FINANCE = os.environ.get("META_MODEL_ABSTRACTIVE_FINANCE", "qwen-abstractive-finance-v1")
META_GEMMA3 = os.environ.get("META_MODEL_ABSTRACTIVE_GEMMA3", "gemma3-abstractive-v1")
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
    Gemma: dùng hf_model_id, adapter luôn rỗng.
    """
    qwen_hf = QWEN_MODEL_ID
    gemma_hf = GEMMA3_MODEL_ID
    m: dict[str, tuple[str, str]] = {
        "qwen-abstractive-v1": (qwen_hf, ""),
        "gemma3-abstractive-v1": (gemma_hf, ""),
        "gemma3-27b-api-v1": (gemma_hf, ""),
    }
    m[META_QWEN] = (qwen_hf, "")
    m[META_GEMMA3] = (gemma_hf, "")
    fin_ad = QWEN_FINANCE_ADAPTER_ID
    if fin_ad:
        m["qwen-abstractive-finance-v1"] = ("", fin_ad)
        m[META_QWEN_FINANCE] = ("", fin_ad)
    return m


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
    if "gemma" in hf_model_id.lower():
        raw = _run_google_gemma_generation(
            user_content,
            hf_model_id,
            max_output_tokens=max_new,
        )
    else:
        tokenizer, model, device = _load_qwen(hf_model_id, qwen_adapter_id)
        raw = _run_qwen_generation(tokenizer, model, device, user_content, max_new_tokens=max_new)
    return raw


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


def _run_google_gemma_generation(user_prompt: str, model_name: str, max_output_tokens: int = 256) -> str:
    if not GOOGLE_API_KEY:
        raise RuntimeError("Thiếu GOOGLE_API_KEY hoặc GEMINI_API_KEY để gọi Gemma 3 API.")
    model_path = model_name if model_name.startswith("models/") else f"models/{model_name}"
    url = f"https://generativelanguage.googleapis.com/v1beta/{model_path}:generateContent"
    payload = {
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": max_output_tokens,
        },
    }
    timeout = httpx.Timeout(INFERENCE_TIMEOUT_SEC, connect=10.0)
    with httpx.Client(timeout=timeout) as client:
        resp = client.post(url, params={"key": GOOGLE_API_KEY}, json=payload)
    if resp.status_code >= 400:
        raise RuntimeError(f"Gemma API lỗi HTTP {resp.status_code}: {resp.text[:500]}")
    data = resp.json()
    candidates = data.get("candidates") or []
    if not candidates:
        return ""
    parts = ((candidates[0].get("content") or {}).get("parts") or [])
    text = "".join(str(p.get("text", "")) for p in parts).strip()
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
    use_gemma_api = llm_model.strip().lower().startswith("gemma3") or "gemma" in hf_model_id.lower()
    if use_gemma_api:
        raw = _run_google_gemma_generation(prompt, hf_model_id, max_output_tokens=256)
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
        if use_gemma_api:
            rewritten = _run_google_gemma_generation(rewrite_prompt, hf_model_id, max_output_tokens=256)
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
    llm_model = str(payload.get("model") or payload.get("llmModel", "qwen-abstractive-v1"))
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

