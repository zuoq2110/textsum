"""Test API /api/v1/summarize (mock model inference để không tải HF mỗi lần CI)."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json().get("status") == "ok"


def test_summarize_invalid_type():
    r = client.post(
        "/api/v1/summarize",
        json={"type": "wrong", "text": "x" * 100},
    )
    assert r.status_code == 400
    body = r.json()
    assert body["error"]["code"] == "INVALID_BODY"


def test_summarize_text_too_short():
    r = client.post(
        "/api/v1/summarize",
        json={"type": "extractive", "text": "x" * 40},
    )
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "TEXT_TOO_SHORT"


def _long_text() -> str:
    return "Đây là câu một. Đây là câu hai. " * 10


@patch("api.services.extractive_summarize", return_value="Tóm tắt giả lập extractive.")
def test_extractive_ok(_mock):
    r = client.post(
        "/api/v1/summarize",
        json={
            "type": "extractive",
            "text": _long_text(),
            "length": "medium",
            "model": "phobert-extractive-v1",
        },
    )
    assert r.status_code == 200
    data = r.json()
    assert data["summary"] == "Tóm tắt giả lập extractive."
    assert data["meta"]["type"] == "extractive"
    assert data["meta"]["length"] == "medium"
    assert data["meta"]["model"] == "phobert-extractive-v1"


@patch("api.services.extractive_summarize", return_value="Tóm tắt finance extractive giả lập.")
def test_extractive_phobert_finance_ok(_mock):
    r = client.post(
        "/api/v1/summarize",
        json={
            "type": "extractive",
            "text": _long_text(),
            "length": "medium",
            "model": "phobert-finance-extractive-v1",
        },
    )
    assert r.status_code == 200
    data = r.json()
    assert data["summary"] == "Tóm tắt finance extractive giả lập."
    assert data["meta"]["model"] == "phobert-finance-extractive-v1"


@patch("api.services.abstractive_summarize", return_value="Tóm tắt giả lập abstractive.")
def test_abstractive_ok(_mock):
    r = client.post(
        "/api/v1/summarize",
        json={
            "type": "abstractive",
            "text": _long_text(),
            "length": "short",
            "language": "vi",
        },
    )
    assert r.status_code == 200
    data = r.json()
    assert data["summary"] == "Tóm tắt giả lập abstractive."
    assert data["meta"]["type"] == "abstractive"
    assert data["meta"]["length"] == "short"
    assert data["meta"]["model"] == "qwen-abstractive-v1"


@patch("api.services.abstractive_summarize", return_value="Tóm tắt finance giả lập.")
def test_abstractive_finance_model_ok(_mock):
    r = client.post(
        "/api/v1/summarize",
        json={
            "type": "abstractive",
            "text": _long_text(),
            "length": "short",
            "language": "vi",
            "model": "qwen-abstractive-finance-v1",
        },
    )
    assert r.status_code == 200
    data = r.json()
    assert data["summary"] == "Tóm tắt finance giả lập."
    assert data["meta"]["model"] == "qwen-abstractive-finance-v1"


@patch("api.services.abstractive_summarize", return_value="Tóm tắt giả lập gemma.")
def test_abstractive_gemma_ok(_mock):
    r = client.post(
        "/api/v1/summarize",
        json={
            "type": "abstractive",
            "text": _long_text(),
            "length": "short",
            "language": "vi",
            "model": "gemma3-27b-api-v1",
        },
    )
    assert r.status_code == 200
    data = r.json()
    assert data["summary"] == "Tóm tắt giả lập gemma."
    assert data["meta"]["type"] == "abstractive"
    assert data["meta"]["length"] == "short"
    assert data["meta"]["model"] == "gemma3-27b-api-v1"


def test_summarize_unknown_model():
    r = client.post(
        "/api/v1/summarize",
        json={
            "type": "extractive",
            "text": _long_text(),
            "model": "khong-ton-tai",
        },
    )
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "INVALID_BODY"


@patch(
    "api.main.fetch_plain_text_from_url",
    new_callable=AsyncMock,
    return_value="Nội dung từ URL.",
)
def test_fetch_text_ok(_mock_fetch):
    r = client.post("/api/v1/fetch-text", json={"url": "https://example.com/a"})
    assert r.status_code == 200
    assert r.json()["text"] == "Nội dung từ URL."


def test_fetch_text_invalid_url():
    r = client.post("/api/v1/fetch-text", json={"url": "ftp://bad"})
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "INVALID_URL"


def test_rag_ingest_ok():
    body = {
        "docId": "news-2026-04-10",
        "text": ("Tác động chính của bài viết là tăng trưởng lợi nhuận và mở rộng thị phần. " * 20).strip(),
        "chunkSize": 120,
        "chunkOverlap": 20,
        "embeddingModel": "bge-m3",
        "collection": "textsum-default",
    }
    r = client.post("/api/v1/rag/ingest", json=body)
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert data["docId"] == "news-2026-04-10"
    assert data["chunks"] > 0


@patch("api.services.generate_answer", return_value="Trả lời giả lập từ top-k context.")
def test_rag_ask_ok_after_ingest(_mock_gen):
    ingest = {
        "docId": "news-ask-1",
        "text": ("Doanh nghiệp ghi nhận lợi nhuận quý I tăng mạnh nhờ doanh thu xuất khẩu. " * 18).strip(),
        "chunkSize": 140,
        "chunkOverlap": 30,
        "embeddingModel": "bge-m3",
        "collection": "textsum-default",
    }
    ri = client.post("/api/v1/rag/ingest", json=ingest)
    assert ri.status_code == 200

    ask = {
        "question": "Bài viết nói gì về tác động chính?",
        "docId": "news-ask-1",
        "collection": "textsum-default",
        "topK": 4,
        "model": "qwen-abstractive-v1",
    }
    r = client.post("/api/v1/rag/ask", json=ask)
    assert r.status_code == 200
    data = r.json()
    assert data["answer"] == "Trả lời giả lập từ top-k context."
    assert isinstance(data["chunks"], list)
    assert len(data["chunks"]) > 0
    assert data["chunks"][0]["source"] == "news-ask-1"


def test_rag_ask_doc_not_found():
    r = client.post(
        "/api/v1/rag/ask",
        json={
            "question": "Nội dung chính là gì?",
            "docId": "not-found-doc",
            "collection": "textsum-default",
            "topK": 3,
            "model": "qwen-abstractive-v1",
        },
    )
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "DOC_NOT_FOUND"

