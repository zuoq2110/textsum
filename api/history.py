from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any

from pymongo import DESCENDING

from api import auth

MONGODB_SUMMARY_HISTORY_COLLECTION = (
    os.environ.get("MONGODB_SUMMARY_HISTORY_COLLECTION") or "summary_history"
).strip()


def _history_col():
    db = auth.get_database()
    return db[MONGODB_SUMMARY_HISTORY_COLLECTION]


def init_history_indexes() -> None:
    col = _history_col()
    col.create_index([("createdAt", DESCENDING)], name="idx_history_created_at")
    col.create_index([("userId", DESCENDING), ("createdAt", DESCENDING)], name="idx_history_user_created_at")


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def save_summary_history(
    *,
    user: dict[str, Any] | None,
    request_payload: dict[str, Any],
    summary: str,
    model_meta: dict[str, Any],
    sentiment: dict[str, Any] | None = None,
) -> str:
    col = _history_col()
    result: dict[str, Any] = {"summary": summary, "meta": model_meta}
    if sentiment is not None:
        result["sentiment"] = sentiment
    doc = {
        "userId": user.get("id") if user else None,
        "email": user.get("email") if user else None,
        "request": request_payload,
        "result": result,
        "createdAt": _utc_now(),
    }
    out = col.insert_one(doc)
    return str(out.inserted_id)


def list_user_summary_history(user_id: str, *, limit: int = 20, skip: int = 0) -> dict[str, Any]:
    col = _history_col()
    safe_limit = max(1, min(int(limit), 100))
    safe_skip = max(0, int(skip))
    filt = {"userId": user_id}
    cursor = (
        col.find(filt)
        .sort("createdAt", DESCENDING)
        .skip(safe_skip)
        .limit(safe_limit)
    )
    items: list[dict[str, Any]] = []
    for doc in cursor:
        items.append(
            {
                "id": str(doc.get("_id")),
                "userId": str(doc.get("userId") or ""),
                "email": str(doc.get("email") or ""),
                "request": doc.get("request") or {},
                "result": doc.get("result") or {},
                "createdAt": (doc.get("createdAt") or _utc_now()).isoformat(),
            }
        )
    total = col.count_documents(filt)
    return {
        "items": items,
        "total": int(total),
        "limit": safe_limit,
        "skip": safe_skip,
    }
