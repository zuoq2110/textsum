"""
Hậu kiểm fact-check cho tóm tắt tài chính tiếng Việt.

Pipeline:
1. Regex — trích xuất & so khớp số liệu (tiền, %, ngày, mã CK 3 chữ, quy mô).
2. LLM (tùy chọn) — xác minh claim nghi ngờ + entity/ticker/org trong summary.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Literal

logger = logging.getLogger(__name__)


def _now_iso_utc() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")

FactType = Literal["money", "percent", "date", "ticker", "quantity"]
FactStatus = Literal["pass", "warn", "fail"]
LlmVerdict = Literal["supported", "unsupported", "uncertain"]


@dataclass(frozen=True)
class ExtractedFact:
    text: str
    fact_type: FactType
    normalized: str


# Loại trừ viết tắt phổ biến không phải mã CK (tránh false positive regex).
TICKER_BLACKLIST = {
    "USD", "VND", "CEO", "CFO", "CTO", "GDP", "IMF", "WTO", "WHO", "API",
    "PDF", "URL", "HTTP", "WWW", "ATM", "IPO", "EPS", "ROE", "ROA", "PE",
    "PB", "ETF", "NFT", "AI", "IT", "HR", "PR", "QC", "QA", "KPI", "ESG",
    "B2B", "B2C", "SME", "SMEs", "HCM", "HN", "TP", "UB", "NH", "CP", "BT",
}

MONEY_PATTERN = re.compile(
    r"\b(\d+[.,\s]*\d*)\s*(tỷ|triệu|nghìn|ngàn|USD|đồng|VND|đô la|đô)\b",
    re.IGNORECASE,
)
PERCENT_PATTERN = re.compile(r"\b([\+\-]?\d+[.,]?\d*)\s*%")
QUANTITY_PATTERN = re.compile(
    r"\b(\d+[.,\s]*\d*)\s*(người|doanh nghiệp|công ty|hồ sơ|đơn vị|tổ chức|ngân hàng)\b",
    re.IGNORECASE,
)
TICKER_PATTERN = re.compile(r"\b([A-Z]{3})\b")
DATE_PATTERN = re.compile(
    r"\b(\d{1,2}/\d{1,2}/\d{4}|\d{1,2}/\d{4}|tháng\s+\d{1,2}|năm\s+\d{4}|quý\s+[1-4](?:/\d{4})?)\b",
    re.IGNORECASE,
)

UNIT_ALIASES = {
    "ty": "tỷ",
    "tỷ": "tỷ",
    "trieu": "triệu",
    "triệu": "triệu",
    "nghin": "nghìn",
    "nghìn": "nghìn",
    "ngan": "ngàn",
    "ngàn": "ngàn",
    "usd": "usd",
    "dong": "đồng",
    "đồng": "đồng",
    "vnd": "vnd",
    "do la": "usd",
    "đô la": "usd",
    "đô": "usd",
}


def _normalize_number(raw: str) -> float:
    s = raw.strip().replace(" ", "")
    if re.fullmatch(r"\d{1,3}(\.\d{3})+", s):
        s = s.replace(".", "")
    elif "," in s and "." not in s:
        s = s.replace(",", ".")
    return float(s)


def _normalize_unit(unit: str) -> str:
    key = unit.strip().lower()
    return UNIT_ALIASES.get(key, key)


def _normalize_money(number: str, unit: str) -> str:
    value = _normalize_number(number)
    return f"money:{value:g}:{_normalize_unit(unit)}"


def _normalize_percent(number: str) -> str:
    value = _normalize_number(number)
    return f"percent:{value:g}"


def _normalize_date(text: str) -> str:
    compact = re.sub(r"\s+", " ", text.strip().lower())
    return f"date:{compact}"


def _normalize_ticker(text: str) -> str:
    return f"ticker:{text.upper()}"


def _normalize_quantity(number: str, unit: str) -> str:
    value = _normalize_number(number)
    return f"quantity:{value:g}:{_normalize_unit(unit)}"


def extract_financial_facts(text: str) -> list[ExtractedFact]:
    if not text or not text.strip():
        return []

    facts: list[ExtractedFact] = []
    seen: set[tuple[str, str, str]] = set()

    def _add(span: str, fact_type: FactType, normalized: str) -> None:
        key = (fact_type, normalized, span)
        if key in seen:
            return
        seen.add(key)
        facts.append(ExtractedFact(text=span, fact_type=fact_type, normalized=normalized))

    for match in MONEY_PATTERN.finditer(text):
        number, unit = match.group(1), match.group(2)
        _add(match.group(0), "money", _normalize_money(number, unit))

    for match in PERCENT_PATTERN.finditer(text):
        _add(match.group(0), "percent", _normalize_percent(match.group(1)))

    for match in QUANTITY_PATTERN.finditer(text):
        number, unit = match.group(1), match.group(2)
        _add(match.group(0), "quantity", _normalize_quantity(number, unit))

    for match in DATE_PATTERN.finditer(text):
        _add(match.group(0), "date", _normalize_date(match.group(0)))

    for match in TICKER_PATTERN.finditer(text):
        ticker = match.group(1)
        if ticker not in TICKER_BLACKLIST:
            _add(ticker, "ticker", _normalize_ticker(ticker))

    return facts


def _group_by_type(facts: list[ExtractedFact]) -> dict[FactType, list[ExtractedFact]]:
    grouped: dict[FactType, list[ExtractedFact]] = {
        "money": [],
        "percent": [],
        "date": [],
        "ticker": [],
        "quantity": [],
    }
    for fact in facts:
        grouped[fact.fact_type].append(fact)
    return grouped


def compare_regex_facts(
    source_facts: list[ExtractedFact],
    summary_facts: list[ExtractedFact],
) -> dict[str, Any]:
    source_by_type = _group_by_type(source_facts)
    summary_by_type = _group_by_type(summary_facts)

    matched: list[dict[str, str]] = []
    unmatched: list[dict[str, str]] = []
    suspicious: list[dict[str, str]] = []

    for fact_type, summary_items in summary_by_type.items():
        source_norms = {f.normalized for f in source_by_type[fact_type]}
        source_values = [
            f.normalized.split(":", 2)[-1] if ":" in f.normalized else f.normalized
            for f in source_by_type[fact_type]
        ]

        for item in summary_items:
            if item.normalized in source_norms:
                matched.append(
                    {
                        "text": item.text,
                        "type": fact_type,
                        "normalized": item.normalized,
                    }
                )
                continue

            # Phát hiện số cùng loại nhưng khác giá trị (vd 18% vs 20%)
            is_suspicious = False
            if fact_type in {"percent", "money", "quantity"}:
                parts = item.normalized.split(":")
                if len(parts) >= 2 and source_by_type[fact_type]:
                    for src in source_by_type[fact_type]:
                        src_parts = src.normalized.split(":")
                        if len(src_parts) >= 2 and src_parts[0] == parts[0]:
                            if fact_type == "percent" or (
                                len(parts) >= 3 and len(src_parts) >= 3 and parts[2] == src_parts[2]
                            ):
                                is_suspicious = True
                                suspicious.append(
                                    {
                                        "text": item.text,
                                        "type": fact_type,
                                        "normalized": item.normalized,
                                        "reason": f"Khác giá trị trong source (vd: {src.text})",
                                    }
                                )
                                break

            if not is_suspicious:
                if fact_type == "ticker" and item.text.upper() in source_values:
                    matched.append(
                        {
                            "text": item.text,
                            "type": fact_type,
                            "normalized": item.normalized,
                        }
                    )
                else:
                    unmatched.append(
                        {
                            "text": item.text,
                            "type": fact_type,
                            "normalized": item.normalized,
                            "reason": "Không tìm thấy trong source",
                        }
                    )

    return {
        "matched": matched,
        "unmatched": unmatched,
        "suspicious": suspicious,
        "sourceFactCount": len(source_facts),
        "summaryFactCount": len(summary_facts),
    }


def _build_llm_prompt(
    source: str,
    summary: str,
    claims: list[dict[str, str]],
    language: str,
) -> str:
    claims_json = json.dumps(claims, ensure_ascii=False, indent=2) if claims else "[]"
    lang = (language or "vi").strip().lower()
    entity_rules_vi = (
        "Bổ sung — kiểm tra entity/ticker:\n"
        "- Quét toàn bộ summary, trích các thực thể tài chính: mã CK (TICKER), tên công ty/tổ chức (ORG), "
        "cá nhân liên quan (PER), sự kiện (EVENT).\n"
        "- Xác minh mỗi entity/claim có được source hỗ trợ không (kể cả cách viết khác: VCB ↔ Vietcombank).\n"
        "- Mã CK 3 chữ in hoa ngoài danh sách cố định vẫn phải kiểm tra nếu xuất hiện trong summary.\n"
        "- Gán claimType: numeric | ticker | org | person | event | other.\n"
    )
    entity_rules_en = (
        "Additionally — entity/ticker checks:\n"
        "- Scan the full summary for financial entities: tickers, org names, persons, events.\n"
        "- Verify each entity/claim is supported by source (including aliases: VCB ↔ Vietcombank).\n"
        "- Any 3-letter uppercase ticker in summary must be checked even if not in a fixed list.\n"
        "- Set claimType: numeric | ticker | org | person | event | other.\n"
    )
    if lang == "en":
        return (
            "You are a financial fact-checker.\n"
            "Verify each claim and entity in the summary against the source text only.\n"
            "Rules:\n"
            "- verdict must be one of: supported, unsupported, uncertain\n"
            "- evidence_quote must be an exact substring from source (copy verbatim)\n"
            "- If not sure, use uncertain\n"
            "- Do not invent facts\n"
            "- Output JSON array only, no markdown\n"
            f"{entity_rules_en}\n"
            f"Source:\n{source}\n\n"
            f"Summary:\n{summary}\n\n"
            f"Regex-flagged claims to verify (may be empty):\n{claims_json}\n\n"
            "Also verify any other factual claims or entities in the summary not listed above.\n\n"
            "Output format:\n"
            '[{"claim":"...","claimType":"numeric|ticker|org|person|event|other",'
            '"verdict":"supported|unsupported|uncertain",'
            '"evidence_quote":"...","reason":"..."}]'
        )
    return (
        "Bạn là hệ thống hậu kiểm fact-check tài chính.\n"
        "Nhiệm vụ: xác minh mọi claim và entity trong summary dựa CHỈ trên văn bản source.\n"
        "Quy tắc:\n"
        "- verdict chỉ được: supported, unsupported, uncertain\n"
        "- evidence_quote phải là substring copy y nguyên từ source\n"
        "- Không chắc → uncertain\n"
        "- Không bịa thêm thông tin\n"
        "- Chỉ trả JSON array, không markdown\n"
        f"{entity_rules_vi}\n"
        f"Source:\n{source}\n\n"
        f"Summary:\n{summary}\n\n"
        f"Claims regex đánh dấu cần kiểm tra (có thể rỗng):\n{claims_json}\n\n"
        "Đồng thời kiểm tra mọi claim/entity khác trong summary chưa liệt kê ở trên.\n\n"
        "Format output:\n"
        '[{"claim":"...","claimType":"numeric|ticker|org|person|event|other",'
        '"verdict":"supported|unsupported|uncertain",'
        '"evidence_quote":"...","reason":"..."}]'
    )


def _parse_llm_json(raw: str) -> list[dict[str, Any]]:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    data = json.loads(text)
    if not isinstance(data, list):
        raise ValueError("LLM output phải là JSON array")
    return data


def run_llm_verification(
    source: str,
    summary: str,
    claims: list[dict[str, str]],
    language: str = "vi",
    model_alias: str = "gemini-3.1-flash-lite-v1",
) -> list[dict[str, Any]]:
    from api.services import (
        GOOGLE_API_KEY,
        _is_google_api_model,
        _run_google_genai_generation,
        resolve_abstractive_model,
    )

    if not GOOGLE_API_KEY:
        raise RuntimeError(
            "Thiếu GOOGLE_API_KEY hoặc GEMINI_API_KEY để chạy bước LLM fact-check."
        )

    _alias, hf_model_id, _adapter = resolve_abstractive_model(model_alias)
    if not _is_google_api_model(hf_model_id):
        raise RuntimeError(f"Model {model_alias} chưa hỗ trợ fact-check LLM (cần Gemini API).")

    prompt = _build_llm_prompt(source, summary, claims, language)
    logger.info(
        "Fact-check LLM: model=%s claims_flagged=%d",
        hf_model_id,
        len(claims),
    )
    raw = _run_google_genai_generation(prompt, hf_model_id, max_output_tokens=2048)
    parsed = _parse_llm_json(raw)
    logger.info("Fact-check LLM: nhận %d verdict", len(parsed))

    allowed_verdicts = {"supported", "unsupported", "uncertain"}
    cleaned: list[dict[str, Any]] = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        verdict = str(item.get("verdict", "uncertain")).strip().lower()
        if verdict not in allowed_verdicts:
            verdict = "uncertain"
        evidence = str(item.get("evidence_quote", "")).strip()
        if evidence and evidence not in source:
            verdict = "uncertain"
            evidence = ""
        cleaned.append(
            {
                "claim": str(item.get("claim", "")).strip(),
                "claimType": str(item.get("claimType", "other")).strip().lower(),
                "verdict": verdict,
                "evidenceQuote": evidence,
                "reason": str(item.get("reason", "")).strip(),
            }
        )
    return cleaned


def _regex_hard_fail_unmatched(unmatched: list[dict[str, str]]) -> list[dict[str, str]]:
    """Số liệu/date không khớp → fail ngay; ticker/entity để LLM quyết định."""
    return [u for u in unmatched if u.get("type") not in {"ticker"}]


def _derive_status(
    regex_result: dict[str, Any],
    llm_results: list[dict[str, Any]] | None,
    *,
    use_llm: bool = False,
    llm_failed: bool = False,
) -> FactStatus:
    if _regex_hard_fail_unmatched(regex_result["unmatched"]):
        return "fail"

    llm = llm_results or []
    if any(item.get("verdict") == "unsupported" for item in llm):
        return "fail"

    if regex_result["suspicious"]:
        return "warn"

    if any(item.get("verdict") == "uncertain" for item in llm):
        return "warn"

    if regex_result["unmatched"] and not llm:
        return "warn"

    # Bật LLM nhưng gọi thất bại (quota, API key…) — không coi là pass hoàn toàn
    if use_llm and llm_failed:
        return "warn"

    return "pass"


def _build_issues(
    regex_result: dict[str, Any],
    llm_results: list[dict[str, Any]] | None,
) -> list[dict[str, str]]:
    issues: list[dict[str, str]] = []

    for item in regex_result["unmatched"]:
        if item.get("type") == "ticker":
            issues.append(
                {
                    "level": "warning",
                    "source": "regex",
                    "message": f"Mã CK/entity trong summary chưa khớp regex source: {item['text']}",
                    "detail": item.get("reason", ""),
                }
            )
        else:
            issues.append(
                {
                    "level": "error",
                    "source": "regex",
                    "message": f"Số liệu trong summary không có trong source: {item['text']}",
                    "detail": item.get("reason", ""),
                }
            )

    for item in regex_result["suspicious"]:
        issues.append(
            {
                "level": "warning",
                "source": "regex",
                "message": f"Số liệu nghi ngờ không khớp source: {item['text']}",
                "detail": item.get("reason", ""),
            }
        )

    for item in llm_results or []:
        verdict = item.get("verdict")
        if verdict == "unsupported":
            issues.append(
                {
                    "level": "error",
                    "source": "llm",
                    "message": f"Claim không được hỗ trợ: {item.get('claim', '')}",
                    "detail": item.get("reason", ""),
                }
            )
        elif verdict == "uncertain":
            issues.append(
                {
                    "level": "warning",
                    "source": "llm",
                    "message": f"Claim chưa xác định: {item.get('claim', '')}",
                    "detail": item.get("reason", ""),
                }
            )

    return issues


def fact_check(
    source: str,
    summary: str,
    *,
    language: str = "vi",
    use_llm: bool = True,
    model_alias: str = "gemini-3.1-flash-lite-v1",
) -> dict[str, Any]:
    source = source.strip()
    summary = summary.strip()

    source_facts = extract_financial_facts(source)
    summary_facts = extract_financial_facts(summary)
    regex_result = compare_regex_facts(source_facts, summary_facts)

    claims_for_llm: list[dict[str, str]] = []
    for bucket in ("unmatched", "suspicious"):
        for item in regex_result[bucket]:
            claims_for_llm.append(
                {
                    "claim": item["text"],
                    "type": item["type"],
                    "hint": item.get("reason", ""),
                }
            )

    llm_results: list[dict[str, Any]] | None = None
    warnings: list[str] = []
    llm_invoked = False
    llm_failed = False

    if use_llm:
        try:
            llm_invoked = True
            llm_results = run_llm_verification(
                source,
                summary,
                claims_for_llm,
                language=language,
                model_alias=model_alias,
            )
        except Exception as exc:
            llm_failed = True
            logger.warning("Fact-check LLM thất bại: %s", exc)
            warnings.append(f"Không thể chạy LLM fact-check: {exc}")
            llm_results = []

    status = _derive_status(
        regex_result,
        llm_results,
        use_llm=use_llm,
        llm_failed=llm_failed,
    )
    issues = _build_issues(regex_result, llm_results)
    if llm_failed:
        issues.append(
            {
                "level": "warning",
                "source": "llm",
                "message": "Không thể hoàn tất hậu kiểm LLM (chỉ có kết quả regex).",
                "detail": warnings[-1] if warnings else "",
            }
        )

    llm_model_alias: str | None = None
    llm_api_model: str | None = None
    if use_llm:
        try:
            from api.services import resolve_abstractive_model

            llm_model_alias, llm_api_model, _ = resolve_abstractive_model(model_alias)
        except Exception:
            llm_model_alias = model_alias

    return {
        "status": status,
        "regex": regex_result,
        "llmVerifications": llm_results,
        "issues": issues,
        "warnings": warnings,
        "meta": {
            "language": language or "vi",
            "useLlm": use_llm,
            "llmInvoked": llm_invoked,
            "llmResultCount": len(llm_results) if llm_results is not None else 0,
            "llmModel": llm_model_alias,
            "llmApiModel": llm_api_model,
            "checkedAt": _now_iso_utc(),
            "pipeline": "regex+llm" if use_llm else "regex",
        },
    }
