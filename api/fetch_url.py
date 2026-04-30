"""
Tải URL và trích văn bản từ HTML (phục vụ POST /api/v1/fetch-text).

Ưu tiên trafilatura (nội dung bài chính); fallback BeautifulSoup nếu cần.
"""

from __future__ import annotations

import logging
import os
import re
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

_trafilatura_missing_logged = False

FETCH_URL_TIMEOUT_SEC = float(os.environ.get("FETCH_URL_TIMEOUT_SEC", "30"))
MAX_FETCH_TEXT_CHARS = int(os.environ.get("MAX_FETCH_TEXT_CHARS", "480000"))
FETCH_USE_TRAFILATURA = os.environ.get("FETCH_USE_TRAFILATURA", "1").strip().lower() in (
    "1",
    "true",
    "yes",
)
# Ghép sapo/đoạn mở đầu nếu có trong HTML nhưng không nằm trong kết quả trafilatura
FETCH_MERGE_LEAD = os.environ.get("FETCH_MERGE_LEAD", "1").strip().lower() in (
    "1",
    "true",
    "yes",
)


class FetchUrlError(Exception):
    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(message)


def _strip_article_noise(html: str) -> str:
    """
    Gỡ các khối thường trùng lặp hoặc không cần cho tóm tắt (ví dụ Cafef/VnExpress/Dân trí):
    tiêu đề bài, sapo trùng (link data-prop=sapo), breadcrumb (data-content-name article-breadcrumb),
    khối meta đầu bài (avatar + time), tin liên quan, figure, khối tác giả/credit.
    """
    soup = BeautifulSoup(html, "html.parser")
    for el in soup.select(
        "h1.title, "
        "h1[data-role='title'], "
        "h1[data-slot='title'], "
        "[data-slot='title'], "
        "a[data-prop='sapo'], "
        "a[data-content-name='article-breadcrumb'], "
        "a[data-content-piece^='article-breadcrumb'], "
        "div.dt-flex.dt-items-center.dt-gap-1.dt-h-6, "
        "ul.tinlienquan, "
        "ul[data-marked-zoneid='cafef_detail_relatesnews'], "
        "figure, "
        ".author-name, .article__author, .article-author, .detail-author, "
        ".byline, .post-author, .news-author, .writer-name, .writer, "
        "[data-role='author'], [data-type='author'], "
        ".info-author, .name-author, .signature, .article-credit, .article__credit, "
        ".author-wrap, .author_detail, .list-news-authors, "
        ".author_mail, p.author_mail, .mail-author, "
        ".detail__author, .cms-author, .article-source-name"
    ):
        el.decompose()
    return str(soup)


def _strip_trailing_author_line(text: str) -> str:
    """
    Bỏ dòng cuối nếu giống chữ ký tên tác giả (vd. 'Lưu Quý') — thận trọng để không cắt câu ngắn hợp lệ.
    """
    raw = text.rstrip()
    if not raw:
        return text
    lines = [ln.rstrip() for ln in raw.splitlines()]
    while lines and not lines[-1].strip():
        lines.pop()
    if len(lines) < 2:
        return text
    # Bài quá ngắn: không đoán dòng cuối là tác giả (tránh cắt nhầm).
    if len(lines) < 5:
        return text
    last = lines[-1].strip()
    if len(last) > 52 or len(last) < 2:
        return text
    if re.search(r"\d", last):
        return text
    low = last.lower()
    if any(x in low for x in ("http://", "https://", "www.", "@", "theo ", "nguồn:", "ảnh:")):
        return text
    words = last.split()
    if len(words) < 2 or len(words) > 5:
        return text
    if re.search(r"[.!?…]\s*$", last):
        return text
    if not re.fullmatch(r"[\w\s\-']+", last, flags=re.UNICODE):
        return text
    return "\n".join(lines[:-1]).rstrip()


def _validate_http_url(url: str) -> str:
    u = url.strip()
    p = urlparse(u)
    if p.scheme not in ("http", "https"):
        raise FetchUrlError("INVALID_URL", "URL phải dùng giao thức http hoặc https.")
    if not p.netloc:
        raise FetchUrlError("INVALID_URL", "URL thiếu hostname.")
    return u


def _normalize_for_match(s: str) -> str:
    return " ".join(s.split())


def _paragraph_missing_from_extract(para, extracted_norm):
    para = _normalize_for_match(para)
    extracted_norm = _normalize_for_match(extracted_norm)

    return para not in extracted_norm


def _first_missing_lead_block(html: str, extracted: str) -> str | None:
    """
    Tìm sapo / đoạn dẫn / <p> đầu trong vùng bài viết mà trafilatura thường bỏ sót.
    """
    extracted_norm = _normalize_for_match(extracted)
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "template"]):
        tag.decompose()

    # Ưu tiên .description (VnExpress: sapo thường là sibling của h1, *trên* article — nằm trong
    # khối class kiểu header-detail). Không gọi _is_boilerplate_ancestor ở đây vì từ "header"
    # trong class tổ tiên đang làm bỏ nhầm p.description.
    for sel in (
        ".description",
        "p.description",
        ".knc-sapo",
        ".detail-sapo",
        ".lead",
        ".sapo",
        ".detail-content > .description",
        ".content-detail .description",
    ):
        for el in soup.select(sel):
            t = _normalize_for_match(el.get_text())
            if _paragraph_missing_from_extract(t, extracted_norm):
                return t

    roots = soup.select(
        "article, main article, [itemprop='articleBody'], "
        ".article-detail, .detail-content, .ArticleDetail, .knc-content, main"
    )
    if not roots:
        roots = [soup.body] if soup.body else []

    for root in roots:
        if root is None:
            continue

        # Ưu tiên khối sapo / tóm tắt / lead (thường nằm ngay dưới tiêu đề)
        for sel in (
            "[class*='sapo']",
            "[class*='Sapo']",
            "[class*='summary']",
            "[class*='lead']",
            "[class*='excerpt']",
            "[class*='subhead']",
        ):
            for el in root.select(sel):
                if _is_boilerplate_ancestor(el):
                    continue
                t = _normalize_for_match(el.get_text())
                if _paragraph_missing_from_extract(t, extracted_norm):
                    return t

        # Sau đó lấy <p> đầu tiên đủ dài trong thân bài
        for p in root.find_all("p", recursive=True):
            if _is_boilerplate_ancestor(p):
                continue
            t = _normalize_for_match(p.get_text())
            if _paragraph_missing_from_extract(t, extracted_norm):
                return t

    return None


def _is_boilerplate_ancestor(el) -> bool:
    """
    Tránh sidebar/footer/nav. Không dùng chuỗi 'header' trần — sẽ loại nhầm khối tiêu đề bài
    (header-detail, v.v.) chứa h1 + p.description.
    """
    for parent in el.parents:
        if parent is None or not hasattr(parent, "get"):
            continue
        cls = " ".join(parent.get("class") or []).lower()
        role = (parent.get("role") or "").lower()
        id_ = (parent.get("id") or "").lower()
        if any(
            x in cls or x in id_
            for x in (
                "nav",
                "menu",
                "footer",
                "sidebar",
                "comment",
                "social",
                "related-post",
                "related_news",
            )
        ):
            return True
        # Chỉ header toàn trang / menu, không phải khối tiêu đề bài viết
        for hint in (
            "site-header",
            "page-header",
            "top-header",
            "global-header",
            "main-header",
        ):
            if hint in cls or hint in id_:
                return True
        if role in ("navigation", "complementary"):
            return True
    return False


def _merge_lead(html: str, extracted: str) -> str:
    """sapo (nếu thiếu trong trích trafilatura) → thân bài."""
    if not extracted.strip():
        return extracted
    if not FETCH_MERGE_LEAD:
        return extracted
    lead = _first_missing_lead_block(html, extracted)
    if not lead:
        return extracted
    return f"{lead}\n\n{extracted}".strip()


def _html_to_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "template"]):
        tag.decompose()
    text = soup.get_text(separator="\n")
    lines = [ln.strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln]
    out = "\n".join(lines)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


def _extract_article_trafilatura(html: str, url: str) -> str:
    """
    Trích phần nội dung bài chính (không ghép tiêu đề riêng); bỏ menu, footer, comment...
    Import lazy để thiếu gói vẫn khởi động được API (fallback BeautifulSoup).
    """
    global _trafilatura_missing_logged
    try:
        from trafilatura import extract
    except ImportError:
        if not _trafilatura_missing_logged:
            logger.warning(
                "Chưa cài trafilatura — dùng fallback HTML. "
                "Cài đúng môi trường chạy uvicorn: pip install trafilatura lxml_html_clean"
            )
            _trafilatura_missing_logged = True
        return ""

    # favor_precision dễ cắt mất sapo/đoạn ngay sau tiêu đề; ưu tiên recall để giữ đủ thân bài.
    # Có thể tắt bằng TRAFILATURA_FAVOR_PRECISION=1 nếu muốn ít nhiễu hơn.
    favor_precision = os.environ.get("TRAFILATURA_FAVOR_PRECISION", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )
    favor_recall = not favor_precision

    body = extract(
        html,
        url=url,
        include_comments=False,
        include_tables=True,
        favor_precision=favor_precision,
        favor_recall=favor_recall,
        no_fallback=False,
        include_links=False,
        deduplicate=True,
    )
    return (body or "").strip()


async def fetch_plain_text_from_url(url: str) -> str:
    u = _validate_http_url(url)
    timeout = httpx.Timeout(FETCH_URL_TIMEOUT_SEC, connect=10.0)
    headers = {
        "User-Agent": os.environ.get(
            "FETCH_URL_USER_AGENT",
            "textsum-api/1.0 (fetch-text; +https://github.com)",
        ),
        "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.8",
    }
    try:
        async with httpx.AsyncClient(
            timeout=timeout,
            follow_redirects=True,
            headers=headers,
        ) as client:
            resp = await client.get(u)
    except httpx.TimeoutException as e:
        raise FetchUrlError(
            "FETCH_TIMEOUT",
            f"Hết thời gian tải trang ({FETCH_URL_TIMEOUT_SEC}s).",
        ) from e
    except httpx.RequestError as e:
        raise FetchUrlError(
            "FETCH_FAILED",
            f"Không tải được URL: {e!s}",
        ) from e

    if resp.status_code >= 400:
        raise FetchUrlError(
            "FETCH_FAILED",
            f"Máy chủ trả HTTP {resp.status_code}.",
        )

    ctype = (resp.headers.get("content-type") or "").lower()
    if "html" not in ctype and "xml" not in ctype:
        raw = resp.text.strip()
        if not raw:
            raise FetchUrlError("FETCH_FAILED", "Phản hồi rỗng hoặc không phải HTML.")
        text = raw[:MAX_FETCH_TEXT_CHARS]
        return text

    html = _strip_article_noise(resp.text)
    text = ""
    if FETCH_USE_TRAFILATURA:
        try:
            text = _extract_article_trafilatura(html, u)
            if text.strip():
                text = _merge_lead(html, text)
        except Exception as e:
            logger.warning("trafilatura lỗi, dùng fallback HTML: %s", e)

    if not text.strip():
        text = _html_to_text(html)

    if not text:
        raise FetchUrlError("FETCH_FAILED", "Không trích được văn bản từ trang.")
    text = _strip_trailing_author_line(text)
    if len(text) > MAX_FETCH_TEXT_CHARS:
        text = text[:MAX_FETCH_TEXT_CHARS].rsplit("\n", 1)[0]
    return text
