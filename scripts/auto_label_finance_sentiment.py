from __future__ import annotations

import argparse
import json
import os
import re
import time
import random
from pathlib import Path

import httpx
import pandas as pd

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None


DEFAULT_MODEL = "gemma-3-27b-it"
DEFAULT_INPUT = "datasets/finance/finance_val.csv"
DEFAULT_OUTPUT = "datasets/finance/finance_val_sentiment.csv"


def _load_env() -> None:
    if load_dotenv is None:
        return
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")


def _build_prompt(summary: str) -> str:
    return (
        "Bạn là chuyên gia phân tích tài chính.\n"
        "Hãy phân loại sắc thái của đoạn tóm tắt tin tức sau đây thành một trong ba nhãn:\n"
        "0: Tiêu cực (tin xấu, giá giảm, thua lỗ, rủi ro pháp lý, bị siết quản lý, bị điều tra, bị xử phạt, hạn chế hoạt động kinh doanh)\n"
        "1: Trung lập (tin tức sự kiện, thông báo, thay đổi chính sách, quy định không mang tính tiêu cực rõ ràng)\n"
        "2: Tích cực (tin tốt, tăng trưởng, lợi nhuận, mở rộng kinh doanh, tín hiệu tích cực)\n\n"
        "Chỉ trả về đúng một ký tự số duy nhất: 0 hoặc 1 hoặc 2.\n"
        "Không giải thích.\n\n"
        f"Văn bản: {summary.strip()}"
    )


def _extract_label(text: str) -> int | None:
    m = re.search(r"\b([012])\b", text.strip())
    if not m:
        return None
    return int(m.group(1))


def _generate_with_gemma(
    summary: str,
    api_key: str,
    model: str,
    timeout_sec: float,
    client: httpx.Client,
) -> int:
    model_path = model if model.startswith("models/") else f"models/{model}"
    url = f"https://generativelanguage.googleapis.com/v1beta/{model_path}:generateContent"
    payload = {
        "contents": [{"role": "user", "parts": [{"text": _build_prompt(summary)}]}],
        "generationConfig": {
            "temperature": 0.0,
            "maxOutputTokens": 8,
        },
    }
    _ = timeout_sec
    resp = client.post(url, params={"key": api_key}, json=payload)
    if resp.status_code >= 400:
        raise RuntimeError(f"Gemma API HTTP {resp.status_code}: {resp.text[:400]}")
    data = resp.json()
    candidates = data.get("candidates") or []
    if not candidates:
        raise RuntimeError("Gemma API không trả về candidates.")
    parts = ((candidates[0].get("content") or {}).get("parts") or [])
    raw = "".join(str(p.get("text", "")) for p in parts).strip()
    label = _extract_label(raw)
    if label is None:
        raise RuntimeError(f"Không parse được nhãn từ output: {raw[:100]}")
    return label


def _is_quota_error(err: Exception) -> bool:
    s = str(err)
    return "HTTP 429" in s or "quota" in s.lower() or "rate limit" in s.lower()


def label_dataset(
    input_csv: str,
    output_csv: str,
    api_key: str,
    model: str,
    timeout_sec: float,
    sleep_sec: float,
    sleep_jitter_sec: float,
    log_every: int,
    retry_wait_sec: float,
    max_retries_429: int,
    checkpoint_path: str,
    checkpoint_every: int,
    max_rows: int = 0,
) -> None:
    df = pd.read_csv(input_csv)
    if "summary" not in df.columns:
        raise ValueError("Thiếu cột 'summary' trong file CSV.")

    total = len(df) if max_rows <= 0 else min(len(df), max_rows)
    sentiments: list[int] = []
    start_idx = 0

    ckpt_file = Path(checkpoint_path)
    if ckpt_file.exists():
        try:
            ckpt = json.loads(ckpt_file.read_text(encoding="utf-8"))
            ckpt_sent = ckpt.get("sentiments") or []
            start_idx = min(int(ckpt.get("next_idx", 0)), total)
            if len(ckpt_sent) == start_idx:
                sentiments = list(ckpt_sent)
                print(f"[INFO] resume từ checkpoint: next_idx={start_idx}", flush=True)
            else:
                print("[WARN] checkpoint không khớp, chạy lại từ đầu.", flush=True)
                start_idx = 0
                sentiments = []
        except Exception as e:
            print(f"[WARN] không đọc được checkpoint: {e!s}. Chạy lại từ đầu.", flush=True)
            start_idx = 0
            sentiments = []

    def save_checkpoint(next_idx: int) -> None:
        payload = {
            "input_csv": str(Path(input_csv).resolve()),
            "output_csv": str(Path(output_csv).resolve()),
            "model": model,
            "total": total,
            "next_idx": next_idx,
            "sentiments": sentiments,
        }
        ckpt_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    timeout = httpx.Timeout(timeout_sec, connect=10.0)
    with httpx.Client(timeout=timeout) as client:
        for idx in range(start_idx, total):
            summary = str(df.iloc[idx]["summary"] or "").strip()
            if not summary:
                raise RuntimeError(f"Row {idx} có summary rỗng.")

            attempts = 0
            while True:
                try:
                    label = _generate_with_gemma(summary, api_key, model, timeout_sec, client)
                    break
                except Exception as e:
                    attempts += 1
                    if _is_quota_error(e) and attempts <= max_retries_429:
                        print(
                            f"[WARN] row={idx} gặp 429/quota, chờ {retry_wait_sec:.0f}s rồi retry "
                            f"({attempts}/{max_retries_429})...",
                            flush=True,
                        )
                        time.sleep(retry_wait_sec)
                        continue
                    raise

            sentiments.append(label)
            done = idx + 1
            if checkpoint_every > 0 and (done % checkpoint_every == 0 or done == total):
                save_checkpoint(done)
                print(f"[INFO] checkpoint saved {done}/{total}", flush=True)
            if log_every > 0 and (done % log_every == 0 or done == total):
                pct = (done * 100.0) / total
                print(f"[PROGRESS] {done}/{total} ({pct:.1f}%) label={label}", flush=True)
            if sleep_sec > 0:
                delay = sleep_sec + (random.uniform(0, sleep_jitter_sec) if sleep_jitter_sec > 0 else 0.0)
                time.sleep(delay)

    out = df.iloc[:total].copy()
    out["sentiment"] = sentiments
    out.to_csv(output_csv, index=False, encoding="utf-8-sig")
    if ckpt_file.exists():
        ckpt_file.unlink()
        print("[INFO] checkpoint cleared.", flush=True)
    print(f"[DONE] saved: {output_csv}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Auto-label sentiment cho summary tài chính bằng Gemma."
    )
    p.add_argument("--input", default=DEFAULT_INPUT, help="Đường dẫn CSV đầu vào.")
    p.add_argument("--output", default=DEFAULT_OUTPUT, help="Đường dẫn CSV đầu ra.")
    p.add_argument("--model", default=DEFAULT_MODEL, help="Tên model, ví dụ gemma-3-27b-it.")
    p.add_argument("--max-rows", type=int, default=0, help="Giới hạn số dòng để chạy thử.")
    p.add_argument("--timeout", type=float, default=30.0, help="Timeout cho mỗi request (giây).")
    p.add_argument("--sleep", type=float, default=2.0, help="Delay nền giữa các request (giây).")
    p.add_argument("--sleep-jitter", type=float, default=0.0, help="Jitter ngẫu nhiên cộng thêm vào sleep (giây).")
    p.add_argument("--log-every", type=int, default=1, help="In tiến trình mỗi N bản ghi.")
    p.add_argument("--retry-wait", type=float, default=20.0, help="Thời gian chờ trước khi retry khi gặp 429 (giây).")
    p.add_argument("--max-retries-429", type=int, default=3, help="Số lần retry tối đa cho lỗi 429/quota.")
    p.add_argument(
        "--checkpoint",
        default="datasets/finance/finance_sentiment.checkpoint.json",
        help="Đường dẫn file checkpoint để resume.",
    )
    p.add_argument("--checkpoint-every", type=int, default=10, help="Lưu checkpoint mỗi N bản ghi.")
    return p.parse_args()


def main() -> None:
    _load_env()
    args = parse_args()
    api_key = (os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("Thiếu GOOGLE_API_KEY hoặc GEMINI_API_KEY trong môi trường.")

    label_dataset(
        input_csv=args.input,
        output_csv=args.output,
        api_key=api_key,
        model=args.model,
        timeout_sec=args.timeout,
        sleep_sec=args.sleep,
        sleep_jitter_sec=args.sleep_jitter,
        log_every=args.log_every,
        retry_wait_sec=args.retry_wait,
        max_retries_429=args.max_retries_429,
        checkpoint_path=args.checkpoint,
        checkpoint_every=args.checkpoint_every,
        max_rows=args.max_rows,
    )


if __name__ == "__main__":
    main()
