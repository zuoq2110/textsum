"""
Inference extractive bằng checkpoint PhoBERTSummarizer trên Hugging Face
(ví dụ duong2110/phobert_finance_vi, thư mục phobert_finance_summarizer/).
"""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache

import torch
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

from extractive.phobert_summarizer import PhoBERTSummarizer


def _use_extra_features() -> bool:
    v = (os.environ.get("PHOBERT_FINANCE_EXTRA_FEATURES") or "1").strip().lower()
    return v not in ("0", "false", "no", "")


@lru_cache(maxsize=1)
def _finance_feature_extractor():
    from extractive.feature_extraction import FinancialFeatureExtractor

    return FinancialFeatureExtractor()


def _split_sentences(text: str) -> list[str]:
    t = text.strip()
    if not t:
        return []
    chunks = re.split(r"(?<=[.!?…])\s+|\n+", t)
    return [c.strip() for c in chunks if c.strip()]


@lru_cache(maxsize=4)
def _load_finance_bundle(repo_id: str, subfolder: str) -> tuple:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg_path = hf_hub_download(repo_id, f"{subfolder}/config.json")
    with open(cfg_path, encoding="utf-8") as f:
        cfg = json.load(f)

    base_model = cfg.get("base_model", "vinai/phobert-base")
    extra_dim = int(cfg.get("extra_feature_dim", 0))
    layers = int(cfg.get("inter_sentence_transformer_layers", 2))
    heads = int(cfg.get("inter_sentence_heads", 8))
    max_sent_len = int(cfg.get("max_sentence_length", 128))
    max_sents = int(cfg.get("max_sentences", 60))

    model = PhoBERTSummarizer(
        model_name=base_model,
        freeze_phobert=True,
        use_inter_sent_transformer=True,
        inter_sent_layers=layers,
        inter_sent_heads=heads,
        extra_feature_dim=extra_dim,
    )

    weights_path = hf_hub_download(repo_id, f"{subfolder}/pytorch_model.bin")
    try:
        state = torch.load(weights_path, map_location=device, weights_only=False)
    except TypeError:
        state = torch.load(weights_path, map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if any(k.startswith("module.") for k in state):
        state = {k.replace("module.", "", 1): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)

    # Repo checkpoint có tokenizer_config.json (model_type tùy biến) khiến AutoTokenizer từ folder lỗi;
    # dùng tokenizer của base PhoBERT — cùng BPE/vocab với train.
    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=False)
    model.eval()
    model.to(device)
    return model, tokenizer, device, max_sent_len, max_sents, extra_dim


def run_finance_extractive_summarize(
    text: str,
    length: str,
    repo_id: str,
    length_bounds: dict[str, tuple[int, int]],
    *,
    subfolder: str = "phobert_finance_summarizer",
) -> str:
    sents = _split_sentences(text)
    if len(sents) < 2:
        return text.strip()[:500].strip()

    lo, hi = length_bounds.get(length, (3, 5))
    k = min(len(sents), max(lo, min(hi, len(sents))))

    model, tokenizer, device, max_sent_len, max_sents, extra_dim = _load_finance_bundle(
        repo_id, subfolder
    )

    n_doc = len(sents)
    n_use = min(n_doc, max_sents)
    batch_sents = sents[:n_use]

    input_ids = torch.zeros(1, max_sents, max_sent_len, dtype=torch.long, device=device)
    attention_mask = torch.zeros(1, max_sents, max_sent_len, dtype=torch.long, device=device)
    sentence_mask = torch.zeros(1, max_sents, dtype=torch.bool, device=device)

    for i, sent in enumerate(batch_sents):
        enc = tokenizer(
            sent,
            max_length=max_sent_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        input_ids[0, i] = enc["input_ids"][0].to(device)
        attention_mask[0, i] = enc["attention_mask"][0].to(device)
        sentence_mask[0, i] = True

    extra = None
    if extra_dim > 0:
        extra = torch.zeros(1, max_sents, extra_dim, device=device, dtype=torch.float32)
        if _use_extra_features():
            # Cùng tập câu đưa vào PhoBERT (đầu văn bản, tối đa max_sents) — khớp u-shape trong train.
            mat = _finance_feature_extractor().extract_matrix(batch_sents)
            for i, row in enumerate(mat):
                if i >= max_sents:
                    break
                for j, val in enumerate(row):
                    if j < extra_dim:
                        extra[0, i, j] = float(val)

    with torch.no_grad():
        out = model.predict(
            input_ids,
            attention_mask,
            sentence_mask,
            extra_features=extra,
            threshold=0.5,
        )
    probs = out["probabilities"][0, :n_use]

    order = probs.argsort(descending=True)
    top_idx = set(order[:k].tolist())
    selected = [sents[i] for i in range(n_doc) if i in top_idx]
    return " ".join(selected)
