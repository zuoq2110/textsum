# -*- coding: utf-8 -*-
import pandas as pd
import json
import re
import numpy as np
from rouge_score import rouge_scorer
import argparse
import os
from tqdm import tqdm
from underthesea import word_tokenize, sent_tokenize

class OracleLabelsCreator:
    def __init__(self, top_k=5):
        self.scorer = rouge_scorer.RougeScorer(
            ['rouge1', 'rouge2', 'rougeL'], use_stemmer=False
        )
        self.top_k = top_k
        self.MIN_GAIN_THRESHOLD = 0.01  # Minimum ROUGE gain for greedy sentence addition

    # =========================
    # 1. CLEANING LOGIC
    # =========================
    def is_garbage_footer(self, sentence):
        """Return True if a sentence looks like footer/noise content."""
        s = str(sentence).strip()
        
        # Very short lines are often bylines or noise.
        if len(s.split()) < 5: 
            return True

        # Source/baseline prefixes commonly found in news metadata.
        keywords = ['Theo', 'Nguồn', 'Ảnh:', 'Video:', 'Bài:', 'Tác giả:', 'Thực hiện:', 'Reuters', 'VNA', 'AFP', 'AP']
        if any(s.lower().startswith(k.lower()) for k in keywords):
            return True

        # Entire sentence wrapped in brackets is usually metadata.
        if (s.startswith('(') and s.endswith(')')) or (s.startswith('[') and s.endswith(']')):
            return True

        # Leading punctuation marker.
        if re.match(r'^[\/\.\-]+\s+', s):
            return True
            
        # Contact info often appears in footers.
        if re.search(r'(@|09\d{8}|01\d{9})', s):
            return True

        # Likely author name pattern ending with a period.
        if re.match(r'^[A-ZÀÁẢÃẠÂẦẤẨẪẬĂẰẮẲẴẶÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰÝỲỶỸỴĐ][a-zàáảãạâầấẩẫậăằắẳẵặèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựýỳỷỹỵđ]+\s+[A-ZÀÁẢÃẠÂẦẤẨẪẬĂẰẮẲẴẶÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰÝỲỶỸỴĐ][a-zàáảãạâầấẩẫậăằắẳẵặèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựýỳỷỹỵđ]*\.$', s):
            return True

        # Source provider tokens with word boundaries to avoid false positives.
        source_keywords = ['reuters', 'afp', 'ap', 'vna', 'guardian', 'times', 'post', 'bbc', 'cnn']
        if any(re.search(r'\b' + re.escape(keyword) + r'\b', s, re.IGNORECASE) for keyword in source_keywords):
            return True

        # Repeated punctuation often indicates noisy fragments.
        if re.search(r'[\.]{2,}|[\-]{2,}', s):
            return True

        return False

    def smart_sentence_tokenize(self, text):
        """
        Sentence splitting with abbreviation and number protection.

        Handles:
        - Thousand separators: 8.500, 1.000, 30.000
        - Abbreviations: TP. HCM, Mr. John
        - Real sentence-ending punctuation
        """
        if not text or pd.isna(text):
            return []
        
        text = str(text).strip()
        if not text:
            return []
        
        # Step 1: Protect thousand separators.
        protected_text = re.sub(r'(\d+)\.(\d{3})', r'\1DOTTHOUSAND\2', text)
        
        # Step 2: Protect abbreviations from complex to simple patterns.
        
        # 2a) Multi-dot abbreviations: M.U., U.S., U.S.A., T.P.H.C.M.
        protected_text = re.sub(
            r'\b([A-Z]\.){2,}',
            lambda m: m.group(0).replace('.', 'DOTABBREV'),
            protected_text
        )
        
        # 2b) City-name patterns like: TP. HCM, Tp.HCM, TP. Ha Noi.
        protected_text = re.sub(
            r'\b(T[pP]\.)\s*([A-ZÀÁẢÃẠÂẦẤẨẪẬĂẰẮẲẴẶÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰÝỲỶỸỴĐ][a-zA-ZÀÁẢÃẠÂẦẤẨẪẬĂẰẮẲẴẶÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰÝỲỶỸỴĐÀÁẢÃẠÂẦẤẨẪẬĂẰẮẲẴẶÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰÝỲỶỸỴĐ]*(?:\s+[A-ZÀÁẢÃẠÂẦẤẨẪẬĂẰẮẲẴẶÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰÝỲỶỸỴĐ][a-zA-ZÀÁẢÃẠÂẦẤẨẪẬĂẰẮẲẴẶÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰÝỲỶỸỴĐÀÁẢÃẠÂẦẤẨẪẬĂẰẮẲẴẶÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰÝỲỶỸỴĐ]*)*)',
            lambda m: m.group(0).replace('.', 'DOTABBREV'),
            protected_text
        )
        
        # 2c) Uppercase abbreviations before lowercase words.
        protected_text = re.sub(
            r'\b([A-Z]{2,5}\.)(?=\s+[a-zàáảãạâầấẩẫậăằắẳẵặèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựýỳỷỹỵđ])',
            lambda m: m.group(0).replace('.', 'DOTABBREV'),
            protected_text
        )
        
        # 2d) Title-like abbreviations: Mr., Dr., etc.
        protected_text = re.sub(
            r'\b([A-Z][a-z]{1,3}\.)(?=\s)',
            lambda m: m.group(0).replace('.', 'DOTABBREV'),
            protected_text
        )
        
        # Step 3: Split by sentence punctuation followed by a likely sentence start.
        sentences = re.split(r'([.!?]+)\s*(?=[A-ZÀÁẢÃẠÂẦẤẨẪẬĂẰẮẲẴẶÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰÝỲỶỸỴĐ\(\[])', protected_text)
        
        # Step 4: Reattach punctuation to each sentence.
        final_sentences = []
        i = 0
        while i < len(sentences):
            if sentences[i].strip():
                sentence = sentences[i].strip()
                if i + 1 < len(sentences) and re.match(r'^[.!?]+$', sentences[i + 1].strip()):
                    sentence += sentences[i + 1].strip()
                    i += 2
                else:
                    i += 1
                
                # Restore protected markers.
                sentence = re.sub(r'(\d+)DOTTHOUSAND(\d{3})', r'\1.\2', sentence)
                sentence = sentence.replace('DOTABBREV', '.')
                
                if sentence:
                    final_sentences.append(sentence)
            else:
                i += 1
        
        return final_sentences

    def clean_and_tokenize(self, text):
        """
        Split text into sentences and remove noisy fragments.
        """
        if not text or pd.isna(text):
            return []
            
        text = str(text).strip()
        if not text: return []

        # Step 1: Robust sentence split.
        sentences = self.smart_sentence_tokenize(text)

        # Step 2: Remove noisy footer lines from bottom to top.
        while len(sentences) > 0:
            last_sent = sentences[-1]
            if self.is_garbage_footer(last_sent):
                sentences.pop()
            else:
                break
        
        # Step 3: Remove short/noisy lines in the body.
        cleaned_sentences = []
        for s in sentences:
            s_stripped = s.strip()
            if len(s_stripped.split()) < 5:
                continue
            if s_stripped.lower().startswith(('ảnh:', 'nguồn:', 'video:', 'bài:')):
                continue
            cleaned_sentences.append(s_stripped)
        
        return cleaned_sentences

    # =========================
    # 2. UTILS
    # =========================
    def count_tokens(self, text):
        if not text or pd.isna(text):
            return 0
        return len(re.findall(r'\b\w+\b', str(text)))

    def word_segment(self, text):
        """Word segmentation for Vietnamese ROUGE computation."""
        if not text: return ""
        try:
            return word_tokenize(text, format="text")
        except:
            return text

    # =========================
    # 3. ORACLE GREEDY LOGIC
    # =========================
    def rouge_score(self, candidate, reference):
        if not candidate or not reference: return 0.0
        try:
            scores = self.scorer.score(reference, candidate)
            # Weighted ROUGE blend.
            return (0.3 * scores['rouge1'].fmeasure + 
                    0.5 * scores['rouge2'].fmeasure + 
                    0.2 * scores['rougeL'].fmeasure)
        except:
            return 0.0

    def create_oracle_labels(self, content, summary):
        sentences = self.clean_and_tokenize(content)
        
        if not sentences or not summary:
            return [], []

        # Greedy selection over candidate sentences.
        sentences_ws = [self.word_segment(s) for s in sentences]
        summary_ws = self.word_segment(summary)
        
        # Filter very short candidates.
        valid_indices = [i for i, s in enumerate(sentences) if self.count_tokens(s) >= 5]
        
        if not valid_indices:
            return sentences, [0] * len(sentences)

        # 1) Keep sentences with positive ROUGE-1 overlap.
        scored = []
        for i in valid_indices:
            try:
                rouge1_score = self.scorer.score(summary_ws, sentences_ws[i])['rouge1'].fmeasure
                if rouge1_score > 0:
                    total_score = self.rouge_score(sentences_ws[i], summary_ws)
                    scored.append((i, total_score, rouge1_score))
            except:
                continue
        
        scored.sort(key=lambda x: x[1], reverse=True)
        candidate_indices = [i for i, _, _ in scored]

                # 2) Greedy selection while ROUGE keeps improving.
        selected_indices = []
        current_best_score = 0.0
        
        while True:
            best_gain = 0.0
            best_idx = None
            
            for i in candidate_indices:
                if i in selected_indices: continue
                
                current_block = " ".join([sentences_ws[x] for x in selected_indices] + [sentences_ws[i]])
                score = self.rouge_score(current_block, summary_ws)
                
                gain = score - current_best_score
                if gain > self.MIN_GAIN_THRESHOLD and gain > best_gain:
                    best_gain = gain
                    best_idx = i
            
            if best_idx is not None:
                selected_indices.append(best_idx)
                current_best_score += best_gain
            else:
                break

        labels = [1 if i in selected_indices else 0 for i in range(len(sentences))]
        return sentences, labels

    # =========================
    # 4. DATASET PROCESSING
    # =========================
    def process_dataset(self, df, output_file):
        results = []
        print(f"🔄 Processing {len(df)} samples...")
        
        for row in tqdm(df.itertuples(), total=len(df)):
            if pd.isna(row.content) or pd.isna(row.summary):
                continue
                
            sentences, labels = self.create_oracle_labels(str(row.content), str(row.summary))
            
            if not sentences: continue

            # Keep only samples with at least one selected sentence.
            if sum(labels) > 0:
                selected = [s for i, s in enumerate(sentences) if labels[i] == 1]
                
                result = {
                    "sentences": sentences,
                    "labels": labels,
                    "num_selected": sum(labels),
                    "total_sentences": len(sentences),
                    "summary_tokens": self.count_tokens(row.summary),
                    "oracle_tokens": sum(self.count_tokens(s) for s in selected),
                }
                results.append(result)

        print(f"📊 Extracted {len(results)} valid samples.")
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"✅ Saved to {output_file}")

# =========================
# MAIN
# =========================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="all", choices=["train", "val", "test", "all"])
    args = parser.parse_args()

    oracle = OracleLabelsCreator(top_k=5)
    splits = ["train", "val", "test"] if args.dataset == "all" else [args.dataset]

    for split in splits:
        # Finance dataset paths.
        input_path = f"datasets/finance/finance_{split}.csv"
        output_path = f"formatted_oracle_finance/finance_{split}.json"
        
        # Create output folder if needed.
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        if not os.path.exists(input_path):
            print(f"⚠️ File not found: {input_path}")
            continue

        print(f"\n{'='*60}")
        print(f"Processing {split.upper()} set")
        print(f"{'='*60}")
        
        df = pd.read_csv(input_path)
        oracle.process_dataset(df, output_path)

if __name__ == "__main__":
    main()
