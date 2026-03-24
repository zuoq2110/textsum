# -*- coding: utf-8 -*-
"""
Feature extraction module for scoring sentences in Vietnamese financial documents.

Included features (6D vector):
0. U-Shape Position
1. Financial Metrics Density
2. Authority Entities & Tickers
3. Future & Action Keywords
4. Enumeration Penalty
5. Context/Quote Penalty
"""

import re
import numpy as np
from typing import List, Dict, Tuple
from underthesea import ner  # Named Entity Recognition


class FinancialFeatureExtractor:
    """Extract features for extractive summarization of financial documents."""
    
    def __init__(self):
        """Initialize dictionaries and regex patterns."""
        
        # Common stock ticker dictionary (extendable)
        self.stock_tickers = {
            'VCB', 'VNM', 'HPG', 'VHM', 'VIC', 'VJC', 'MBB', 'TCB', 'CTG', 'ACB',
            'BID', 'MSN', 'VPB', 'FPT', 'GAS', 'PLX', 'SSI', 'MWG', 'VRE', 'VND',
            'HDB', 'STB', 'TPB', 'VCG', 'GVR', 'POW', 'PVD', 'SAB', 'VCI', 'SHB'
        }
        
        # Authority/government organization keywords
        self.authority_keywords = {
            'Bộ Tài chính', 'Ngân hàng Nhà nước', 'NHNN', 'Chính phủ',
            'Ủy ban Chứng khoán', 'UBCK', 'HOSE', 'HNX', 'BIDV', 
            'Vietcombank', 'Vietinbank', 'Agribank', 'MB',
            'Bộ Kế hoạch và Đầu tư', 'Quốc hội', 'Thủ tướng',
            'Thanh tra Chính phủ', 'Tổng cục Thuế', 'Bộ Công Thương',
            'Sacombank', 'Techcombank', 'ACB', 'TPBank'
        }
        # Keep lowercase forms for case-insensitive matching
        self.authority_keywords_lower = {k.lower() for k in self.authority_keywords}
        
        # Future/action keywords
        self.future_action_keywords = {
            'dự báo', 'dự kiến', 'dự đoán', 'kế hoạch', 'khuyến nghị',
            'hiệu lực', 'áp dụng', 'thực hiện', 'triển khai', 'chốt lời',
            'tăng trưởng', 'giảm giá', 'tăng giá', 'mục tiêu', 'định hướng',
            'chiến lược', 'phát triển', 'mở rộng', 'điều chỉnh', 'ban hành',
            'sẽ', 'sắp', 'chuẩn bị', 'dự kiến', 'kỳ vọng', 'triển vọng'
        }
        
        # Enumeration patterns (for penalty)
        self.enumeration_patterns = [
            r'^\s*Thứ\s+(nhất|hai|ba|tư|năm|sáu|bảy|tám|chín|mười)',
            r'^\s*Một\s+là',
            r'^\s*Hai\s+là',
            r'^\s*Ba\s+là',
            r'^\s*Bốn\s+là',
            r'^\s*Năm\s+là',
            r'^\s*Bên\s+cạnh\s+đó',
            r'^\s*Ngoài\s+ra',
            r'^\s*Mặt\s+khác',
            r'^\s*Đồng\s+thời'
        ]
        
        # Countries/regions to detect secondary context
        self.foreign_countries = {
            'Mỹ', 'Trung Quốc', 'Nhật Bản', 'Hàn Quốc', 'Malaysia', 'Singapore',
            'Thái Lan', 'Indonesia', 'Philippines', 'Myanmar', 'Campuchia',
            'Ấn Độ', 'Châu Âu', 'EU', 'Đức', 'Pháp', 'Anh', 'nước ngoài',
            'thế giới', 'toàn cầu', 'quốc tế'
        }
        
        # Compile regex patterns once for better performance
        self._compile_patterns()
    
    def _compile_patterns(self):
        """Compile regex patterns for performance optimization."""
        
        # Currency pattern: 10.000 ty, 5 million USD, 3,5 ty dong
        self.money_pattern = re.compile(
            r'\b\d+[.,\s]*\d*\s*(tỷ|triệu|nghìn|ngàn|USD|đồng|VND|đô la|đô)\b',
            re.IGNORECASE
        )
        
        # Percentage pattern: 15%, 3.5%, +20%
        self.percent_pattern = re.compile(
            r'\b[\+\-]?\d+[.,]?\d*\s*%'
        )
        
        # Quantity/scale pattern: 500 people, 1000 companies, 2 million records
        self.quantity_pattern = re.compile(
            r'\b\d+[.,\s]*\d*\s*(người|doanh nghiệp|công ty|hồ sơ|đơn vị|tổ chức|ngân hàng)\b',
            re.IGNORECASE
        )
        
        # Stock ticker pattern: VCB, HPG (3 uppercase letters)
        self.ticker_pattern = re.compile(r'\b[A-Z]{3}\b')
        
        # Date pattern: 01/01/2025, month 1/2025, year 2025, quarter 2/2024
        self.date_pattern = re.compile(
            r'\b(\d{1,2}/\d{1,2}/\d{4}|\d{1,2}/\d{4}|tháng\s+\d{1,2}|năm\s+\d{4}|quý\s+[1-4])\b',
            re.IGNORECASE
        )
        
        # Compile enumeration patterns
        self.enumeration_regex = [re.compile(p, re.IGNORECASE) for p in self.enumeration_patterns]
    
    # =======================
    # GROUP 1: POSITIVE SIGNALS
    # =======================
    
    def feature_u_shape_position(self, sentence_idx: int, total_sentences: int) -> float:
        if total_sentences <= 1:
            return 1.0
        
        position = sentence_idx / (total_sentences - 1)
        score = -4 * (position - 0.5) ** 2 + 1.0
        
        # Extra boost for the first 3 and last 2 sentences
        if sentence_idx < 3:
            score = min(1.0, score + 0.2)
        elif sentence_idx >= total_sentences - 2:
            score = min(1.0, score + 0.15)
        
        return max(0.0, score)
    
    def feature_financial_metrics_density(self, sentence: str) -> float:
        count = 0
        count += len(self.money_pattern.findall(sentence))
        count += len(self.percent_pattern.findall(sentence))
        count += len(self.quantity_pattern.findall(sentence))
        
        # Normalize
        score = self._sigmoid_normalize(count, midpoint=3, steepness=0.5)
        return score
    
    def feature_authority_tickers_density(self, sentence: str) -> float:
        count = 0
        
        # 1. Count entities from NER (ORG only)
        try:
            entities = ner(sentence)
            org_count = sum(1 for word, tag, chunk, entity in entities if 'ORG' in entity)
            count += org_count
        except Exception:
            pass
        
        # 2. Count stock tickers from regex
        ticker_matches = self.ticker_pattern.findall(sentence)
        valid_tickers = [t for t in ticker_matches if t in self.stock_tickers]
        count += len(valid_tickers)
        
        # 3. Count authority keywords from dictionary (case-insensitive)
        sentence_lower = sentence.lower()
        for authority in self.authority_keywords_lower:
            if authority in sentence_lower:
                count += 1
                
        # Normalize
        score = self._sigmoid_normalize(count, midpoint=2, steepness=0.6)
        return score
    
    def feature_future_action_keywords(self, sentence: str) -> float:
        count = 0
        date_matches = self.date_pattern.findall(sentence)
        count += len(date_matches)
        
        sentence_lower = sentence.lower()
        for keyword in self.future_action_keywords:
            if keyword in sentence_lower:
                count += 1
                
        score = self._sigmoid_normalize(count, midpoint=1.5, steepness=0.8)
        return score
    
    # =======================
    # GROUP 2: NEGATIVE SIGNALS (PENALTY)
    # =======================
    
    def feature_enumeration_penalty(self, sentence: str) -> float:
        sentence_stripped = sentence.strip()
        for pattern in self.enumeration_regex:
            if pattern.match(sentence_stripped):
                return 1.0
        return 0.0
    
    def feature_context_quote_penalty(self, sentence: str) -> float:
        # 1. Check direct quotes
        if re.search(r'^".*"$', sentence.strip()):
            return 1.0
        
        quote_matches = re.findall(r'"([^"]{20,})"', sentence)
        if quote_matches:
            return 1.0
        
        # 2. Check foreign-country references
        for country in self.foreign_countries:
            if country in sentence:
                return 1.0
                
        return 0.0
    
    # =======================
    # EXTRACT ALL FEATURES
    # =======================
    
    def extract_features(self, sentences: List[str]) -> Dict[str, np.ndarray]:
        num_sentences = len(sentences)
        features = {
            'u_shape': np.zeros(num_sentences),
            'financial_metrics': np.zeros(num_sentences),
            'authority_tickers': np.zeros(num_sentences),
            'future_action': np.zeros(num_sentences),
            'enum_penalty': np.zeros(num_sentences),
            'context_penalty': np.zeros(num_sentences)
        }
        
        for idx, sentence in enumerate(sentences):
            features['u_shape'][idx] = self.feature_u_shape_position(idx, num_sentences)
            features['financial_metrics'][idx] = self.feature_financial_metrics_density(sentence)
            features['authority_tickers'][idx] = self.feature_authority_tickers_density(sentence)
            features['future_action'][idx] = self.feature_future_action_keywords(sentence)
            features['enum_penalty'][idx] = self.feature_enumeration_penalty(sentence)
            features['context_penalty'][idx] = self.feature_context_quote_penalty(sentence)
            
        return features
        
    def extract_matrix(self, sentences: List[str]) -> List[List[float]]:
        """
        Convert feature dict into a 2D matrix with shape [num_sentences, 6].
        """
        features_dict = self.extract_features(sentences)
        num_sentences = len(sentences)
        
        matrix = []
        for i in range(num_sentences):
            row = [
                float(features_dict['u_shape'][i]),
                float(features_dict['financial_metrics'][i]),
                float(features_dict['authority_tickers'][i]),
                float(features_dict['future_action'][i]),
                float(features_dict['enum_penalty'][i]),
                float(features_dict['context_penalty'][i])
            ]
            matrix.append(row)
            
        return matrix

    def compute_combined_score(self, features: Dict[str, np.ndarray], weights: Dict[str, float] = None) -> np.ndarray:
        if weights is None:
            weights = {
                'u_shape': 0.20,
                'financial_metrics': 0.25,
                'authority_tickers': 0.25,
                'future_action': 0.15,
                'enum_penalty': -0.10,
                'context_penalty': -0.15
            }
        num_sentences = len(features['u_shape'])
        scores = np.zeros(num_sentences)
        for feature_name, weight in weights.items():
            if feature_name in features:
                scores += weight * features[feature_name]
        return np.clip(scores, 0, 1)
    
    def _sigmoid_normalize(self, value: float, midpoint: float = 1.0, steepness: float = 1.0) -> float:
        return 1.0 / (1.0 + np.exp(-steepness * (value - midpoint)))


# =======================
# UPDATED TEST
# =======================
if __name__ == "__main__":
    test_sentences = [
        "bộ tài chính vừa công bố kết quả kinh doanh quý 1/2025 với lợi nhuận đạt 10.000 tỷ đồng, tăng 15% so với cùng kỳ.",
        "Thứ hai, chúng ta cần xem xét các yếu tố kinh tế vĩ mô.",
        "Dự kiến từ ngày 1/1/2026, chính sách mới sẽ có hiệu lực."
    ]
    
    extractor = FinancialFeatureExtractor()
    
    print("=" * 60)
    print("TEST extract_matrix (FOR PYTORCH)")
    print("=" * 60)
    
    matrix = extractor.extract_matrix(test_sentences)
    
    for i, row in enumerate(matrix):
        print(f"Sentence {i+1}:")
        print(f"Text: '{test_sentences[i]}'")
        print(f"Vector 6D: {[round(val, 3) for val in row]}\n")