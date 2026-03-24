# -*- coding: utf-8 -*-
"""
Script to add the extra_features field (6D vector) to oracle JSON files.

The 6D vector includes:
[0] U-Shape Position
[1] Financial Metrics Density
[2] Authority & Tickers Density  
[3] Future & Action Keywords
[4] Enumeration Penalty
[5] Context/Quote Penalty
"""

import json
import os
from tqdm import tqdm
from feature_extraction import FinancialFeatureExtractor


def add_extra_features_to_json(
    input_path: str,
    output_path: str = None,
    backup: bool = True
):
    """
    Add the extra_features field to an oracle JSON file.
    
    Args:
        input_path: Path to source JSON file
        output_path: Output JSON path (None = overwrite source file)
        backup: Whether to create a backup file
    """
    print("=" * 80)
    print(f"ADD EXTRA_FEATURES TO: {input_path}")
    print("=" * 80)
    
    # Load data
    print(f"\n1. Loading data from {input_path}...")
    with open(input_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"   Total documents: {len(data)}")
    
    # Create backup if needed
    if backup and output_path is None:
        backup_path = input_path.replace('.json', '_backup.json')
        print(f"\n2. Creating backup at: {backup_path}")
        with open(backup_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    
    # Initialize extractor
    print("\n3. Initializing FinancialFeatureExtractor...")
    extractor = FinancialFeatureExtractor()
    
    # Process each document
    print("\n4. Extracting features for each document...")
    
    num_added = 0
    num_updated = 0
    
    for doc in tqdm(data, desc="Processing"):
        sentences = doc['sentences']
        
        # Trích xuất features matrix (list of lists)
        # Each row corresponds to one sentence with 6 feature values.
        features_matrix = extractor.extract_matrix(sentences)
        
        # Check if extra_features already exists
        if 'extra_features' in doc:
            num_updated += 1
        else:
            num_added += 1
        
        # Add or update extra_features field
        doc['extra_features'] = features_matrix
    
    print(f"\n   Added: {num_added} documents")
    print(f"   Updated: {num_updated} documents")
    
    # Save file
    output_file = output_path if output_path else input_path
    print(f"\n5. Saving output to: {output_file}...")
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    
    print("   Saved successfully")
    
    # Check file size
    file_size_mb = os.path.getsize(output_file) / (1024 * 1024)
    print(f"   File size: {file_size_mb:.2f} MB")
    
    # Show sample output
    print("\n" + "=" * 80)
    print("FIRST DOCUMENT EXAMPLE:")
    print("=" * 80)
    
    example = data[0]
    print(f"\nTotal sentences: {len(example['sentences'])}")
    print(f"Oracle labels: {example['labels']}")
    print("\nExtra features (6 dimensions per sentence):")
    
    for i in range(min(3, len(example['sentences']))):
        print(f"\nSentence {i+1}: {example['sentences'][i][:80]}...")
        print(f"  Label: {example['labels'][i]}")
        print(f"  Features: {[round(f, 3) for f in example['extra_features'][i]]}")
        print(f"    [0] U-Shape:       {example['extra_features'][i][0]:.3f}")
        print(f"    [1] Financial:     {example['extra_features'][i][1]:.3f}")
        print(f"    [2] Authority:     {example['extra_features'][i][2]:.3f}")
        print(f"    [3] Future:        {example['extra_features'][i][3]:.3f}")
        print(f"    [4] Enum Penalty:  {example['extra_features'][i][4]:.3f}")
        print(f"    [5] Context Pen.:  {example['extra_features'][i][5]:.3f}")
    
    print("\n" + "=" * 80)
    print("DONE")
    print("=" * 80)


def process_all_finance_files(
    base_dir: str = "formatted_oracle_finance",
    backup: bool = True
):
    """
    Process all train/val/test files in the directory.
    
    Args:
        base_dir: Directory containing oracle files
        backup: Whether to create backups
    """
    files = ['finance_train.json', 'finance_val.json', 'finance_test.json']
    
    print("\n" + "=" * 80)
    print("PROCESS ALL FINANCE ORACLE FILES")
    print("=" * 80)
    
    for filename in files:
        filepath = os.path.join(base_dir, filename)
        
        if os.path.exists(filepath):
            print(f"\n{'='*80}")
            add_extra_features_to_json(filepath, backup=backup)
            print()
        else:
            print(f"\nWARNING: File not found: {filepath}")
    
    print("\n" + "=" * 80)
    print("ALL FILES PROCESSED")
    print("=" * 80)


def verify_extra_features(json_path: str, num_samples: int = 3):
    """
    Verify that extra_features was added correctly.
    
    Args:
        json_path: JSON file path
        num_samples: Number of documents to inspect
    """
    print("\n" + "=" * 80)
    print(f"VERIFY EXTRA_FEATURES: {json_path}")
    print("=" * 80)
    
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"\nTotal documents: {len(data)}")
    
    # Check whether all documents have extra_features
    has_features = sum(1 for doc in data if 'extra_features' in doc)
    print(f"With extra_features: {has_features}/{len(data)} ({has_features/len(data)*100:.1f}%)")
    
    if has_features == 0:
        print("\nERROR: No document contains extra_features")
        return
    
    # Check consistency
    print("\nChecking consistency...")
    
    all_valid = True
    for idx, doc in enumerate(data[:num_samples]):
        num_sents = len(doc['sentences'])
        num_labels = len(doc['labels'])
        num_features = len(doc.get('extra_features', []))
        
        print(f"\nDocument {idx+1}:")
        print(f"  Sentences: {num_sents}")
        print(f"  Labels:    {num_labels}")
        print(f"  Features:  {num_features}")
        
        if num_sents != num_labels or num_sents != num_features:
            print("  ERROR: Mismatch")
            all_valid = False
        else:
            print("  OK: Matched")
            
            # Check each feature vector has 6 dimensions
            if num_features > 0:
                feature_dims = [len(f) for f in doc['extra_features']]
                if all(d == 6 for d in feature_dims):
                    print(f"  OK: All {num_features} sentences have 6 features")
                else:
                    print("  ERROR: Some sentences do not have 6 features")
                    all_valid = False
    
    if all_valid:
        print("\nSUCCESS: All checked documents are valid")
    else:
        print("\nERROR: Data validation failed")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Add extra_features to oracle JSON files'
    )
    parser.add_argument(
        '--mode',
        type=str,
        choices=['single', 'all', 'verify'],
        default='all',
        help='Mode: single (one file), all (all files), verify (validation only)'
    )
    parser.add_argument(
        '--input',
        type=str,
        default='formatted_oracle_finance/finance_test.json',
        help='Input file path (for single mode)'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Output file path (None = overwrite input file)'
    )
    parser.add_argument(
        '--base_dir',
        type=str,
        default='formatted_oracle_finance',
        help='Directory containing files (for all mode)'
    )
    parser.add_argument(
        '--no-backup',
        action='store_true',
        help='Do not create backup files'
    )
    
    args = parser.parse_args()
    
    if args.mode == 'single':
        add_extra_features_to_json(
            args.input, 
            args.output, 
            backup=not args.no_backup
        )
        verify_extra_features(args.output if args.output else args.input)
        
    elif args.mode == 'all':
        process_all_finance_files(
            args.base_dir, 
            backup=not args.no_backup
        )
        
        # Verify all files
        for filename in ['finance_train.json', 'finance_val.json', 'finance_test.json']:
            filepath = os.path.join(args.base_dir, filename)
            if os.path.exists(filepath):
                verify_extra_features(filepath, num_samples=2)
                
    elif args.mode == 'verify':
        verify_extra_features(args.input, num_samples=5)


if __name__ == "__main__":
    main()
