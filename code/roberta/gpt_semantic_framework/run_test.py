#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Quick test run with small data to verify the pipeline works
Uses K=10 (10 top + 10 bottom) and 1 epoch for rapid testing
"""

import os
import subprocess
import sys
from pathlib import Path

def main():
    base_dir = Path(__file__).parent.resolve()
    
    # Check for API key
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("[WARNING] OPENAI_API_KEY not set. Explanation step will be skipped.")
        print("[INFO] Set it with: $env:OPENAI_API_KEY='your-key-here' (PowerShell)")
        print("[INFO] Or: export OPENAI_API_KEY='your-key-here' (Bash)")
    
    print("\n" + "="*80)
    print("QUICK TEST RUN (K=10, epochs=1)")
    print("="*80)
    
    # Test training
    print("\n[1/2] Testing training pipeline...")
    train_cmd = [
        sys.executable,
        str(base_dir / "train_all_models.py"),
        "--data", str(base_dir.parent / "twitter_text_and_engagement.xlsx"),
        "--outdir", str(base_dir / "test_models"),
        "--K", "10",
        "--epochs", "1",
        "--batch-size", "8",
    ]
    
    result = subprocess.run(train_cmd)
    if result.returncode != 0:
        print("\n[ERROR] Training test failed!")
        sys.exit(1)
    
    print("\n[SUCCESS] Training test completed!")
    
    # Test explanation (only for raw model, only 5 tweets)
    if api_key:
        print("\n[2/2] Testing explanation pipeline (raw model, 5 tweets)...")
        explain_cmd = [
            sys.executable,
            str(base_dir / "gpt_semantic_explain.py"),
            "--model-dir", str(base_dir / "test_models" / "model_raw"),
            "--data", str(base_dir.parent / "twitter_text_and_engagement.xlsx"),
            "--output", str(base_dir / "test_results" / "test_explanation.csv"),
            "--k", "5",
            "--topk", "3",
            "--n-steps", "32",
        ]
        
        (base_dir / "test_results").mkdir(exist_ok=True)
        result = subprocess.run(explain_cmd)
        if result.returncode != 0:
            print("\n[ERROR] Explanation test failed!")
            sys.exit(1)
        
        print("\n[SUCCESS] Explanation test completed!")
    else:
        print("\n[2/2] Skipping explanation test (no API key)")
    
    print("\n" + "="*80)
    print("ALL TESTS PASSED!")
    print("="*80)
    print("\nYou can now run the full pipeline with:")
    print("  python run_all.py --data ../twitter_text_and_engagement.xlsx --k 2000 --epochs 5")

if __name__ == "__main__":
    main()

