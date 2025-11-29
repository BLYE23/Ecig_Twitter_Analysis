#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Run GPT semantic explanation for all three trained models
"""

import os
import sys
import subprocess
from pathlib import Path
import time

def run_explanation(variant, base_dir, api_key):
    """Run explanation for a single model variant"""
    model_dir = base_dir / "models" / f"model_{variant}"
    output_file = base_dir / "results" / f"explanation_{variant}.csv"
    
    # Check if model exists
    if not (model_dir / "metrics_test.json").exists():
        print(f"[ERROR] Model {variant} not found or not trained!")
        return False
    
    # Check if explanation already exists
    if output_file.exists():
        print(f"[SKIP] {variant} explanation already exists: {output_file}")
        return True
    
    print(f"\n{'='*80}")
    print(f"Running GPT semantic explanation for {variant.upper()} model")
    print(f"Processing 2000 high-engagement tweets...")
    print(f"This will take approximately 20-30 minutes")
    print(f"{'='*80}\n")
    
    # Set API key
    env = os.environ.copy()
    env["OPENAI_API_KEY"] = api_key
    
    # Run explanation
    cmd = [
        sys.executable,
        str(base_dir / "gpt_semantic_explain.py"),
        "--model-dir", str(model_dir),
        "--data", str(base_dir.parent / "twitter_text_and_engagement.xlsx"),
        "--output", str(output_file),
        "--k", "2000",
        "--topk", "5",
        "--n-steps", "64",
        "--gpt-model", "gpt-4o-mini",
    ]
    
    start_time = time.time()
    result = subprocess.run(cmd, env=env)
    elapsed = time.time() - start_time
    
    if result.returncode == 0:
        print(f"\n[SUCCESS] {variant} explanation complete in {elapsed/60:.1f} minutes")
        print(f"Output: {output_file}")
        return True
    else:
        print(f"\n[ERROR] {variant} explanation failed!")
        return False

def main():
    base_dir = Path(__file__).parent.resolve()
    
    # Get API key
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        api_key = "sk-xxxx-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
    
    # Create results directory
    results_dir = base_dir / "results"
    results_dir.mkdir(exist_ok=True)
    
    print("="*80)
    print("GPT SEMANTIC EXPLANATION - ALL MODELS")
    print("="*80)
    print(f"Base directory: {base_dir}")
    print(f"Results directory: {results_dir}")
    print(f"API Key: {'*' * 20}{api_key[-10:]}")
    print("="*80)
    
    # Run explanation for all three models
    model_variants = ["raw", "no_at", "clean"]
    results = {}
    
    for i, variant in enumerate(model_variants, start=1):
        print(f"\n[{i}/3] Processing {variant} model...")
        success = run_explanation(variant, base_dir, api_key)
        results[variant] = success
    
    # Summary
    print("\n" + "="*80)
    print("EXPLANATION COMPLETE - SUMMARY")
    print("="*80)
    for variant, success in results.items():
        status = "[OK]" if success else "[FAIL]"
        print(f"{status} {variant}")
    
    print(f"\nAll results saved in: {results_dir.resolve()}")

if __name__ == "__main__":
    main()


