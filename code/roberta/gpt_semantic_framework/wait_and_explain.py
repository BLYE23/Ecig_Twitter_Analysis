#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Wait for all three models to finish training, then run explanation pipeline
"""

import os
import sys
import time
import subprocess
from pathlib import Path

def check_model_complete(model_dir):
    """Check if a model has completed training"""
    metrics_file = model_dir / "metrics_test.json"
    return metrics_file.exists()

def main():
    base_dir = Path(__file__).parent.resolve()
    models_dir = base_dir / "models"
    
    print("Waiting for all three models to complete training...")
    print("This script will check every 30 seconds.\n")
    
    model_variants = ["raw", "no_at", "clean"]
    
    while True:
        all_complete = True
        for variant in model_variants:
            model_dir = models_dir / f"model_{variant}"
            if check_model_complete(model_dir):
                print(f"[OK] {variant} model: COMPLETE")
            else:
                print(f"[WAIT] {variant} model: Training...")
                all_complete = False
        
        if all_complete:
            print("\n" + "="*80)
            print("ALL MODELS TRAINING COMPLETE!")
            print("="*80)
            break
        
        print("\nChecking again in 30 seconds...\n")
        time.sleep(30)
    
    # Set API key
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        api_key = "sk-xxxx-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
        os.environ["OPENAI_API_KEY"] = api_key
        print(f"\n[INFO] Set OpenAI API key from script")
    
    # Run explanation for all three models
    results_dir = base_dir / "results"
    results_dir.mkdir(exist_ok=True)
    
    for i, variant in enumerate(model_variants, start=1):
        print(f"\n{'='*80}")
        print(f"[{i}/3] Running GPT semantic explanation for {variant.upper()} model")
        print(f"{'='*80}\n")
        
        model_dir = models_dir / f"model_{variant}"
        output_file = results_dir / f"explanation_{variant}.csv"
        
        explain_cmd = [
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
        
        result = subprocess.run(explain_cmd)
        if result.returncode != 0:
            print(f"\n[ERROR] Explanation failed for {variant} model!")
            continue
        
        print(f"\n[SUCCESS] {variant} explanation complete: {output_file}")
    
    print("\n" + "="*80)
    print("COMPLETE PIPELINE FINISHED!")
    print("="*80)
    print(f"\nAll results saved in: {results_dir.resolve()}")
    
    # Print summary
    print("\n" + "="*80)
    print("TRAINING RESULTS SUMMARY")
    print("="*80)
    for variant in model_variants:
        metrics_file = models_dir / f"model_{variant}" / "metrics_test.json"
        if metrics_file.exists():
            import json
            metrics = json.loads(metrics_file.read_text())
            print(f"\n{variant.upper()} Model:")
            print(f"  Accuracy: {metrics['accuracy']:.4f}")
            print(f"  F1-score: {metrics['f1_weighted']:.4f}")
            print(f"  ROC-AUC:  {metrics['roc_auc']:.4f}")

if __name__ == "__main__":
    main()

