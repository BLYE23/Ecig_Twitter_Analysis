#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Main orchestration script for the complete pipeline:
1. Train three model variants (raw, no_at, clean)
2. Explain top-2000 high engagement tweets for each model using GPT semantic segmentation
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

def run_command(cmd, description):
    """Run a shell command and handle errors"""
    print(f"\n{'='*80}")
    print(f"{description}")
    print(f"{'='*80}")
    print(f"Command: {' '.join(cmd)}\n")
    
    result = subprocess.run(cmd, capture_output=False, text=True)
    if result.returncode != 0:
        print(f"\n[ERROR] Command failed with return code {result.returncode}")
        sys.exit(1)
    
    print(f"\n[SUCCESS] {description} completed.")
    return result

def main():
    parser = argparse.ArgumentParser(description="Run complete training and explanation pipeline")
    parser.add_argument("--data", required=True, help="Path to data file (e.g., twitter_text_and_engagement.xlsx)")
    parser.add_argument("--openai-api-key", required=False, help="OpenAI API key (or set OPENAI_API_KEY env var)")
    parser.add_argument("--k", type=int, default=2000, help="Top/Bottom K for training, Top K for explanation")
    parser.add_argument("--epochs", type=int, default=5, help="Training epochs")
    parser.add_argument("--skip-training", action="store_true", help="Skip training and only run explanation")
    parser.add_argument("--gpt-model", type=str, default="gpt-4o-mini", help="GPT model for segmentation")
    
    args = parser.parse_args()
    
    # Get API key
    api_key = args.openai_api_key or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("[ERROR] OpenAI API key not provided. Use --openai-api-key or set OPENAI_API_KEY env var.")
        sys.exit(1)
    
    # Get current directory
    base_dir = Path(__file__).parent.resolve()
    
    # Step 1: Training (if not skipped)
    if not args.skip_training:
        train_cmd = [
            sys.executable,
            str(base_dir / "train_all_models.py"),
            "--data", args.data,
            "--outdir", str(base_dir / "models"),
            "--K", str(args.k),
            "--epochs", str(args.epochs),
            "--batch-size", "16",
            "--lr", "2e-5",
            "--gradient-accumulation-steps", "4",
        ]
        
        # Add GPU flags if available
        try:
            import torch
            if torch.cuda.is_available():
                train_cmd.append("--fp16")
        except ImportError:
            pass
        
        run_command(train_cmd, "STEP 1/4: Training all three models (raw, no_at, clean)")
    else:
        print("\n[INFO] Skipping training (--skip-training flag set)")
    
    # Step 2-4: Explanation for each model
    model_variants = ["raw", "no_at", "clean"]
    models_dir = base_dir / "models"
    results_dir = base_dir / "results"
    results_dir.mkdir(exist_ok=True)
    
    for i, variant in enumerate(model_variants, start=2):
        model_dir = models_dir / f"model_{variant}"
        output_file = results_dir / f"explanation_{variant}.csv"
        
        explain_cmd = [
            sys.executable,
            str(base_dir / "gpt_semantic_explain.py"),
            "--model-dir", str(model_dir),
            "--data", args.data,
            "--output", str(output_file),
            "--openai-api-key", api_key,
            "--k", str(args.k),
            "--topk", "5",
            "--n-steps", "64",
            "--gpt-model", args.gpt_model,
        ]
        
        run_command(explain_cmd, f"STEP {i}/4: Explaining {variant.upper()} model with GPT segmentation")
    
    print("\n" + "="*80)
    print("ALL TASKS COMPLETED SUCCESSFULLY!")
    print("="*80)
    print(f"\nModels saved in: {models_dir.resolve()}")
    print(f"Results saved in: {results_dir.resolve()}")
    print("\nOutput files:")
    for variant in model_variants:
        output_file = results_dir / f"explanation_{variant}.csv"
        if output_file.exists():
            print(f"  - {output_file.name}")

if __name__ == "__main__":
    main()

