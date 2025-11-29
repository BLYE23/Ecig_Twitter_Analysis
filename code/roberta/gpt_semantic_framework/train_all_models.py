#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Training script for three model variants: raw, no_at, and clean
Each model is trained on Top 2000 + Bottom 2000 engagement tweets
"""

import argparse
import re
import json
import shutil
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    roc_auc_score, average_precision_score, f1_score
)

from datasets import Dataset, DatasetDict
from transformers import (
    AutoTokenizer, AutoConfig, AutoModel,
    DataCollatorWithPadding, Trainer, TrainingArguments,
    set_seed, EarlyStoppingCallback
)
from transformers.tokenization_utils_fast import PreTrainedTokenizerFast

# Set output encoding for Windows console
if sys.platform == 'win32':
    import codecs
    sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer, 'strict')
    sys.stderr = codecs.getwriter('utf-8')(sys.stderr.buffer, 'strict')

# Import emoji detection for clean filter
try:
    import emoji
except ImportError:
    print("[WARNING] emoji package not found. Install with: pip install emoji")
    emoji = None

# -------------------- Preprocessing patterns --------------------
URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
USER_RE = re.compile(r"@\w+")
MENTION_RE = re.compile(r"@\w+")
HASHTAG_RE = re.compile(r"#\w+")
MULTISPACE_RE = re.compile(r"\s+")

def has_url(text: str) -> bool:
    if not text or pd.isna(text):
        return False
    return bool(URL_RE.search(str(text)))

def has_mention(text: str) -> bool:
    if not text or pd.isna(text):
        return False
    return bool(MENTION_RE.search(str(text)))

def has_hashtag(text: str) -> bool:
    if not text or pd.isna(text):
        return False
    return bool(HASHTAG_RE.search(str(text)))

def has_emoji_func(text: str) -> bool:
    if not text or pd.isna(text) or emoji is None:
        return False
    return bool(emoji.emoji_count(str(text)) > 0)

def is_clean_text(text: str) -> bool:
    """Check if text is completely free of emoji, mention, hashtag, url"""
    if not text or pd.isna(text):
        return False
    return not (has_url(text) or has_mention(text) or has_hashtag(text) or has_emoji_func(text))

def preprocess_raw(text: str) -> str:
    """Preprocess for raw model: URL -> <url>, @user -> <user>"""
    if text is None:
        return ""
    s = URL_RE.sub("<url>", text)
    s = USER_RE.sub("<user>", s)
    s = MULTISPACE_RE.sub(" ", s).strip()
    return s

def preprocess_no_at(text: str) -> str:
    """Preprocess for no_at model: already filtered @ symbols, replace URL"""
    if text is None:
        return ""
    s = URL_RE.sub("<url>", text)
    s = MULTISPACE_RE.sub(" ", s).strip()
    return s

def preprocess_clean(text: str) -> str:
    """Preprocess for clean model: already filtered all special symbols, just clean spaces"""
    if text is None:
        return ""
    s = MULTISPACE_RE.sub(" ", text).strip()
    return s

# -------------------- Data loading/labeling --------------------
REQ_COLS = ("tweet_text", "tweet_favorite_count", "user_followers_count")

def load_table(path: str) -> pd.DataFrame:
    p = path.lower()
    if p.endswith((".xlsx", ".xls")):
        return pd.read_excel(path)
    if p.endswith(".csv"):
        return pd.read_csv(path)
    raise ValueError("Unsupported file type. Use .xlsx or .csv")

def build_labels_raw(df: pd.DataFrame, K: int) -> pd.DataFrame:
    """Build labels for raw model (no filtering)"""
    for c in REQ_COLS:
        if c not in df.columns:
            raise ValueError(f'Missing required column "{c}". Found: {df.columns.tolist()}')

    text_col, likes_col, followers_col = REQ_COLS
    work = df[[text_col, likes_col, followers_col]].dropna().copy()
    work[likes_col] = pd.to_numeric(work[likes_col], errors="coerce")
    work[followers_col] = pd.to_numeric(work[followers_col], errors="coerce")
    work = work.dropna()

    # Filter likes > 0
    work = work[work[likes_col] > 0].copy()
    if len(work) < 2:
        raise ValueError("Not enough rows after filtering likes > 0.")

    # Engagement score + sort
    work["engagement_score"] = np.log1p(work[likes_col]) - np.log1p(work[followers_col])
    work = work.sort_values("engagement_score", ascending=False).reset_index(drop=True)

    K_eff = min(int(K), len(work)//2)
    if K_eff == 0:
        raise ValueError(f"Not enough rows ({len(work)}) to form top/bottom groups with K={K}.")

    work["label"] = -1
    work.loc[:K_eff-1, "label"] = 1
    work.loc[len(work)-K_eff:, "label"] = 0

    labeled = work[work["label"].isin([0, 1])].copy()
    labeled = labeled.rename(columns={text_col: "text"})
    return labeled[["text", "engagement_score", "label"]]

def build_labels_no_at(df: pd.DataFrame, K: int) -> pd.DataFrame:
    """Build labels for no_at model (filter @ symbols)"""
    for c in REQ_COLS:
        if c not in df.columns:
            raise ValueError(f'Missing required column "{c}". Found: {df.columns.tolist()}')

    text_col, likes_col, followers_col = REQ_COLS
    work = df[[text_col, likes_col, followers_col]].dropna().copy()
    work[likes_col] = pd.to_numeric(work[likes_col], errors="coerce")
    work[followers_col] = pd.to_numeric(work[followers_col], errors="coerce")
    work = work.dropna()

    work = work[work[likes_col] > 0].copy()
    if len(work) < 2:
        raise ValueError("Not enough rows after filtering likes > 0.")
    
    # Filter @ symbols
    original_count = len(work)
    work = work[~work[text_col].str.contains('@', na=False)].copy()
    filtered_count = len(work)
    print(f"[no_at] Filtered @ symbols: {original_count} -> {filtered_count} rows ({original_count-filtered_count} removed)")
    if len(work) < 2:
        raise ValueError("Not enough rows after filtering @ symbols.")

    work["engagement_score"] = np.log1p(work[likes_col]) - np.log1p(work[followers_col])
    work = work.sort_values("engagement_score", ascending=False).reset_index(drop=True)

    K_eff = min(int(K), len(work)//2)
    if K_eff == 0:
        raise ValueError(f"Not enough rows ({len(work)}) to form top/bottom groups with K={K}.")

    work["label"] = -1
    work.loc[:K_eff-1, "label"] = 1
    work.loc[len(work)-K_eff:, "label"] = 0

    labeled = work[work["label"].isin([0, 1])].copy()
    labeled = labeled.rename(columns={text_col: "text"})
    return labeled[["text", "engagement_score", "label"]]

def build_labels_clean(df: pd.DataFrame, K: int) -> pd.DataFrame:
    """Build labels for clean model (filter emoji/@/#/url)"""
    for c in REQ_COLS:
        if c not in df.columns:
            raise ValueError(f'Missing required column "{c}". Found: {df.columns.tolist()}')

    text_col, likes_col, followers_col = REQ_COLS
    work = df[[text_col, likes_col, followers_col]].dropna().copy()
    work[likes_col] = pd.to_numeric(work[likes_col], errors="coerce")
    work[followers_col] = pd.to_numeric(work[followers_col], errors="coerce")
    work = work.dropna()

    work = work[work[likes_col] > 0].copy()
    if len(work) < 2:
        raise ValueError("Not enough rows after filtering likes > 0.")
    
    # Filter clean text
    original_count = len(work)
    print(f"[clean] Initial count (likes>0): {original_count}")
    
    before_emoji = len(work)
    work = work[~work[text_col].astype(str).apply(has_emoji_func)].copy()
    emoji_filtered = before_emoji - len(work)
    
    before_mention = len(work)
    work = work[~work[text_col].astype(str).apply(has_mention)].copy()
    mention_filtered = before_mention - len(work)
    
    before_hashtag = len(work)
    work = work[~work[text_col].astype(str).apply(has_hashtag)].copy()
    hashtag_filtered = before_hashtag - len(work)
    
    before_url = len(work)
    work = work[~work[text_col].astype(str).apply(has_url)].copy()
    url_filtered = before_url - len(work)
    
    filtered_count = len(work)
    total_filtered = original_count - filtered_count
    
    print(f"[clean] Filtering details:")
    print(f"  - Emoji filtered: {emoji_filtered}")
    print(f"  - Mention (@) filtered: {mention_filtered}")
    print(f"  - Hashtag (#) filtered: {hashtag_filtered}")
    print(f"  - URL filtered: {url_filtered}")
    print(f"  - Total filtered: {total_filtered}")
    print(f"  - Remaining clean data: {filtered_count} ({filtered_count/original_count*100:.2f}%)")
    
    if len(work) < 2:
        raise ValueError("Not enough rows after clean filtering.")

    work["engagement_score"] = np.log1p(work[likes_col]) - np.log1p(work[followers_col])
    work = work.sort_values("engagement_score", ascending=False).reset_index(drop=True)

    K_eff = min(int(K), len(work)//2)
    if K_eff == 0:
        raise ValueError(f"Not enough rows ({len(work)}) to form top/bottom groups with K={K}.")

    work["label"] = -1
    work.loc[:K_eff-1, "label"] = 1
    work.loc[len(work)-K_eff:, "label"] = 0

    labeled = work[work["label"].isin([0, 1])].copy()
    labeled = labeled.rename(columns={text_col: "text"})
    return labeled[["text", "engagement_score", "label"]]

def make_splits(df: pd.DataFrame, val_size: float, test_size: float, seed: int):
    X = df["text"].tolist()
    y = df["label"].tolist()
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval,
        test_size=val_size/(1-test_size), random_state=seed, stratify=y_trainval
    )
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)

def build_hf_datasets(train, val, test):
    (X_tr, y_tr), (X_v, y_v), (X_te, y_te) = train, val, test
    ds_train = Dataset.from_dict({"text": X_tr, "labels": y_tr})
    ds_val   = Dataset.from_dict({"text": X_v,  "labels": y_v})
    ds_test  = Dataset.from_dict({"text": X_te, "labels": y_te})
    return DatasetDict(train=ds_train, validation=ds_val, test=ds_test)

# -------------------- Model (Mean-Pool + MSDropout) --------------------
def mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).type_as(last_hidden_state)
    summed = torch.sum(last_hidden_state * mask, dim=1)
    counts = torch.clamp(mask.sum(dim=1), min=1e-9)
    return summed / counts

class TweetTextClassifierMSD(nn.Module):
    def __init__(self, model_name: str, dropout: float = 0.2, msd: int = 5, label_smoothing: float = 0.05):
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_name, output_hidden_states=False)
        self.encoder = AutoModel.from_pretrained(model_name, config=self.config)
        hidden = self.config.hidden_size
        self.msd = msd
        self.dropouts = nn.ModuleList([nn.Dropout(dropout) for _ in range(msd)])
        self.classifier = nn.Linear(hidden, 2)
        self.loss_fct = nn.CrossEntropyLoss(label_smoothing=label_smoothing) if label_smoothing > 0.0 \
                        else nn.CrossEntropyLoss()

    def forward(self, input_ids=None, attention_mask=None, labels=None, inputs_embeds=None):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask, inputs_embeds=inputs_embeds, return_dict=True)
        pooled = mean_pool(out.last_hidden_state, attention_mask)
        logits_list = [self.classifier(dp(pooled)) for dp in self.dropouts]
        logits = torch.stack(logits_list, dim=0).mean(dim=0)
        if labels is not None:
            loss = self.loss_fct(logits, labels)
            return {"loss": loss, "logits": logits}
        return {"logits": logits}

# -------------------- Training metrics --------------------
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()[:, 1]
    preds = (probs >= 0.5).astype(int)
    acc = accuracy_score(labels, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="weighted", zero_division=0
    )
    try:
        roc = roc_auc_score(labels, probs)
    except Exception:
        roc = None
    try:
        ap = average_precision_score(labels, probs)
    except Exception:
        ap = None
    return {
        "accuracy": float(acc),
        "f1_weighted": float(f1),
        "precision_weighted": float(precision),
        "recall_weighted": float(recall),
        "roc_auc": 0.0 if roc is None else float(roc),
        "average_precision": 0.0 if ap is None else float(ap),
    }

def summarize(labels: np.ndarray, probs: np.ndarray, thresh: float) -> Dict[str, float]:
    preds = (probs >= thresh).astype(int)
    acc = accuracy_score(labels, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="weighted", zero_division=0
    )
    try:
        roc = roc_auc_score(labels, probs)
    except Exception:
        roc = None
    try:
        ap = average_precision_score(labels, probs)
    except Exception:
        ap = None
    return {
        "accuracy": float(acc),
        "precision_weighted": float(precision),
        "recall_weighted": float(recall),
        "f1_weighted": float(f1),
        "roc_auc": 0.0 if roc is None else float(roc),
        "average_precision": 0.0 if ap is None else float(ap),
    }

# -------------------- Training function --------------------
def train_single_model(model_variant: str, data_path: str, outdir: Path, args):
    """
    Train a single model variant
    model_variant: "raw", "no_at", or "clean"
    """
    print(f"\n{'='*80}")
    print(f"TRAINING MODEL VARIANT: {model_variant.upper()}")
    print(f"{'='*80}\n")
    
    set_seed(args.seed)
    outdir.mkdir(parents=True, exist_ok=True)
    
    # Load and label data based on variant
    raw_df = load_table(data_path)
    if model_variant == "raw":
        labeled = build_labels_raw(raw_df, K=args.K)
        preprocess_fn = preprocess_raw
        filter_mode = "raw"
    elif model_variant == "no_at":
        labeled = build_labels_no_at(raw_df, K=args.K)
        preprocess_fn = preprocess_no_at
        filter_mode = "no_at"
    elif model_variant == "clean":
        labeled = build_labels_clean(raw_df, K=args.K)
        preprocess_fn = preprocess_clean
        filter_mode = "clean"
    else:
        raise ValueError(f"Unknown model variant: {model_variant}")
    
    print(f"[{model_variant}] K={args.K} per class -> labeled={len(labeled)} rows")
    print(f"[{model_variant}] Class balance:\n{labeled['label'].value_counts()}")
    
    # Split data
    train, val, test = make_splits(labeled, args.val_size, args.test_size, args.seed)
    dsets = build_hf_datasets(train, val, test)
    
    # Load tokenizer (must be fast)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    if not isinstance(tokenizer, PreTrainedTokenizerFast):
        raise RuntimeError("Fast tokenizer is required. Please ensure 'roberta-base' is available.")
    
    # Adjust max length
    cfg = AutoConfig.from_pretrained(args.model_name)
    model_max_len = getattr(cfg, "max_position_embeddings", None)
    effective_max_len = args.max_length
    if model_max_len is not None and args.max_length > model_max_len - 2:
        effective_max_len = model_max_len - 2
        print(f"[{model_variant}] Adjusted max_length to {effective_max_len}")
    
    def tokenize(batch):
        texts = batch["text"]
        if isinstance(texts, str):
            texts = [texts]
        return tokenizer(
            [preprocess_fn(t) for t in texts],
            truncation=True, max_length=effective_max_len
        )
    
    dsets_tok = dsets.map(tokenize, batched=True, remove_columns=["text"])
    
    # Initialize model
    model = TweetTextClassifierMSD(
        model_name=args.model_name,
        dropout=0.2,
        msd=5,
        label_smoothing=args.label_smoothing_factor
    )
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=str(outdir / "trainer"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type="cosine",
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="f1_weighted",
        greater_is_better=True,
        logging_steps=50,
        report_to="none",
        fp16=args.fp16 and torch.cuda.is_available(),
        bf16=args.bf16 and torch.cuda.is_available(),
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        dataloader_pin_memory=True,
        max_grad_norm=args.max_grad_norm,
        label_smoothing_factor=0.0,
    )
    
    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    callbacks = []
    if args.early_stopping_patience and args.early_stopping_patience > 0:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=args.early_stopping_patience))
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dsets_tok["train"],
        eval_dataset=dsets_tok["validation"],
        tokenizer=tokenizer,
        data_collator=collator,
        compute_metrics=compute_metrics,
        callbacks=callbacks,
    )
    
    # Train
    print(f"[{model_variant}] Starting training...")
    trainer.train()
    
    # Threshold search on validation set
    print(f"[{model_variant}] Threshold search on validation set...")
    val_out = trainer.predict(dsets_tok["validation"])
    val_probs = torch.softmax(torch.tensor(val_out.predictions), dim=-1).numpy()[:, 1]
    val_labels = val_out.label_ids
    
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.1, 0.9, 161):
        preds_t = (val_probs >= t).astype(int)
        f1 = f1_score(val_labels, preds_t, average="weighted", zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    print(f"[{model_variant}] Best threshold: t={best_t:.4f}, F1={best_f1:.4f}")
    
    # Evaluate with best threshold
    val_metrics = summarize(val_labels, val_probs, best_t)
    print(f"[{model_variant}] Validation (best-t): {val_metrics}")
    
    test_out = trainer.predict(dsets_tok["test"])
    test_probs = torch.softmax(torch.tensor(test_out.predictions), dim=-1).numpy()[:, 1]
    test_labels = test_out.label_ids
    test_metrics = summarize(test_labels, test_probs, best_t)
    print(f"[{model_variant}] Test (best-t): {test_metrics}")
    
    # Save artifacts
    tokenizer.save_pretrained(outdir)
    model.encoder.save_pretrained(outdir)
    torch.save(model.state_dict(), outdir / "model_state.bin")
    
    custom_cfg = {
        "model_name": args.model_name,
        "dropout": 0.2,
        "msd": 5,
        "label_smoothing": args.label_smoothing_factor,
        "filter_mode": filter_mode,
    }
    (outdir / "custom_model_config.json").write_text(json.dumps(custom_cfg, indent=2), encoding="utf-8")
    (outdir / "best_threshold.txt").write_text(f"{best_t:.6f}\n", encoding="utf-8")
    (outdir / "metrics_val.json").write_text(json.dumps(val_metrics, indent=2), encoding="utf-8")
    (outdir / "metrics_test.json").write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")
    
    json.dump({0: "low_engagement", 1: "high_engagement"},
              open(outdir / "label_map.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    json.dump(vars(args),
              open(outdir / "train_args.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    
    shutil.rmtree(outdir / "trainer", ignore_errors=True)
    
    print(f"[{model_variant}] Model saved to: {outdir.resolve()}")
    print(f"[{model_variant}] Training complete!\n")
    
    return test_metrics

# -------------------- Main --------------------
def main():
    parser = argparse.ArgumentParser(description="Train all three model variants")
    parser.add_argument("--data", type=str, required=True, help="Path to data file (.xlsx/.csv)")
    parser.add_argument("--outdir", type=str, default="./models", help="Base output directory")
    parser.add_argument("--K", type=int, default=2000, help="Top/Bottom K per class")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-size", type=float, default=0.1)
    parser.add_argument("--test-size", type=float, default=0.1)
    parser.add_argument("--max-length", type=int, default=192)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--warmup-ratio", type=float, default=0.06)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--early-stopping-patience", type=int, default=2)
    parser.add_argument("--label-smoothing-factor", type=float, default=0.05)
    parser.add_argument("--model-name", type=str, default="roberta-base")
    
    args = parser.parse_args()
    
    # Device info
    if torch.cuda.is_available():
        print(f"[INFO] Using CUDA GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("[INFO] Using CPU")
    
    # Train all three variants
    base_outdir = Path(args.outdir)
    results = {}
    
    variants = ["raw", "no_at", "clean"]
    for variant in variants:
        variant_outdir = base_outdir / f"model_{variant}"
        metrics = train_single_model(variant, args.data, variant_outdir, args)
        results[variant] = metrics
    
    # Save summary
    summary_path = base_outdir / "training_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print("\n" + "="*80)
    print("ALL MODELS TRAINED SUCCESSFULLY")
    print("="*80)
    print(f"\nTraining summary saved to: {summary_path.resolve()}")
    print("\nResults:")
    for variant, metrics in results.items():
        print(f"  {variant}: Test F1 = {metrics['f1_weighted']:.4f}, Acc = {metrics['accuracy']:.4f}")

if __name__ == "__main__":
    main()

