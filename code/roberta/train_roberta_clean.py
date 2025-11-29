#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
RoBERTa engagement classification (High vs Low) - Clean Text Version

这个脚本专门用于训练不包含emoji、mention(@)、hashtag(#)、url的推文模型，
专注于纯文本内容特征。

标签构造：
  score = log1p(tweet_favorite_count) - log1p(user_followers_count)
  排序后 Top-K -> 1 (High), Bottom-K -> 0 (Low)。过滤 likes==0

数据过滤：
  - 过滤包含 @ 符号的推文（mention）
  - 过滤包含 # 符号的推文（hashtag）
  - 过滤包含 URL 的推文
  - 过滤包含 emoji 的推文

模型：
  --model-name 默认为 "roberta-base"
  Mean-pooling + Multi-Sample Dropout(5) + Linear head

流程：
  训练 → 验证集阈值扫描(最佳 weighted F1) → 测试评估 →
  保存模型/分词器(FAST)/阈值/指标/标签映射/训练参数
"""

import argparse
import re
import json
import shutil
import sys
from pathlib import Path
from typing import Dict, Tuple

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

# 设置输出编码以支持中文（Windows）
if sys.platform == 'win32':
    import codecs
    sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer, 'strict')
    sys.stderr = codecs.getwriter('utf-8')(sys.stderr.buffer, 'strict')

# 导入emoji检测
try:
    import emoji
except ImportError:
    print("[ERROR] emoji package is required. Install with: pip install emoji")
    sys.exit(1)

# -------------------- 数据过滤规则 --------------------
URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
MENTION_RE = re.compile(r"@\w+")
HASHTAG_RE = re.compile(r"#\w+")

def has_url(text: str) -> bool:
    """检查文本是否包含URL"""
    if not text or pd.isna(text):
        return False
    return bool(URL_RE.search(str(text)))

def has_mention(text: str) -> bool:
    """检查文本是否包含mention（@符号）"""
    if not text or pd.isna(text):
        return False
    return bool(MENTION_RE.search(str(text)))

def has_hashtag(text: str) -> bool:
    """检查文本是否包含hashtag（#符号）"""
    if not text or pd.isna(text):
        return False
    return bool(HASHTAG_RE.search(str(text)))

def has_emoji(text: str) -> bool:
    """检查文本是否包含emoji"""
    if not text or pd.isna(text):
        return False
    return bool(emoji.emoji_count(str(text)) > 0)

def is_clean_text(text: str) -> bool:
    """检查文本是否完全不包含emoji、mention、hashtag、url"""
    if not text or pd.isna(text):
        return False
    return not (has_url(text) or has_mention(text) or has_hashtag(text) or has_emoji(text))

# -------------------- 预处理 --------------------
MULTISPACE_RE = re.compile(r"\s+")

def preprocess_tweet(text: str) -> str:
    """预处理推文（已过滤所有特殊元素，只需清理空格）"""
    if text is None:
        return ""
    s = MULTISPACE_RE.sub(" ", text).strip()
    return s

# -------------------- 数据读入/打标 --------------------
REQ_COLS = ("tweet_text", "tweet_favorite_count", "user_followers_count")

def load_table(path: str) -> pd.DataFrame:
    p = path.lower()
    if p.endswith((".xlsx", ".xls")):
        return pd.read_excel(path)
    if p.endswith(".csv"):
        return pd.read_csv(path)
    raise ValueError("Unsupported file type. Use .xlsx or .csv")

def build_labels(df: pd.DataFrame, K: int) -> pd.DataFrame:
    """构建标签，强制过滤包含emoji、mention、hashtag、url的推文"""
    for c in REQ_COLS:
        if c not in df.columns:
            raise ValueError(f'Missing required column "{c}". Found: {df.columns.tolist()}')

    text_col, likes_col, followers_col = REQ_COLS
    work = df[[text_col, likes_col, followers_col]].dropna().copy()
    work[likes_col] = pd.to_numeric(work[likes_col], errors="coerce")
    work[followers_col] = pd.to_numeric(work[followers_col], errors="coerce")
    work = work.dropna()

    # 过滤 likes > 0
    work = work[work[likes_col] > 0].copy()
    if len(work) < 2:
        raise ValueError("Not enough rows after filtering likes > 0.")
    
    # 过滤包含emoji、mention、hashtag、url的推文
    original_count = len(work)
    print(f"[INFO] 初始数据量（likes>0）: {original_count}")
    
    # 逐步过滤并报告
    before_emoji = len(work)
    work = work[~work[text_col].astype(str).apply(has_emoji)].copy()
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
    
    print(f"[INFO] 数据过滤详情:")
    print(f"  - 过滤包含emoji: {emoji_filtered} 条")
    print(f"  - 过滤包含mention(@): {mention_filtered} 条")
    print(f"  - 过滤包含hashtag(#): {hashtag_filtered} 条")
    print(f"  - 过滤包含URL: {url_filtered} 条")
    print(f"  - 总计过滤: {total_filtered} 条")
    print(f"  - 剩余干净数据: {filtered_count} 条 ({filtered_count/original_count*100:.2f}%)")
    
    if len(work) < 2:
        raise ValueError("Not enough rows after filtering emoji/mention/hashtag/url.")

    # Engagement 分数 + 排序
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

# -------------------- 模型（Mean-Pool + MSDropout） --------------------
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

# -------------------- 训练期评估（固定0.5阈值） --------------------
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

# -------------------- CLI --------------------
def parse_args():
    ap = argparse.ArgumentParser(description="训练RoBERTa模型（过滤emoji/mention/hashtag/url）")
    ap.add_argument("--data", type=str, required=True, help="Path to .xlsx/.csv.")
    ap.add_argument("--outdir", type=str, default="./model_cls_roberta_clean")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-size", type=float, default=0.1)
    ap.add_argument("--test-size", type=float, default=0.1)
    ap.add_argument("--max-length", type=int, default=192)

    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--gradient-accumulation-steps", type=int, default=4)
    ap.add_argument("--warmup-ratio", type=float, default=0.06)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--gradient-checkpointing", action="store_true")
    ap.add_argument("--early-stopping-patience", type=int, default=2)

    ap.add_argument("--label-smoothing-factor", type=float, default=0.05)
    ap.add_argument("--K", type=int, default=1000, help="Top/Bottom K per class")

    ap.add_argument("--model-name", type=str, default="roberta-base",
                    help='Use "roberta-base" or other RoBERTa checkpoints with fast tokenizer')
    return ap.parse_args()

# -------------------- 工具函数 --------------------
def print_cuda_mem(tag=""):
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        used = total - free
        print(f"[MEM]{tag} total={total/1024**3:.2f}GB, used={used/1024**3:.2f}GB, free={free/1024**3:.2f}GB")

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

# -------------------- 主逻辑 --------------------
def main():
    args = parse_args()
    set_seed(args.seed)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print("[INFO] ============================================================")
    print("[INFO] Training RoBERTa model - CLEAN TEXT VERSION")
    print("[INFO] Filtering: emoji, mention(@), hashtag(#), URL")
    print("[INFO] ============================================================")

    # 设备信息
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass
        print(f"[INFO] Using CUDA GPU: {torch.cuda.get_device_name(0)}")
    elif torch.backends.mps.is_available():
        print("[INFO] Using Apple MPS")
    else:
        print("[INFO] Using CPU")
    print_cuda_mem(" before data/tokenizer")

    # 读数据 + 打标（强制过滤emoji/mention/hashtag/url）
    raw = load_table(args.data)
    labeled = build_labels(raw, K=args.K)
    print(f"[INFO] K={args.K} per class -> labeled={len(labeled)} / raw={len(raw)}")
    print(f"[INFO] After filtering, class balance:\n{labeled['label'].value_counts()}")

    # 切分
    train, val, test = make_splits(labeled, args.val_size, args.test_size, args.seed)
    dsets = build_hf_datasets(train, val, test)

    # 模型/分词器（强制 FAST tokenizer）
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    if not isinstance(tokenizer, PreTrainedTokenizerFast):
        raise RuntimeError("Fast tokenizer is required for word-level attributions. "
                           "Please ensure 'roberta-base' and 'tokenizers' backend are available.")

    # max length 对齐模型上限（roberta-base 为 514）
    cfg = AutoConfig.from_pretrained(args.model_name)
    model_max_len = getattr(cfg, "max_position_embeddings", None)
    effective_max_len = args.max_length
    if model_max_len is not None and args.max_length > model_max_len - 2:  # 留出 [CLS]/[SEP]
        effective_max_len = model_max_len - 2
        print(f"[WARN] --max-length {args.max_length} > model limit-2 {model_max_len-2}. Use {effective_max_len}.")

    def tokenize(batch):
        texts = batch["text"]
        if isinstance(texts, str):
            texts = [texts]
        return tokenizer(
            [preprocess_tweet(t) for t in texts],
            truncation=True, max_length=effective_max_len
        )

    dsets_tok = dsets.map(tokenize, batched=True, remove_columns=["text"])

    model = TweetTextClassifierMSD(
        model_name=args.model_name,
        dropout=0.2,
        msd=5,
        label_smoothing=args.label_smoothing_factor
    )
    if args.gradient_checkpointing:
        model.encoder.gradient_checkpointing_enable()
    print_cuda_mem(" after model")

    # 训练参数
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
        bf16=args.bf16 and (torch.cuda.is_available() or torch.backends.mps.is_available()),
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

    # 训练
    print("[INFO] Starting training...")
    trainer.train()

    # ---------- 验证集阈值扫描 ----------
    print("[INFO] Threshold search on validation set ...")
    val_out = trainer.predict(dsets_tok["validation"])
    val_probs = torch.softmax(torch.tensor(val_out.predictions), dim=-1).numpy()[:, 1]
    val_labels = val_out.label_ids

    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.1, 0.9, 161):  # step=0.005
        preds_t = (val_probs >= t).astype(int)
        f1 = f1_score(val_labels, preds_t, average="weighted", zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    print(f"[INFO] Best threshold: t={best_t:.4f}, F1={best_f1:.4f}")

    # ---------- 使用最优阈值评估 ----------
    val_metrics = summarize(val_labels, val_probs, best_t)
    print("[RESULT] Validation (best-t):", val_metrics)

    test_out = trainer.predict(dsets_tok["test"])
    test_probs = torch.softmax(torch.tensor(test_out.predictions), dim=-1).numpy()[:, 1]
    test_labels = test_out.label_ids
    test_metrics = summarize(test_labels, test_probs, best_t)
    print("[RESULT] Test (best-t):", test_metrics)

    # ---------- 保存产物（包含 FAST tokenizer） ----------
    outdir.mkdir(parents=True, exist_ok=True)

    # 1) tokenizer（FAST，一定会包含 tokenizer.json）
    tokenizer.save_pretrained(outdir)

    # 2) 保存编码器（HF 方式）
    model.encoder.save_pretrained(outdir)

    # 3) 保存自定义模型的完整 state_dict（包含 encoder + 分类头）
    torch.save(model.state_dict(), outdir / "model_state.bin")

    # 4) 保存自定义头配置（供解释脚本重建）
    custom_cfg = {
        "model_name": args.model_name,
        "dropout": 0.2,
        "msd": 5,
        "label_smoothing": args.label_smoothing_factor,
        "filter_mode": "clean",  # 标记为干净文本模型
        "filtered_features": ["emoji", "mention", "hashtag", "url"]
    }
    (outdir / "custom_model_config.json").write_text(json.dumps(custom_cfg, indent=2), encoding="utf-8")

    # 5) 阈值与指标
    (outdir / "best_threshold.txt").write_text(f"{best_t:.6f}\n", encoding="utf-8")
    (outdir / "metrics_val.json").write_text(json.dumps(val_metrics, indent=2), encoding="utf-8")
    (outdir / "metrics_test.json").write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")

    # 6) 标签映射 & 训练参数
    json.dump({0: "low_engagement", 1: "high_engagement"},
              open(outdir / "label_map.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    json.dump(vars(args),
              open(outdir / "train_args.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    # 7) 清理中间 checkpoint
    shutil.rmtree(outdir / "trainer", ignore_errors=True)

    print(f"[INFO] Saved encoder (HF), full state_dict, FAST tokenizer, metrics, threshold to: {outdir.resolve()}")
    print(f"[INFO] Model trained on CLEAN TEXT - filtered: emoji, mention(@), hashtag(#), URL")

if __name__ == "__main__":
    main()


