#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
批量解释：
- 从 twitter_text_and_engagement.xlsx 选 Top100(high) + Bottom100(low)
- 复用 explain_roberta_tokens 的核心函数，**一次加载模型**，逐条计算 IG 解释（最优阈值决策）
- 导出列：id, text, result, ground_truth, word_1, word_1_score, ..., word_K, word_K_score
- 进度条可视化（tqdm）
"""

import argparse
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any

import numpy as np
import pandas as pd
from tqdm.auto import tqdm
import torch
from torch.nn.functional import softmax

# ===== 依赖单条解释脚本的核心函数（一次加载，显著加速） =====
try:
    from explain_roberta_tokens import (
        load_bundle, integrated_gradients, aggregate_words, filter_words
    )
    _USE_LOADED = True
except Exception as e:
    # 兜底：仍可使用 explain_text（会慢很多，因为每条都要加载模型）
    from explain_roberta_tokens import explain_text  # type: ignore
    _USE_LOADED = False

REQ_COLS = ("tweet_text", "tweet_favorite_count", "user_followers_count")

def load_table(path: str) -> pd.DataFrame:
    p = path.lower()
    if p.endswith((".xlsx", ".xls")):
        return pd.read_excel(path)
    elif p.endswith(".csv"):
        return pd.read_csv(path)
    else:
        raise ValueError("Unsupported file type. Use .xlsx/.xls/.csv")

def build_score_and_filter(df: pd.DataFrame, filter_at_symbols: bool = False) -> pd.DataFrame:
    """与训练口径一致：likes>0，score=log1p(likes)-log1p(followers)"""
    for c in REQ_COLS:
        if c not in df.columns:
            raise ValueError(f'Missing required column "{c}". Found: {df.columns.tolist()}')

    text_col, likes_col, followers_col = REQ_COLS
    work = df[[text_col, likes_col, followers_col]].copy()
    work["_row_id"] = df.index  # 记录原始行索引作为兜底 id

    work[text_col] = work[text_col].astype(str)
    work[likes_col] = pd.to_numeric(work[likes_col], errors="coerce")
    work[followers_col] = pd.to_numeric(work[followers_col], errors="coerce")
    work = work.dropna(subset=[text_col, likes_col, followers_col])

    work = work[work[likes_col] > 0].copy()
    if len(work) < 2:
        raise ValueError("Not enough rows after filtering likes > 0.")
    
    # 过滤包含@符号的推文（如果启用）
    if filter_at_symbols:
        original_count = len(work)
        work = work[~work[text_col].str.contains('@', na=False)].copy()
        filtered_count = len(work)
        print(f"[INFO] Filtered out @ symbols: {original_count} -> {filtered_count} rows ({original_count-filtered_count} removed)")
        if len(work) < 2:
            raise ValueError("Not enough rows after filtering @ symbols.")

    work["engagement_score"] = np.log1p(work[likes_col]) - np.log1p(work[followers_col])
    return work

def select_top_bottom(work: pd.DataFrame, k: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """按 score 降序选 Top-k 和 Bottom-k，并打上 __target（1=high, 0=low）"""
    work = work.sort_values("engagement_score", ascending=False)
    k_eff = min(int(k), len(work) // 2)
    if k_eff <= 0:
        raise ValueError(f"Not enough rows ({len(work)}) to form top/bottom groups with K={k}.")
    top = work.head(k_eff).copy()
    bot = work.tail(k_eff).copy()
    top["__target"] = 1  # high
    bot["__target"] = 0  # low
    return top, bot

def resolve_id_column(df_original: pd.DataFrame) -> Optional[str]:
    """优先使用 'id' 或 'tweet_id'（或常见字段），否则返回 None（用 _row_id 兜底）"""
    for cand in ["id", "tweet_id", "tweetId", "status_id"]:
        if cand in df_original.columns:
            return cand
    return None

def to_result_row(text: str,
                  decision_label: int,
                  tokens_selected: List[Dict[str, Any]],
                  id_value: Any,
                  gt_label_int: int,
                  topk: int) -> Dict[str, Any]:
    """拼成导出需要的一行"""
    out: Dict[str, Any] = {}
    out["id"] = id_value
    out["text"] = str(text)
    out["result"] = "high" if decision_label == 1 else "low"
    out["ground_truth"] = "high" if int(gt_label_int) == 1 else "low"

    # 填充 word_i / word_i_score（不足补空）
    for i in range(topk):
        key_w = f"word_{i+1}"
        key_s = f"word_{i+1}_score"
        if i < len(tokens_selected):
            out[key_w] = tokens_selected[i]["word"]
            out[key_s] = float(tokens_selected[i]["score_abs"])
        else:
            out[key_w] = ""
            out[key_s] = ""
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Path to twitter_text_and_engagement.xlsx")
    ap.add_argument("--model-dir", required=True, help="Trained model directory (e.g., result_classification/roberta_base_k1000)")
    ap.add_argument("--out", default="batch_explain.csv", help="Output CSV path")
    ap.add_argument("--k", type=int, default=100, help="Top/Bottom K per class to explain")
    ap.add_argument("--topk", type=int, default=5, help="Keep top-K influential words (direction-aligned with decision)")
    ap.add_argument("--min-abs", type=float, default=None, help="Optional: keep words with abs>=min_abs before top-K")
    ap.add_argument("--max-length", type=int, default=192)
    ap.add_argument("--n-steps", type=int, default=64)
    ap.add_argument("--filter-at-symbols", action="store_true",
                    help="Filter out tweets containing @ symbols to focus on content rather than mentions")
    args = ap.parse_args()

    # 读表 & 构造分数
    df = load_table(args.data)
    work = build_score_and_filter(df, filter_at_symbols=args.filter_at_symbols)

    # 选Top/Bottom
    top, bot = select_top_bottom(work, k=args.k)
    subset = pd.concat([top, bot], axis=0).copy()  # 含 __target
    subset = subset.reset_index(drop=True)

    # 解析 id 来源
    id_col = resolve_id_column(df)
    if id_col is not None:
        id_map = df[id_col]
        def get_id_from_rowid(rid):
            try:
                return id_map.iloc[int(rid)]
            except Exception:
                return int(rid)
        subset["__id"] = subset["_row_id"].apply(get_id_from_rowid)
    else:
        subset["__id"] = subset["_row_id"]  # 用原始行索引兜底

    rows_out: List[Dict[str, Any]] = []

    if _USE_LOADED:
        # ===== 一次加载模型/分词器/阈值 =====
        tokenizer, model, label_map, best_thr = load_bundle(args.model_dir)
        device = torch.device("cuda" if torch.cuda.is_available()
                              else ("mps" if torch.backends.mps.is_available() else "cpu"))
        model.to(device)

        # ===== 带进度条的循环 =====
        pbar = tqdm(total=len(subset), desc=f"Explaining {len(subset)} texts", ncols=100)
        for _, r in subset.iterrows():
            text = str(r["tweet_text"])
            try:
                # 1) 编码（保留 enc_fast 用于 word_ids/offsets）
                enc_fast = tokenizer(
                    text,
                    return_tensors="pt",
                    truncation=True,
                    max_length=args.max_length,
                    add_special_tokens=True,
                    return_offsets_mapping=True
                )
                enc_tensors = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in enc_fast.items()}

                # 2) 概率 & 最终判别（只用最优阈值）
                with torch.no_grad():
                    logits = model(input_ids=enc_tensors["input_ids"], attention_mask=enc_tensors["attention_mask"])
                    probs = softmax(logits, dim=-1).squeeze(0).tolist()
                    prob_pos = probs[1]
                decision_label = 1 if prob_pos >= best_thr else 0

                # 3) IG 归因
                token_abs, token_signed = integrated_gradients(
                    model,
                    input_ids=enc_tensors["input_ids"],
                    attention_mask=enc_tensors["attention_mask"],
                    n_steps=args.n_steps,
                    baseline_strategy="pad",
                    pad_token_id=tokenizer.pad_token_id
                )
                words_all = aggregate_words(enc_fast, text, token_abs.cpu(), token_signed.cpu())
                tokens_selected = filter_words(words_all, final_label=decision_label,
                                               topk=args.topk, min_abs=args.min_abs)

                # 4) 组装行（含 ground_truth）
                rows_out.append(
                    to_result_row(
                        text=text,
                        decision_label=decision_label,
                        tokens_selected=tokens_selected,
                        id_value=r["__id"],
                        gt_label_int=int(r["__target"]),
                        topk=args.topk
                    )
                )
            except Exception as e:
                row_err = {"id": r["__id"], "text": text, "result": "ERROR", "ground_truth": "high" if int(r["__target"])==1 else "low"}
                for i in range(args.topk):
                    row_err[f"word_{i+1}"] = ""
                    row_err[f"word_{i+1}_score"] = ""
                row_err["error"] = str(e)
                rows_out.append(row_err)
            finally:
                pbar.update(1)
        pbar.close()

    else:
        # ===== 兜底模式（每条调用 explain_text；会比较慢） =====
        print("[WARN] Could not import core functions; falling back to per-call 'explain_text'. This will be slower.")
        pbar = tqdm(total=len(subset), desc=f"Explaining {len(subset)} texts", ncols=100)
        for _, r in subset.iterrows():
            text = str(r["tweet_text"])
            try:
                res = explain_text(
                    model_dir=args.model_dir,
                    text=text,
                    max_length=args.max_length,
                    n_steps=args.n_steps,
                    topk=args.topk,
                    min_abs=args.min_abs,
                    return_all_words=False
                )
                rows_out.append(
                    to_result_row(
                        text=text,
                        decision_label=int(res["decision_label"]),
                        tokens_selected=res["tokens_selected"],
                        id_value=r["__id"],
                        gt_label_int=int(r["__target"]),
                        topk=args.topk
                    )
                )
            except Exception as e:
                row_err = {"id": r["__id"], "text": text, "result": "ERROR", "ground_truth": "high" if int(r["__target"])==1 else "low"}
                for i in range(args.topk):
                    row_err[f"word_{i+1}"] = ""
                    row_err[f"word_{i+1}_score"] = ""
                row_err["error"] = str(e)
                rows_out.append(row_err)
            finally:
                pbar.update(1)
        pbar.close()

    # ===== 导出 CSV（按指定列顺序） =====
    cols = ["id", "text", "result", "ground_truth"]
    for i in range(args.topk):
        cols += [f"word_{i+1}", f"word_{i+1}_score"]
    if any(("error" in r) for r in rows_out):
        cols += ["error"]

    out_df = pd.DataFrame(rows_out)
    out_df = out_df[cols]
    out_path = Path(args.out)
    out_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"[DONE] Saved {len(out_df)} rows to: {out_path.resolve()}")

if __name__ == "__main__":
    main()
