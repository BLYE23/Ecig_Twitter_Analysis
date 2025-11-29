#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
GPT-based semantic segmentation and attribution analysis
- Use GPT to segment tweets into semantic units
- Calculate token-level IG scores and aggregate by semantic units
- Export top-5 most influential segments per tweet
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.nn.functional import softmax
from tqdm.auto import tqdm

from transformers import (
    AutoTokenizer, AutoConfig, AutoModel
)
from transformers.tokenization_utils_fast import PreTrainedTokenizerFast

# OpenAI API
try:
    from openai import OpenAI
except ImportError:
    print("[ERROR] openai package not found. Install with: pip install openai")
    sys.exit(1)

# Set output encoding for Windows
if sys.platform == 'win32':
    import codecs
    sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer, 'strict')
    sys.stderr = codecs.getwriter('utf-8')(sys.stderr.buffer, 'strict')

# -------------------- Model Definition (same as training) --------------------
def mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).type_as(last_hidden_state)
    summed = torch.sum(last_hidden_state * mask, dim=1)
    counts = torch.clamp(mask.sum(dim=1), min=1e-9)
    return summed / counts

class TweetTextClassifierMSD(nn.Module):
    def __init__(self, encoder: AutoModel, dropout: float = 0.2, msd: int = 5, label_smoothing: float = 0.05):
        super().__init__()
        self.encoder = encoder
        hidden = encoder.config.hidden_size
        self.msd = msd
        self.dropouts = nn.ModuleList([nn.Dropout(dropout) for _ in range(msd)])
        self.classifier = nn.Linear(hidden, 2)

    def forward(self, input_ids=None, attention_mask=None, inputs_embeds=None):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask, inputs_embeds=inputs_embeds, return_dict=True)
        pooled = mean_pool(out.last_hidden_state, attention_mask)
        logits_list = [self.classifier(dp(pooled)) for dp in self.dropouts]
        logits = torch.stack(logits_list, dim=0).mean(dim=0)
        return logits

# -------------------- Model Loading --------------------
def load_model_bundle(model_dir: str):
    """Load tokenizer, model, label_map, and best threshold"""
    mdir = Path(model_dir)
    
    custom_cfg = json.loads((mdir / "custom_model_config.json").read_text(encoding="utf-8"))
    base_model_name = custom_cfg.get("model_name", "roberta-base")
    
    # Load tokenizer (must be fast)
    try:
        tokenizer = AutoTokenizer.from_pretrained(mdir, use_fast=True)
    except Exception:
        tokenizer = None
    if not isinstance(tokenizer, PreTrainedTokenizerFast):
        tokenizer = AutoTokenizer.from_pretrained(base_model_name, use_fast=True)
        if not isinstance(tokenizer, PreTrainedTokenizerFast):
            raise RuntimeError("Fast tokenizer is required.")
    
    # Load encoder
    cfg = AutoConfig.from_pretrained(mdir)
    encoder = AutoModel.from_pretrained(mdir, config=cfg)
    
    # Build full model and load state
    model = TweetTextClassifierMSD(
        encoder=encoder,
        dropout=custom_cfg.get("dropout", 0.2),
        msd=custom_cfg.get("msd", 5),
        label_smoothing=custom_cfg.get("label_smoothing", 0.05),
    )
    state = torch.load(mdir / "model_state.bin", map_location="cpu")
    model.load_state_dict(state, strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    
    # Load label map
    label_map = None
    lm_path = mdir / "label_map.json"
    if lm_path.exists():
        label_map = json.loads(lm_path.read_text(encoding="utf-8"))
        label_map = {int(k): v for k, v in label_map.items()}
    
    # Load threshold
    thr = 0.5
    p = mdir / "best_threshold.txt"
    if p.exists():
        try:
            thr = float(p.read_text(encoding="utf-8").strip())
        except Exception:
            pass
    
    return tokenizer, model, label_map, thr

# -------------------- Integrated Gradients --------------------
@torch.inference_mode(False)
def integrated_gradients(model, input_ids, attention_mask, n_steps=64, baseline_strategy="pad", pad_token_id: int = None):
    """
    Compute token-level IG attributions
    Returns: token_abs, token_signed (both shape [seq_len])
    """
    emb_layer = model.encoder.get_input_embeddings()
    embeds = emb_layer(input_ids)  # [1, L, H]
    
    # Baseline
    if baseline_strategy == "zero":
        baseline = torch.zeros_like(embeds)
    else:
        if pad_token_id is None:
            pad_token_id = getattr(model.encoder.config, "pad_token_id", 1)
        pad_vec = emb_layer.weight[pad_token_id]
        baseline = pad_vec.view(1, 1, -1).expand_as(embeds).contiguous()
    
    total_grad = torch.zeros_like(embeds)
    for i in range(1, n_steps + 1):
        alpha = float(i) / n_steps
        x = baseline + alpha * (embeds - baseline)
        x.requires_grad_(True)
        logits = model(inputs_embeds=x, attention_mask=attention_mask)
        margin = (logits[:, 1] - logits[:, 0]).sum()
        grad = torch.autograd.grad(margin, x, retain_graph=False, create_graph=False)[0]
        total_grad += grad
    
    avg_grad = total_grad / n_steps
    ig = (embeds - baseline) * avg_grad  # [1, L, H]
    token_abs = ig.abs().sum(dim=-1).squeeze(0).detach()  # [L]
    token_signed = ig.sum(dim=-1).squeeze(0).detach()  # [L]
    return token_abs, token_signed

# -------------------- GPT Semantic Segmentation --------------------
GPT_SEGMENTATION_PROMPT = """Act like an expert NLP annotator specialized in semantic segmentation of social media text.

Your goal is to take a single tweet and split it into ordered semantic segments, then assign each segment a type label for downstream model interpretability and attribution analysis.

Objective:
- Cover the entire tweet (all non-whitespace characters) with non-overlapping segments.
- Make each segment as SMALL as possible - prefer single words over phrases.
- CRITICAL: Maximum 3 words per segment (except mentions, hashtags, URLs, emojis).

Process:
Step 1: Read the tweet exactly as given, without correcting spelling, casing, or spacing.
Step 2: Identify and isolate all mentions, hashtags, URLs, and emojis as individual segments.
Step 3: For remaining words, DEFAULT to single_word segments. Only combine words into phrases when they form a tight semantic unit that loses meaning when split (e.g., "ice cream", "vape juice", "thank you").
Step 4: NEVER create phrases longer than 3 words. If tempted to create a longer phrase, break it into smaller segments.
Step 5: For each segment, choose exactly one type label from the segment type set below.
Step 6: Output all segments as a JSON array in original left-to-right order, with no additional explanations.

Segment type set:
- mention: tokens starting with "@" that refer to users.
- hashtag: tokens starting with "#".
- url: any web link.
- emoji: emoji characters or sequences.
- punctuation: standalone punctuation marks (e.g. "!", "?", "...").
- single_word: single content word kept as its own unit (PREFERRED).
- two_word_phrase: two-word phrase (only if strongly connected).
- three_word_phrase: three-word phrase (only if inseparable unit).
- number: numeric tokens (e.g. "2025", "3.5k").
- other: text that must be preserved but does not fit any category above.

Segmentation rules:
- DEFAULT to single_word segments. Phrases are the EXCEPTION, not the rule.
- NEVER create phrases with 4+ words. Maximum is 3 words.
- Do not drop or invent text; segment text must match contiguous spans of the original tweet.
- Segments must not overlap.
- Mentions, hashtags, URLs, and emojis must always be separate segments.
- When in doubt, prefer smaller segments over larger ones.

Good example:
TWEET: "I love this amazing vape product"
GOOD:
[
  {"index": 1, "text": "I", "type": "single_word"},
  {"index": 2, "text": "love", "type": "single_word"},
  {"index": 3, "text": "this", "type": "single_word"},
  {"index": 4, "text": "amazing", "type": "single_word"},
  {"index": 5, "text": "vape product", "type": "two_word_phrase"},
]

BAD (too long):
[
  {"index": 1, "text": "I love this amazing vape product", "type": "multi_word_phrase"}
]

Input format:
TWEET: "<tweet text here>"

Output format (JSON only, no comments or extra text):
[
  {"index": 1, "text": "@john", "type": "mention"},
  {"index": 2, "text": "I", "type": "single_word"},
  {"index": 3, "text": "love", "type": "single_word"},
  {"index": 4, "text": "this", "type": "single_word"},
  {"index": 5, "text": "!", "type": "punctuation"},
  {"index": 6, "text": "#ai", "type": "hashtag"}
]

Take a deep breath and work on this problem step-by-step. Remember: PREFER SINGLE WORDS, MAXIMUM 3 WORDS PER SEGMENT."""

def call_gpt_segmentation(client: OpenAI, tweet_text: str, model: str = "gpt-4o-mini", max_retries: int = 3) -> Optional[List[Dict[str, Any]]]:
    """
    Call GPT API to segment tweet into semantic units
    Returns list of segments or None on failure
    """
    # Truncate very long tweets to avoid token limits
    if len(tweet_text) > 500:
        tweet_text = tweet_text[:500] + "..."
    
    user_message = f'TWEET: "{tweet_text}"\n\nIMPORTANT: Return ONLY the JSON array, no explanations. Limit to maximum 25 segments.'
    
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": GPT_SEGMENTATION_PROMPT},
                    {"role": "user", "content": user_message}
                ],
                temperature=0.0,
                max_tokens=2000,  # Increased from 1000
            )
            
            content = response.choices[0].message.content.strip()
            
            # Try to fix common issues
            # Remove markdown code blocks if present
            content = re.sub(r'^```json\s*', '', content)
            content = re.sub(r'\s*```$', '', content)
            
            # Extract JSON from response (handle cases where GPT adds explanation text)
            # Try to find JSON array
            json_match = re.search(r'\[.*?\]', content, re.DOTALL)
            if json_match:
                json_str = json_match.group(0)
                try:
                    segments = json.loads(json_str)
                    # Limit number of segments to avoid overwhelming results
                    if len(segments) > 30:
                        segments = segments[:30]
                    return segments
                except json.JSONDecodeError:
                    # Try to fix incomplete JSON by adding closing bracket
                    if not json_str.rstrip().endswith(']'):
                        # Find last complete object
                        last_complete = json_str.rfind('},')
                        if last_complete > 0:
                            json_str = json_str[:last_complete+1] + '\n]'
                            try:
                                segments = json.loads(json_str)
                                return segments
                            except:
                                pass
                    raise
            else:
                # Try parsing entire content as JSON
                segments = json.loads(content)
                return segments
                
        except json.JSONDecodeError as e:
            if attempt < max_retries - 1:
                # Wait before retry
                import time
                time.sleep(1)
                continue
            else:
                # On final failure, return a simple fallback segmentation
                return create_fallback_segments(tweet_text)
                
        except Exception as e:
            if attempt < max_retries - 1:
                import time
                time.sleep(1)
                continue
            else:
                return create_fallback_segments(tweet_text)
    
    return create_fallback_segments(tweet_text)

def create_fallback_segments(text: str) -> List[Dict[str, Any]]:
    """
    Create simple fallback segmentation when GPT fails
    Just split by spaces and identify basic types
    """
    import re
    
    segments = []
    words = text.split()
    index = 1
    
    for word in words[:20]:  # Limit to 20 words
        word = word.strip()
        if not word:
            continue
            
        if word.startswith('@'):
            seg_type = "mention"
        elif word.startswith('#'):
            seg_type = "hashtag"
        elif word.startswith('http'):
            seg_type = "url"
        elif re.match(r'^[0-9.,]+[kKmM]?$', word):
            seg_type = "number"
        else:
            seg_type = "single_word"
        
        segments.append({
            "index": index,
            "text": word,
            "type": seg_type
        })
        index += 1
    
    return segments

# -------------------- Token-to-Segment Mapping --------------------
def map_tokens_to_segments(
    tweet_text: str,
    segments: List[Dict[str, Any]],
    enc_fast,
    token_abs: torch.Tensor,
    token_signed: torch.Tensor
) -> List[Dict[str, Any]]:
    """
    Map token-level scores to semantic segments
    Aggregate scores at token level (average all tokens in each segment)
    
    Returns: list of segments with scores
    """
    word_ids = enc_fast.word_ids(0)  # Maps token_idx -> word_idx (or None for special tokens)
    offsets = enc_fast["offset_mapping"][0].tolist()  # Character offsets for each token
    
    # Build mapping from character position to token index
    char_to_token = {}
    for tok_idx, (start, end) in enumerate(offsets):
        if word_ids[tok_idx] is not None:  # Skip special tokens
            for char_pos in range(start, end):
                char_to_token[char_pos] = tok_idx
    
    # For each segment, find which tokens belong to it
    segments_with_scores = []
    for seg in segments:
        seg_text = seg["text"]
        seg_type = seg["type"]
        
        # Skip punctuation
        if seg_type == "punctuation":
            continue
        
        # Find segment in tweet
        seg_start = tweet_text.find(seg_text)
        if seg_start == -1:
            # Segment not found in tweet (GPT hallucination or whitespace issue)
            # Try case-insensitive search
            seg_start = tweet_text.lower().find(seg_text.lower())
            if seg_start == -1:
                print(f"[WARNING] Segment not found in tweet: '{seg_text}'")
                continue
        
        seg_end = seg_start + len(seg_text)
        
        # Collect all token indices that overlap with this segment
        token_indices = []
        for char_pos in range(seg_start, seg_end):
            if char_pos in char_to_token:
                tok_idx = char_to_token[char_pos]
                if tok_idx not in token_indices:
                    token_indices.append(tok_idx)
        
        if len(token_indices) == 0:
            # No tokens mapped to this segment
            print(f"[WARNING] No tokens mapped to segment: '{seg_text}'")
            continue
        
        # Aggregate scores: average over all tokens in segment (token-level aggregation)
        seg_abs_scores = [float(token_abs[i]) for i in token_indices]
        seg_signed_scores = [float(token_signed[i]) for i in token_indices]
        
        avg_abs = np.mean(seg_abs_scores)
        avg_signed = np.mean(seg_signed_scores)
        
        segments_with_scores.append({
            "text": seg_text,
            "type": seg_type,
            "score_abs": float(avg_abs),
            "score_signed": float(avg_signed),
        })
    
    return segments_with_scores

# -------------------- Filter and Sort Segments --------------------
def filter_top_segments(
    segments: List[Dict[str, Any]],
    decision_label: int,
    topk: int = 5
) -> List[Dict[str, Any]]:
    """
    Filter segments that align with decision direction, then return top-k by abs score
    - decision_label == 1 (high): keep score_signed > 0
    - decision_label == 0 (low): keep score_signed < 0
    """
    if decision_label == 1:
        filtered = [s for s in segments if s["score_signed"] > 0]
    else:
        filtered = [s for s in segments if s["score_signed"] < 0]
    
    # Sort by absolute score (descending)
    filtered.sort(key=lambda x: abs(x["score_abs"]), reverse=True)
    
    # Return top-k
    return filtered[:topk]

# -------------------- Data Loading --------------------
REQ_COLS = ("tweet_text", "tweet_favorite_count", "user_followers_count")

def load_table(path: str) -> pd.DataFrame:
    p = path.lower()
    if p.endswith((".xlsx", ".xls")):
        return pd.read_excel(path)
    if p.endswith(".csv"):
        return pd.read_csv(path)
    raise ValueError("Unsupported file type.")

def select_top_k(df: pd.DataFrame, k: int) -> pd.DataFrame:
    """Select top-k high engagement tweets"""
    for c in REQ_COLS:
        if c not in df.columns:
            raise ValueError(f'Missing column "{c}"')
    
    text_col, likes_col, followers_col = REQ_COLS
    work = df[[text_col, likes_col, followers_col]].dropna().copy()
    work[likes_col] = pd.to_numeric(work[likes_col], errors="coerce")
    work[followers_col] = pd.to_numeric(work[followers_col], errors="coerce")
    work = work.dropna()
    
    work = work[work[likes_col] > 0].copy()
    work["engagement_score"] = np.log1p(work[likes_col]) - np.log1p(work[followers_col])
    work = work.sort_values("engagement_score", ascending=False).reset_index(drop=True)
    
    top_k = work.head(k).copy()
    top_k["ground_truth"] = "high"
    top_k = top_k.rename(columns={text_col: "text"})
    return top_k[["text", "engagement_score", "ground_truth"]]

# -------------------- Main Explanation Function --------------------
def explain_with_gpt_segmentation(
    model_dir: str,
    data_path: str,
    output_path: str,
    openai_api_key: str,
    k: int = 2000,
    n_steps: int = 64,
    topk: int = 5,
    max_length: int = 192,
    gpt_model: str = "gpt-4o-mini"
):
    """
    Main explanation pipeline with GPT semantic segmentation
    """
    print(f"\n{'='*80}")
    print(f"GPT SEMANTIC SEGMENTATION EXPLANATION")
    print(f"Model: {model_dir}")
    print(f"{'='*80}\n")
    
    # Initialize OpenAI client
    client = OpenAI(api_key=openai_api_key)
    
    # Load model
    print("[1/5] Loading model...")
    tokenizer, model, label_map, best_thr = load_model_bundle(model_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"  Device: {device}")
    print(f"  Best threshold: {best_thr:.4f}")
    
    # Load data
    print(f"[2/5] Loading top-{k} high engagement tweets...")
    df = load_table(data_path)
    top_k_df = select_top_k(df, k)
    print(f"  Selected {len(top_k_df)} tweets")
    
    # Process each tweet
    print(f"[3/5] Processing tweets with GPT segmentation...")
    results = []
    error_count = 0
    
    # Save results periodically
    save_interval = 50
    output_path_obj = Path(output_path)
    
    pbar = tqdm(total=len(top_k_df), desc="Explaining tweets", ncols=100)
    for idx, row in top_k_df.iterrows():
        text = str(row["text"])
        ground_truth = row["ground_truth"]
        
        try:
            # Step 1: GPT segmentation
            segments = call_gpt_segmentation(client, text, model=gpt_model)
            if segments is None or len(segments) == 0:
                error_count += 1
                # Create a minimal error entry
                result = {
                    "id": idx,
                    "text": text,
                    "ground_truth": ground_truth,
                    "model_decision": "error",
                    "prob_high": 0.0,
                }
                for i in range(topk):
                    result[f"segment_{i+1}_text"] = ""
                    result[f"segment_{i+1}_type"] = ""
                    result[f"segment_{i+1}_score"] = ""
                results.append(result)
                pbar.update(1)
                continue
            
            # Step 2: Tokenize and encode
            enc_fast = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=max_length,
                add_special_tokens=True,
                return_offsets_mapping=True
            )
            enc_tensors = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in enc_fast.items()}
            
            # Step 3: Model prediction
            with torch.no_grad():
                logits = model(input_ids=enc_tensors["input_ids"], attention_mask=enc_tensors["attention_mask"])
                probs = softmax(logits, dim=-1).squeeze(0).tolist()
                prob_pos = probs[1]
            decision_label = 1 if prob_pos >= best_thr else 0
            decision_name = "high" if decision_label == 1 else "low"
            
            # Step 4: IG attribution
            token_abs, token_signed = integrated_gradients(
                model,
                input_ids=enc_tensors["input_ids"],
                attention_mask=enc_tensors["attention_mask"],
                n_steps=n_steps,
                baseline_strategy="pad",
                pad_token_id=tokenizer.pad_token_id
            )
            
            # Step 5: Map tokens to segments
            segments_with_scores = map_tokens_to_segments(
                text, segments, enc_fast, token_abs.cpu(), token_signed.cpu()
            )
            
            # Step 6: Filter top-k segments
            top_segments = filter_top_segments(segments_with_scores, decision_label, topk)
            
            # Step 7: Build result row
            result = {
                "id": idx,
                "text": text,
                "ground_truth": ground_truth,
                "model_decision": decision_name,
                "prob_high": prob_pos,
            }
            
            # Add top-k segments
            for i in range(topk):
                if i < len(top_segments):
                    result[f"segment_{i+1}_text"] = top_segments[i]["text"]
                    result[f"segment_{i+1}_type"] = top_segments[i]["type"]
                    result[f"segment_{i+1}_score"] = top_segments[i]["score_abs"]
                else:
                    result[f"segment_{i+1}_text"] = ""
                    result[f"segment_{i+1}_type"] = ""
                    result[f"segment_{i+1}_score"] = ""
            
            results.append(result)
            
            # Periodic save
            if len(results) % save_interval == 0:
                temp_df = pd.DataFrame(results)
                cols = ["id", "text", "ground_truth", "model_decision", "prob_high"]
                for i in range(topk):
                    cols.extend([f"segment_{i+1}_text", f"segment_{i+1}_type", f"segment_{i+1}_score"])
                if len(temp_df) > 0:
                    temp_df = temp_df[cols]
                temp_df.to_csv(output_path_obj, index=False, encoding="utf-8-sig")
            
        except Exception as e:
            error_count += 1
            # Create error entry
            result = {
                "id": idx,
                "text": text,
                "ground_truth": ground_truth,
                "model_decision": "error",
                "prob_high": 0.0,
            }
            for i in range(topk):
                result[f"segment_{i+1}_text"] = ""
                result[f"segment_{i+1}_type"] = ""
                result[f"segment_{i+1}_score"] = ""
            results.append(result)
        
        pbar.update(1)
    
    pbar.close()
    
    print(f"\n[INFO] Completed with {error_count} errors out of {len(top_k_df)} tweets ({error_count/len(top_k_df)*100:.1f}%)")
    
    # Save results
    print(f"[4/5] Saving results to {output_path}...")
    cols = ["id", "text", "ground_truth", "model_decision", "prob_high"]
    for i in range(topk):
        cols.extend([f"segment_{i+1}_text", f"segment_{i+1}_type", f"segment_{i+1}_score"])
    
    out_df = pd.DataFrame(results)
    if len(out_df) > 0:
        out_df = out_df[cols]
    out_df.to_csv(output_path, index=False, encoding="utf-8-sig")
    
    print(f"[5/5] Complete! Saved {len(out_df)} results.")
    print(f"  Output: {Path(output_path).resolve()}")

# -------------------- CLI --------------------
def main():
    parser = argparse.ArgumentParser(description="GPT semantic segmentation explanation")
    parser.add_argument("--model-dir", required=True, help="Path to trained model directory")
    parser.add_argument("--data", required=True, help="Path to data file")
    parser.add_argument("--output", required=True, help="Output CSV path")
    parser.add_argument("--openai-api-key", required=False, help="OpenAI API key (or set OPENAI_API_KEY env var)")
    parser.add_argument("--k", type=int, default=2000, help="Number of top high-engagement tweets to explain")
    parser.add_argument("--topk", type=int, default=5, help="Number of top segments to keep per tweet")
    parser.add_argument("--n-steps", type=int, default=64, help="IG integration steps")
    parser.add_argument("--max-length", type=int, default=192, help="Max sequence length")
    parser.add_argument("--gpt-model", type=str, default="gpt-4o-mini", help="GPT model to use")
    
    args = parser.parse_args()
    
    # Get API key
    api_key = args.openai_api_key or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("[ERROR] OpenAI API key not provided. Use --openai-api-key or set OPENAI_API_KEY env var.")
        sys.exit(1)
    
    explain_with_gpt_segmentation(
        model_dir=args.model_dir,
        data_path=args.data,
        output_path=args.output,
        openai_api_key=api_key,
        k=args.k,
        n_steps=args.n_steps,
        topk=args.topk,
        max_length=args.max_length,
        gpt_model=args.gpt_model
    )

if __name__ == "__main__":
    main()

