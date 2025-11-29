#!/usr/bin/env python
# -*- coding: utf-8 -*-

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
from torch.nn.functional import softmax
from transformers import AutoConfig, AutoModel, AutoTokenizer
from transformers.tokenization_utils_fast import PreTrainedTokenizerFast

# ---------- 与训练一致的模型定义 ----------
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

# ---------- 加载 ----------
def load_bundle(model_dir: str):
    mdir = Path(model_dir)

    # 自定义配置 & base model
    custom_cfg = json.loads((mdir / "custom_model_config.json").read_text(encoding="utf-8"))
    base_model_name = custom_cfg.get("model_name", "roberta-base")

    # tokenizer（优先从 outdir，失败回退到 base；要求 Fast）
    try:
        tokenizer = AutoTokenizer.from_pretrained(mdir, use_fast=True)
    except Exception:
        tokenizer = None
    if not isinstance(tokenizer, PreTrainedTokenizerFast):
        tokenizer = AutoTokenizer.from_pretrained(base_model_name, use_fast=True)
        if not isinstance(tokenizer, PreTrainedTokenizerFast):
            raise RuntimeError("Fast tokenizer is required but could not be loaded.")

    # encoder from outdir
    cfg = AutoConfig.from_pretrained(mdir)
    encoder = AutoModel.from_pretrained(mdir, config=cfg)

    # 组装完整模型并载入分类头参数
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

    # label_map
    label_map = None
    lm_path = mdir / "label_map.json"
    if lm_path.exists():
        label_map = json.loads(lm_path.read_text(encoding="utf-8"))
        label_map = {int(k): v for k, v in label_map.items()}

    # 阈值：若缺失，回退0.5并告警
    thr = 0.5
    p = mdir / "best_threshold.txt"
    if p.exists():
        try:
            thr = float(p.read_text(encoding="utf-8").strip())
        except Exception:
            pass

    return tokenizer, model, label_map, thr

# ---------- IG 归因 ----------
@torch.inference_mode(False)
def integrated_gradients(model, input_ids, attention_mask, n_steps=64, baseline_strategy="pad", pad_token_id: int = None):
    emb_layer = model.encoder.get_input_embeddings()
    embeds = emb_layer(input_ids)  # [1,L,H]

    # baseline
    if baseline_strategy == "zero":
        baseline = torch.zeros_like(embeds)
    else:
        if pad_token_id is None:
            pad_token_id = getattr(model.encoder.config, "pad_token_id", 1)
        pad_vec = emb_layer.weight[pad_token_id]
        baseline = pad_vec.view(1,1,-1).expand_as(embeds).contiguous()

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
    ig = (embeds - baseline) * avg_grad  # [1,L,H]
    token_abs = ig.abs().sum(dim=-1).squeeze(0).detach().cpu()
    token_signed = ig.sum(dim=-1).squeeze(0).detach().cpu()
    return token_abs, token_signed

def aggregate_words(enc_fast, text: str, token_abs, token_signed):
    """
    enc_fast: BatchEncoding（含 .word_ids() / "offset_mapping"）
    返回：按 abs 降序的词级列表
    """
    word_ids = enc_fast.word_ids(0)
    offsets = enc_fast["offset_mapping"][0].tolist()

    sums_abs, sums_signed, spans = {}, {}, {}
    for i, wid in enumerate(word_ids):
        if wid is None:
            continue
        sums_abs[wid] = sums_abs.get(wid, 0.0) + float(token_abs[i])
        sums_signed[wid] = sums_signed.get(wid, 0.0) + float(token_signed[i])
        s, e = offsets[i]
        if wid not in spans:
            spans[wid] = [s, e]
        else:
            spans[wid][1] = e

    words = []
    for wid in sorted(spans.keys()):
        s, e = spans[wid]
        wtext = text[s:e]
        words.append({"word": wtext, "score_abs": sums_abs[wid], "score_signed": sums_signed[wid], "span": [int(s), int(e)]})
    words.sort(key=lambda x: x["score_abs"], reverse=True)
    return words

def filter_words(words: List[Dict[str, Any]], final_label: int, topk: Optional[int], min_abs: Optional[float]) -> List[Dict[str, Any]]:
    """
    只保留“方向与最终判别一致”的词：
      - final_label == 1 (high)：score_signed > 0
      - final_label == 0 (low) ：score_signed < 0
    然后按 abs 降序，先用 min_abs 过滤，再截断到 topk（若提供）。
    """
    if final_label == 1:
        keep = [w for w in words if w["score_signed"] > 0]
    else:
        keep = [w for w in words if w["score_signed"] < 0]

    if min_abs is not None and min_abs > 0:
        keep = [w for w in keep if abs(w["score_abs"]) >= min_abs]

    # 已经按 abs 降序
    if topk is not None and topk > 0 and len(keep) > topk:
        keep = keep[:topk]
    return keep

def explain_text(model_dir: str, text: str, max_length: int = 192, n_steps: int = 64,
                 topk: Optional[int] = 5, min_abs: Optional[float] = None,
                 return_all_words: bool = False) -> Dict[str, Any]:
    tokenizer, model, label_map, best_thr = load_bundle(model_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    model.to(device)

    # 1) 保留 enc_fast 给聚合；2) enc_tensors喂模型
    enc_fast = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
        add_special_tokens=True,
        return_offsets_mapping=True
    )
    enc_tensors = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in enc_fast.items()}

    with torch.no_grad():
        logits = model(input_ids=enc_tensors["input_ids"], attention_mask=enc_tensors["attention_mask"])
        probs = softmax(logits, dim=-1).squeeze(0).tolist()
        prob_neg, prob_pos = probs[0], probs[1]

    # -------- 只用“最优阈值”给最终判别 --------
    final_label = 1 if prob_pos >= best_thr else 0
    final_name = None
    if label_map and final_label in label_map:
        final_name = label_map[final_label]

    # IG
    token_abs, token_signed = integrated_gradients(
        model,
        input_ids=enc_tensors["input_ids"],
        attention_mask=enc_tensors["attention_mask"],
        n_steps=n_steps,
        baseline_strategy="pad",
        pad_token_id=tokenizer.pad_token_id
    )
    words_all = aggregate_words(enc_fast, text, token_abs.cpu(), token_signed.cpu())

    # 只保留与最终判别一致的“重要词”
    words_kept = filter_words(words_all, final_label=final_label, topk=topk, min_abs=min_abs)

    out = {
        "text": text,
        "decision_label": final_label,
        "decision_name": final_name if final_name is not None else str(final_label),
        "prob_pos": prob_pos,
        "prob_neg": prob_neg,
        "threshold": best_thr,
        "tokens_selected": words_kept,
    }
    if return_all_words:
        out["tokens_all_sorted"] = words_all
    return out

if __name__ == "__main__":
    import argparse, pprint
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--max-length", type=int, default=192)
    ap.add_argument("--n-steps", type=int, default=64)
    ap.add_argument("--topk", type=int, default=5, help="保留前K个影响力词（与最终判别方向一致）")
    ap.add_argument("--min-abs", type=float, default=None, help="保留影响力>=该阈值的词（与最终判别方向一致）")
    ap.add_argument("--return-all-words", action="store_true", help="调试用途：同时返回完整词列表（按abs降序）")
    args = ap.parse_args()

    res = explain_text(
        model_dir=args.model_dir,
        text=args.text,
        max_length=args.max_length,
        n_steps=args.n_steps,
        topk=args.topk,
        min_abs=args.min_abs,
        return_all_words=args.return_all_words
    )

    # 输出（不显示裸预测，只显示最优阈值判别）
    print(f"Decision: {res['decision_name']} (pos={res['prob_pos']:.4f}, thr={res['threshold']:.4f})")
    for r in res["tokens_selected"]:
        print(f"{r['word']}\tabs={r['score_abs']:.4f}\tsigned={r['score_signed']:.4f}")
    if args.return_all_words:
        print("\n[DEBUG] All tokens (sorted by abs):")
        for r in res["tokens_all_sorted"][:30]:
            print(f"{r['word']}\tabs={r['score_abs']:.4f}\tsigned={r['score_signed']:.4f}")