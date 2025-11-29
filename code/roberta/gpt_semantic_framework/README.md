# GPT Semantic Segmentation Framework

A novel framework for training and explaining RoBERTa-based tweet engagement classification models using GPT-powered semantic segmentation.

## Overview

This framework provides:

1. **Training**: Three model variants trained on different text filtering strategies
   - **Raw**: Full tweets with URL→`<url>`, @→`<user>` replacements
   - **No_at**: Tweets filtered to exclude @mentions
   - **Clean**: Pure text only (no emoji, @, #, or URLs)

2. **Explanation**: GPT-based semantic segmentation + Integrated Gradients attribution
   - Uses GPT to segment tweets into meaningful semantic units
   - Computes token-level IG scores and aggregates by semantic segments
   - Returns top-5 most influential segments per tweet

## Architecture

### Model Architecture
- **Encoder**: RoBERTa-base
- **Pooling**: Mean pooling with attention mask
- **Regularization**: Multi-Sample Dropout (MSD=5)
- **Head**: Linear classifier (hidden_size → 2 classes)
- **Loss**: CrossEntropyLoss + Label Smoothing (0.05)

### Training Details
- **Data**: Top-2000 + Bottom-2000 engagement tweets (K=2000)
- **Engagement Score**: `log1p(likes) - log1p(followers)`
- **Optimizer**: AdamW (lr=2e-5, weight_decay=0.1)
- **Scheduler**: Cosine with warmup (6%)
- **Early Stopping**: Patience=2 epochs on validation F1
- **Threshold Optimization**: Grid search on validation set

### Explanation Pipeline
1. **GPT Segmentation**: Break tweet into semantic units
   - Types: mention, hashtag, url, emoji, single_word, two_word_phrase, three_word_phrase, multi_word_phrase, number, other
   - Punctuation segments are filtered out

2. **IG Attribution**: Compute token-level importance scores
   - Baseline: PAD token embedding
   - Integration steps: 64
   - Target: margin between classes (logit[1] - logit[0])

3. **Aggregation**: Token-level averaging within each semantic segment

4. **Filtering**: Keep only segments aligned with model decision
   - High engagement prediction → positive signed scores
   - Low engagement prediction → negative signed scores

5. **Output**: Top-5 most influential segments

## Installation

```bash
# Clone or navigate to the project directory
cd gpt_semantic_framework

# Install dependencies
pip install torch transformers datasets scikit-learn pandas openpyxl tqdm openai emoji

# Set OpenAI API key
export OPENAI_API_KEY="your-api-key-here"
```

## Usage

### Quick Start (Full Pipeline)

```bash
python run_all.py \
  --data ../twitter_text_and_engagement.xlsx \
  --openai-api-key "your-api-key" \
  --k 2000 \
  --epochs 5
```

### Training Only

```bash
python train_all_models.py \
  --data ../twitter_text_and_engagement.xlsx \
  --outdir ./models \
  --K 2000 \
  --epochs 5 \
  --batch-size 16 \
  --lr 2e-5
```

### Explanation Only

```bash
# For raw model
python gpt_semantic_explain.py \
  --model-dir ./models/model_raw \
  --data ../twitter_text_and_engagement.xlsx \
  --output ./results/explanation_raw.csv \
  --openai-api-key "your-api-key" \
  --k 2000 \
  --topk 5

# For no_at model
python gpt_semantic_explain.py \
  --model-dir ./models/model_no_at \
  --data ../twitter_text_and_engagement.xlsx \
  --output ./results/explanation_no_at.csv \
  --openai-api-key "your-api-key" \
  --k 2000 \
  --topk 5

# For clean model
python gpt_semantic_explain.py \
  --model-dir ./models/model_clean \
  --data ../twitter_text_and_engagement.xlsx \
  --output ./results/explanation_clean.csv \
  --openai-api-key "your-api-key" \
  --k 2000 \
  --topk 5
```

## Output Structure

### Training Outputs (`models/`)
```
models/
├── model_raw/
│   ├── config.json
│   ├── model_state.bin
│   ├── tokenizer.json
│   ├── best_threshold.txt
│   ├── metrics_test.json
│   └── ...
├── model_no_at/
│   └── ...
├── model_clean/
│   └── ...
└── training_summary.json
```

### Explanation Outputs (`results/`)

CSV files with columns:
- `id`: Tweet ID
- `text`: Full tweet text
- `ground_truth`: Always "high" (top-2000 high engagement)
- `model_decision`: Model prediction ("high" or "low")
- `prob_high`: Probability of high engagement
- `segment_1_text`: Text of 1st most influential segment
- `segment_1_type`: Type label (mention/hashtag/url/phrase/etc.)
- `segment_1_score`: Absolute attribution score
- `segment_2_*`: 2nd segment...
- `segment_5_*`: 5th segment...

## GPT Segmentation Types

| Type | Description | Example |
|------|-------------|---------|
| `mention` | @username references | `@john` |
| `hashtag` | #tags | `#ai` |
| `url` | Web links | `https://example.com` |
| `emoji` | Emoji characters | `😊` |
| `single_word` | Individual content word | `love` |
| `two_word_phrase` | 2-word semantic unit | `great product` |
| `three_word_phrase` | 3-word semantic unit | `check it out` |
| `multi_word_phrase` | 4+ word phrase | `I can't believe this` |
| `number` | Numeric tokens | `2025`, `3.5k` |
| `other` | Unclassified text | (rare) |

Note: `punctuation` segments are filtered out from final results.

## Key Features

✅ **Token-level aggregation**: More accurate than word-level for multi-subword tokens  
✅ **Direction-aligned filtering**: Only shows segments supporting the model's decision  
✅ **Semantic-aware segmentation**: GPT groups words into meaningful phrases  
✅ **Multi-model comparison**: Compare how different text filters affect attributions  
✅ **Reproducible**: Seed-controlled, deterministic training  

## Requirements

- Python 3.8+
- PyTorch 2.0+
- Transformers 4.41+
- OpenAI API access (GPT-4 or GPT-4o-mini recommended)
- CUDA GPU (recommended, but CPU works)

## Citation

If you use this framework, please cite:
```
[Your citation information]
```

## License

[Your license]

