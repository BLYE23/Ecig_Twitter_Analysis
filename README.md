# E-cigarette Twitter Analysis

This project focuses on analyzing e-cigarette-related Twitter data using various natural language processing and machine learning techniques for topic modeling, feature labeling, and sentiment analysis.

## ⚠️ Important Notice

**This repository contains code files only. Data files are NOT included and are not publicly available.**

If you want to run this code, you need to prepare your own Twitter dataset and organize data files according to the structure described below.

## 📋 Project Structure

```
ecig/
├── code/                           # Main code directory
│   ├── twitter_data_downloader.py  # Twitter data downloader
│   ├── data_process.ipynb          # Data processing scripts
│   │
│   ├── bertopic/                   # BERTopic topic modeling
│   │   └── code/                   # BERTopic core code
│   │       ├── main.py             # Main program entry
│   │       ├── model.py            # Model definition
│   │       ├── preprocessing.py    # Data preprocessing
│   │       ├── embeddings.py       # Text embeddings
│   │       ├── topic_analysis.py   # Topic analysis
│   │       └── ...
│   │
│   ├── roberta/                    # RoBERTa model training and explanation
│   │   ├── train_roberta_raw.py    # Train model on raw data
│   │   ├── train_roberta_clean.py  # Train model on cleaned data
│   │   ├── train_roberta_no_at.py  # Train model without @ mentions
│   │   ├── batch_explain.py        # Batch explanation of predictions
│   │   └── gpt_semantic_framework/ # GPT semantic explanation framework
│   │       ├── train_all_models.py # Train all model variants
│   │       ├── gpt_semantic_explain.py  # GPT semantic explanation
│   │       └── ...
│   │
│   ├── chatgpt/                    # ChatGPT feature labeling
│   │   ├── gpt_feature_label.ipynb # GPT feature labeling main program
│   │   ├── gpt_fine_tune.ipynb     # GPT fine-tuning
│   │   └── gpt_training_dataset.py # Training dataset preparation
│   │
│   ├── deepseek/                   # DeepSeek feature labeling
│   │   ├── deepseek_feature_label.ipynb
│   │   └── deepseek_feature_label.py
│   │
│   ├── non-handcoding/             # Non-manual feature extraction
│   │   └── non_hand_coding_features.ipynb
│   │
│   └── jason_code/                 # Other analysis code
│       └── non_hand_code_2.ipynb
│
├── twitter_bertopic/               # Twitter BERTopic analysis (standalone module)
│   └── twitter_bertopic/
│       └── code/                   # BERTopic analysis code
│
├── requirements.txt                # Python dependencies
├── .gitignore                      # Git ignore configuration
└── README.md                       # This document
```

## 🚀 Quick Start

### 1. Environment Setup

```bash
# Clone the repository
git clone https://github.com/BLYE23/Ecig_Twitter_Analysis.git
cd Ecig_Twitter_Analysis

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

**Note:** PyTorch needs to be installed separately according to your CUDA version. Please visit [PyTorch official website](https://pytorch.org/get-started/locally/) for installation commands suitable for your system.

For example, for CUDA 12.1:
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 2. Configure API Keys

This project uses OpenAI and DeepSeek APIs for feature labeling. You need to configure the following environment variables:

```bash
# Linux/Mac
export OPENAI_API_KEY="your-openai-api-key"
export DEEPSEEK_API_KEY="your-deepseek-api-key"

# Windows
set OPENAI_API_KEY=your-openai-api-key
set DEEPSEEK_API_KEY=your-deepseek-api-key
```

Or set them directly in the code (not recommended for production environments).

### 3. Prepare Data

**Since data is not publicly available, this repository does not include any data files.** You need to prepare your own data and organize it according to the following structure:

```
data/
├── final_data/
│   └── final_data_neg.xlsx         # Main data file
├── hand-coding/
│   └── hand_code_500_final.xlsx    # Manual annotation data
├── finetune_data/
│   ├── vaping_addiction_finetune.xlsx
│   └── vaping_addiction_finetune.jsonl
└── csv_file/
    └── twitter_data_1.csv          # Twitter raw data
```

**Example fields in data files:**
- `tweet_id`: Tweet ID
- `tweet_text`: Tweet text content
- `created_at`: Creation time
- Other feature fields...

## 📊 Feature Modules

### 1. Twitter Data Downloader (`twitter_data_downloader.py`)
Uses Playwright automation tool to scrape tweet data from Twitter.

**Main Features:**
- Asynchronous batch tweet scraping
- Automatic error handling and retry
- Concurrent request limiting support

**Usage:**
```python
python code/twitter_data_downloader.py
```

### 2. BERTopic Topic Modeling (`code/bertopic/`)
Uses BERTopic for topic modeling and analysis.

**Main Features:**
- Text preprocessing and embedding
- Dynamic topic discovery
- Topic visualization
- OpenAI integration for topic labeling

**Usage:**
```bash
cd code/bertopic/code
python main.py
```

### 3. RoBERTa Model Training (`code/roberta/`)
Uses RoBERTa for text classification and interpretability analysis.

**Main Features:**
- Multi-variant RoBERTa model training (raw/clean/no_at)
- Integrated Gradients interpretability analysis
- GPT semantic framework integration

**Train models:**
```bash
cd code/roberta
python train_roberta_clean.py
```

**Generate explanations:**
```bash
cd code/roberta/gpt_semantic_framework
python train_all_models.py
python gpt_semantic_explain.py
```

### 4. GPT/DeepSeek Feature Labeling (`code/chatgpt/`, `code/deepseek/`)
Uses large language models for automatic feature labeling.

**Labeled features include:**
- `vaping_addiction`: Vaping addiction
- `story_telling`: Storytelling
- `chemical_toxicity`: Chemical toxicity
- `call_to_action`: Call to action
- `interactive_words`: Interactive words
- `research_report`: Research report

**Usage:**
Open the corresponding `.ipynb` files in Jupyter Notebook and run.

### 5. Data Processing (`data_process.ipynb`)
Data cleaning, feature engineering, and preprocessing.

## 🔧 Configuration

### API Key Configuration
API keys in the code have been replaced with placeholders `sk-xxxx-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx`.

You need to configure your own API keys in:
1. Set environment variables (recommended)
2. Modify API keys in the code (for testing only)

### Data Path Configuration
Data paths in the code have been unified to relative path format (e.g., `data/...`).

If your data files are located elsewhere, please modify the corresponding paths in the code.

## 📝 Dependencies

Main dependencies:
- **PyTorch**: Deep learning framework
- **Transformers**: Hugging Face transformers library
- **BERTopic**: Topic modeling
- **OpenAI**: GPT API
- **Playwright**: Web automation
- **Pandas, NumPy**: Data processing
- **Scikit-learn**: Machine learning toolkit

For complete dependency list, please check `requirements.txt`.

## 📄 Citation

If you use this project's code in your research, please cite:

```bibtex
@misc{ecig_twitter_analysis,
  author = {BLYE23},
  title = {E-cigarette Twitter Analysis},
  year = {2024},
  publisher = {GitHub},
  url = {https://github.com/BLYE23/Ecig_Twitter_Analysis}
}
```

## 🤝 Contributing

Issues and Pull Requests are welcome!

## 📧 Contact

For questions, please contact via GitHub Issues.

## ⚖️ Disclaimer

This project is for academic research purposes only. When using this code, please comply with Twitter's Terms of Service and data privacy regulations.

---

**Reminder: This repository does NOT contain any data files. Data is not publicly available.**

