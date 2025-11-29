# BERTopic for E-cigarette Tweet Analysis

A BERTopic toolkit specifically designed for topic modeling analysis of e-cigarette-related tweets. This project is specially optimized for discovering topics in negative tweets and integrates GPT-4 for generating high-quality topic descriptions.

## 🎯 Key Features

- **🔍 E-cigarette Tweet Specialization**: Parameter configuration optimized specifically for e-cigarette-related negative tweets
- **⚡ Smart Grid Search**: Automatically find optimal model parameters using a comprehensive scoring system
- **🤖 GPT Integration**: Use GPT-4 to generate semantically rich topic descriptions
- **📊 Complete Analysis Pipeline**: One-stop solution from data preprocessing to result visualization
- **🎨 Rich Visualization**: Generate various charts to help understand topic structure

## 📁 Project Structure

```
bertopic/
├── code/
│   ├── __init__.py                 # Package initialization
│   ├── main.py                     # Main program entry
│   ├── model.py                    # BERTopic model training
│   ├── grid_search.py              # Grid search optimization
│   ├── integrated_analysis.py      # Complete analysis pipeline
│   ├── preprocessing.py            # Twitter text preprocessing
│   ├── embeddings.py               # Embedding models
│   ├── utils.py                    # Utility functions
│   ├── topic_analysis.py           # Topic analysis tools
│   ├── apply_topics.py             # Topic application tools
│   ├── run_integrated.py           # Quick run script
│   ├── run_analysis.py             # Analysis run script
│   └── requirements.txt            # Dependency list
├── output_neg_tweet/               # Negative tweet output
├── output_all_tweet/               # All tweet output
└── README.md                       # This document
```

## 🚀 Quick Start

### 1. Environment Setup

```bash
# Create virtual environment
python -m venv bertopic_env
source bertopic_env/bin/activate  # Linux/Mac
# or bertopic_env\Scripts\activate  # Windows

# Install dependencies
cd code
pip install -r requirements.txt
```

### 2. Data Preparation

Save your e-cigarette tweet data as Excel or CSV format, ensuring it contains a text column.

### 3. Run Complete Analysis

```bash
# Edit file path in run_integrated.py
python run_integrated.py
```

This will execute the complete analysis workflow: Grid Search → Best Model Selection → GPT Description Generation → Data Annotation → Result Output

## 🔧 Detailed Usage

### Grid Search Mode

Find the best parameter combination for your data:

```bash
python grid_search.py --input_file your_data.xlsx --max_combinations 30
```

**Parameter Description**:
- `--input_file`: Input data file path
- `--output_dir`: Output directory (default: grid_search_results)
- `--max_combinations`: Maximum parameter combinations (default: 30)
- `--min_coherence`: Minimum coherence threshold (default: 0.4)
- `--device`: Device selection (cuda/cpu, auto-detect by default)

### Single Model Training

Train a single model directly:

```bash
python main.py --input_file your_data.xlsx --num_topics 15 --min_cluster_size 30
```

**Key Parameters**:
- `--num_topics`: Number of topics (default: 15)
- `--min_cluster_size`: Minimum cluster size (default: 30)
- `--n_neighbors`: UMAP neighbors (default: 12)
- `--no_gpt`: Disable GPT description generation

## 📊 E-cigarette Tweet Optimization

This project has been specifically optimized for e-cigarette negative tweets with the following enhancements:

### 🎯 Scoring System
- **Composite Score Weights**:
  - Coherence score: 50%
  - Topic count rationality: 20%
  - Classification coverage: 30%

### 📈 Topic Count Optimization
- **Most ideal**: 3-8 topics (typical range for e-cigarette negative tweets)
- **Sub-ideal**: 2 or 9 topics
- **Acceptable**: 1 or 10-12 topics

### 📉 Classification Coverage Standards
- Excellent: < 5% unclassified
- Good: 5-10% unclassified
- Fair: 10-15% unclassified
- Poor: > 15% unclassified

## 🤖 GPT Integration

### Smart Description Generation
- Automatically generate semantically rich descriptions for each topic
- Based on keywords and representative documents
- Support custom prompt templates

### Optimized Usage Strategy
- Skip GPT calls during grid search (save costs)
- Generate descriptions only for the best model
- Support adding descriptions to existing models later

## 📈 Output Results

### Grid Search Output
```
🎯 New best model found!
   Composite Score: 0.756
   Coherence: 0.680
   Topics: 5 (optimal: 3-8)
   Unclassified: 234/15000 (1.6%)

🏆 TOP 5 MODELS BY COMPOSITE SCORE:
   1. Score: 0.756, Coherence: 0.680, Topics: 5 ✅, Unclassified: 1.6% ✅
   2. Score: 0.723, Coherence: 0.720, Topics: 12 ⚠️, Unclassified: 8.5% ✅
```

### Generated Files
- `grid_search_results.csv`: All model results
- `best_model/`: Best model files
- `visualizations/`: Topic visualization charts
- `labeled_data/`: Annotated data
- `topic_samples/`: Samples for each topic
- `analysis_summary.txt`: Analysis summary report

## 📊 Visualization Features

Automatically generate various charts:
- Topic distribution plot
- Topic keyword bar charts
- Document-topic relationship plot
- Topic similarity heatmap

## ⚙️ Custom Configuration

### Modify Scoring Weights
Edit the `calculate_model_score` function in `grid_search.py`:

```python
weights = {
    'coherence': 0.5,      # Coherence weight
    'topic_count': 0.2,    # Topic count weight
    'unclassified': 0.3    # Classification coverage weight
}
```

### Adjust Topic Count Range
Modify topic count scoring criteria to fit your data characteristics.

### Custom Preprocessing
Edit the `TwitterPreprocessor` class in `preprocessing.py` to adjust text cleaning rules.

## 🔍 FAQ

### Q: How to choose appropriate parameters?
A: Use the grid search feature, which automatically tests multiple parameter combinations and selects the best one.

### Q: What if GPT description generation fails?
A: Check network connection and API key, or use `--no_gpt` parameter to skip GPT functionality.

### Q: How to handle insufficient memory?
A: Reduce the `max_combinations` parameter, or use CPU mode (`--device cpu`).

### Q: How to process data in different languages?
A: Modify the stopword list and language settings in `preprocessing.py`.

## 📋 System Requirements

- Python 3.8+
- CUDA (optional, for GPU acceleration)
- 8GB+ RAM (16GB recommended)
- Network connection (for GPT functionality)

## 🔗 Dependencies

Main dependencies:
- `bertopic>=0.15.0`: Topic modeling core
- `transformers>=4.0.0`: Pre-trained models
- `umap-learn>=0.5.0`: Dimensionality reduction
- `hdbscan>=0.8.0`: Clustering algorithm
- `openai>=1.0.0`: GPT integration
- `pandas>=1.3.0`: Data processing
- `plotly>=5.0.0`: Visualization

For complete dependency list, please see `requirements.txt`.

## 📄 License

This project is for academic research use only.

## 🤝 Contributing

Issues and Pull Requests are welcome to improve this project.

## 📞 Support

If you have questions, please contact via:
- Create a GitHub Issue
- Email the project maintainer

---

**🎯 Optimized for E-cigarette Tweet Analysis | 🤖 Integrated GPT-4 Smart Descriptions | 📊 Complete Analysis Workflow**
