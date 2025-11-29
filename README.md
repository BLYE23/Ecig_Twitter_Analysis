# E-cigarette Twitter Analysis

本项目是关于电子烟相关的Twitter数据分析，使用了多种自然语言处理和机器学习技术进行主题建模、特征标注和情感分析。

## ⚠️ 重要说明

**本仓库仅包含代码文件，不包含任何数据文件。数据不可公开。**

如果您想运行这些代码，需要准备自己的Twitter数据集，并按照以下结构组织数据文件。

## 📋 项目结构

```
ecig/
├── code/                           # 主要代码目录
│   ├── twitter_data_downloader.py  # Twitter数据下载器
│   ├── data_process.ipynb          # 数据处理脚本
│   │
│   ├── bertopic/                   # BERTopic主题建模
│   │   └── code/                   # BERTopic核心代码
│   │       ├── main.py             # 主程序入口
│   │       ├── model.py            # 模型定义
│   │       ├── preprocessing.py    # 数据预处理
│   │       ├── embeddings.py       # 文本嵌入
│   │       ├── topic_analysis.py   # 主题分析
│   │       └── ...
│   │
│   ├── roberta/                    # RoBERTa模型训练和解释
│   │   ├── train_roberta_raw.py    # 训练原始数据模型
│   │   ├── train_roberta_clean.py  # 训练清洗数据模型
│   │   ├── train_roberta_no_at.py  # 训练去除@符号的模型
│   │   ├── batch_explain.py        # 批量解释预测结果
│   │   └── gpt_semantic_framework/ # GPT语义解释框架
│   │       ├── train_all_models.py # 训练所有模型变体
│   │       ├── gpt_semantic_explain.py  # GPT语义解释
│   │       └── ...
│   │
│   ├── chatgpt/                    # ChatGPT特征标注
│   │   ├── gpt_feature_label.ipynb # GPT特征标注主程序
│   │   ├── gpt_fine_tune.ipynb     # GPT微调
│   │   └── gpt_training_dataset.py # 训练数据集准备
│   │
│   ├── deepseek/                   # DeepSeek特征标注
│   │   ├── deepseek_feature_label.ipynb
│   │   └── deepseek_feature_label.py
│   │
│   ├── non-handcoding/             # 非人工标注特征提取
│   │   └── non_hand_coding_features.ipynb
│   │
│   └── jason_code/                 # 其他分析代码
│       └── non_hand_code_2.ipynb
│
├── twitter_bertopic/               # Twitter BERTopic分析（独立模块）
│   └── twitter_bertopic/
│       └── code/                   # BERTopic分析代码
│
├── requirements.txt                # Python依赖包
├── .gitignore                      # Git忽略文件配置
└── README.md                       # 本文档
```

## 🚀 快速开始

### 1. 环境配置

```bash
# 克隆仓库
git clone https://github.com/BLYE23/Ecig_Twitter_Analysis.git
cd Ecig_Twitter_Analysis

# 创建虚拟环境（推荐）
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 安装依赖
pip install -r requirements.txt
```

**注意：** PyTorch需要根据您的CUDA版本单独安装，请访问 [PyTorch官网](https://pytorch.org/get-started/locally/) 获取适合您系统的安装命令。

例如，对于CUDA 12.1：
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 2. 配置API密钥

本项目使用OpenAI和DeepSeek API进行特征标注。您需要配置以下环境变量：

```bash
# Linux/Mac
export OPENAI_API_KEY="your-openai-api-key"
export DEEPSEEK_API_KEY="your-deepseek-api-key"

# Windows
set OPENAI_API_KEY=your-openai-api-key
set DEEPSEEK_API_KEY=your-deepseek-api-key
```

或者在代码中直接设置（不推荐用于生产环境）。

### 3. 准备数据

**由于数据不可公开，本仓库不包含任何数据文件。** 您需要准备自己的数据，并按以下结构组织：

```
data/
├── final_data/
│   └── final_data_neg.xlsx         # 主数据文件
├── hand-coding/
│   └── hand_code_500_final.xlsx    # 人工标注数据
├── finetune_data/
│   ├── vaping_addiction_finetune.xlsx
│   └── vaping_addiction_finetune.jsonl
└── csv_file/
    └── twitter_data_1.csv          # Twitter原始数据
```

**数据文件应包含的字段示例：**
- `tweet_id`: 推文ID
- `tweet_text`: 推文文本内容
- `created_at`: 创建时间
- 其他特征字段...

## 📊 功能模块

### 1. Twitter数据下载器 (`twitter_data_downloader.py`)
使用Playwright自动化工具从Twitter爬取推文数据。

**主要功能：**
- 异步批量爬取推文
- 自动错误处理和重试
- 支持并发请求限制

**使用方法：**
```python
python code/twitter_data_downloader.py
```

### 2. BERTopic主题建模 (`code/bertopic/`)
使用BERTopic进行主题建模和分析。

**主要功能：**
- 文本预处理和嵌入
- 动态主题发现
- 主题可视化
- 集成OpenAI进行主题标注

**使用方法：**
```bash
cd code/bertopic/code
python main.py
```

### 3. RoBERTa模型训练 (`code/roberta/`)
使用RoBERTa进行文本分类和可解释性分析。

**主要功能：**
- 多变体RoBERTa模型训练（原始/清洗/去@）
- Integrated Gradients可解释性分析
- GPT语义框架集成

**训练模型：**
```bash
cd code/roberta
python train_roberta_clean.py
```

**生成解释：**
```bash
cd code/roberta/gpt_semantic_framework
python train_all_models.py
python gpt_semantic_explain.py
```

### 4. GPT/DeepSeek特征标注 (`code/chatgpt/`, `code/deepseek/`)
使用大语言模型进行自动特征标注。

**标注特征包括：**
- `vaping_addiction`: 电子烟成瘾
- `story_telling`: 故事叙述
- `chemical_toxicity`: 化学毒性
- `call_to_action`: 行动号召
- `interactive_words`: 互动词汇
- `research_report`: 研究报告

**使用方法：**
在Jupyter Notebook中打开对应的`.ipynb`文件运行。

### 5. 数据处理 (`data_process.ipynb`)
数据清洗、特征工程和预处理。

## 🔧 配置说明

### API密钥配置
代码中的API密钥已替换为占位符 `sk-xxxx-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx`。

您需要在以下位置配置您自己的API密钥：
1. 设置环境变量（推荐）
2. 在代码中修改API密钥（仅用于测试）

### 数据路径配置
代码中的数据路径已统一为相对路径格式（如 `data/...`）。

如果您的数据文件位置不同，请在代码中修改相应的路径。

## 📝 依赖包说明

主要依赖：
- **PyTorch**: 深度学习框架
- **Transformers**: Hugging Face transformers库
- **BERTopic**: 主题建模
- **OpenAI**: GPT API
- **Playwright**: 网页自动化
- **Pandas, NumPy**: 数据处理
- **Scikit-learn**: 机器学习工具

完整依赖列表请查看 `requirements.txt`。

## 📄 引用

如果您在研究中使用了本项目的代码，请引用：

```bibtex
@misc{ecig_twitter_analysis,
  author = {BLYE23},
  title = {E-cigarette Twitter Analysis},
  year = {2024},
  publisher = {GitHub},
  url = {https://github.com/BLYE23/Ecig_Twitter_Analysis}
}
```

## 🤝 贡献

欢迎提交Issue和Pull Request！

## 📧 联系方式

如有问题，请通过GitHub Issues联系。

## ⚖️ 免责声明

本项目仅用于学术研究目的。使用本代码时请遵守Twitter的使用条款和数据隐私法规。

---

**再次提醒：本仓库不包含任何数据文件，数据不可公开。**

