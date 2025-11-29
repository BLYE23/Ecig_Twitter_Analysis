# BERTopic for E-cigarette Tweet Analysis

一个专门针对电子烟相关推文进行主题建模分析的BERTopic工具包。本项目特别优化了负面推文的主题发现，并集成了GPT-4用于生成高质量的主题描述。

## 🎯 项目特色

- **🔍 电子烟推文特化**：专门针对电子烟相关负面推文优化的参数配置
- **⚡ 智能网格搜索**：自动寻找最佳模型参数，采用综合评分系统
- **🤖 GPT集成**：使用GPT-4生成语义丰富的主题描述
- **📊 完整分析管道**：从数据预处理到结果可视化的一站式解决方案
- **🎨 丰富可视化**：生成多种图表帮助理解主题结构

## 📁 项目结构

```
bertopic/
├── code/
│   ├── __init__.py                 # 包初始化
│   ├── main.py                     # 主程序入口
│   ├── model.py                    # BERTopic模型训练
│   ├── grid_search.py              # 网格搜索优化
│   ├── integrated_analysis.py     # 完整分析管道
│   ├── preprocessing.py            # Twitter文本预处理
│   ├── embeddings.py              # 嵌入模型
│   ├── utils.py                    # 工具函数
│   ├── topic_analysis.py          # 主题分析工具
│   ├── apply_topics.py            # 主题应用工具
│   ├── add_gpt_to_existing_model.py # GPT描述添加工具
│   ├── run_integrated.py          # 快速运行脚本
│   ├── run_analysis.py            # 分析运行脚本
│   └── requirements.txt           # 依赖列表
├── output_neg_tweet/              # 负面推文输出
├── output_all_tweet/              # 全部推文输出
└── README.md                      # 本文档
```

## 🚀 快速开始

### 1. 环境设置

```bash
# 创建虚拟环境
python -m venv bertopic_env
source bertopic_env/bin/activate  # Linux/Mac
# 或 bertopic_env\Scripts\activate  # Windows

# 安装依赖
cd code
pip install -r requirements.txt
```

### 2. 数据准备

将您的电子烟推文数据保存为Excel或CSV格式，确保包含文本列。

### 3. 运行完整分析

```bash
# 编辑 run_integrated.py 中的文件路径
python run_integrated.py
```

这将执行完整的分析流程：网格搜索 → 最佳模型选择 → GPT描述生成 → 数据标注 → 结果输出

## 🔧 详细使用说明

### 网格搜索模式

找到最适合您数据的参数组合：

```bash
python grid_search.py --input_file your_data.xlsx --max_combinations 30
```

**参数说明**：
- `--input_file`: 输入数据文件路径
- `--output_dir`: 输出目录（默认：grid_search_results）
- `--max_combinations`: 最大参数组合数（默认：30）
- `--min_coherence`: 最小一致性阈值（默认：0.4）
- `--device`: 设备选择（cuda/cpu，默认自动检测）

### 单次模型训练

直接训练单个模型：

```bash
python main.py --input_file your_data.xlsx --num_topics 15 --min_cluster_size 30
```

**关键参数**：
- `--num_topics`: 主题数量（默认：15）
- `--min_cluster_size`: 最小聚类大小（默认：30）
- `--n_neighbors`: UMAP邻居数（默认：12）
- `--no_gpt`: 禁用GPT描述生成

### 为已有模型添加GPT描述

```bash
python add_gpt_to_existing_model.py --model_path path/to/model.pkl --data_path your_data.xlsx
```

## 📊 电子烟推文优化配置

本项目专门针对电子烟负面推文进行了以下优化：

### 🎯 评分系统
- **综合评分权重**：
  - 一致性分数：50%
  - 主题数量合理性：20%
  - 分类覆盖率：30%

### 📈 主题数量优化
- **最理想**：3-8个主题（电子烟负面推文的典型主题范围）
- **次理想**：2个或9个主题
- **可接受**：1个或10-12个主题

### 📉 分类覆盖率标准
- 优秀：< 5% 未分类
- 良好：5-10% 未分类
- 一般：10-15% 未分类
- 较差：> 15% 未分类

## 🤖 GPT集成功能

### 智能描述生成
- 自动为每个主题生成语义丰富的描述
- 基于关键词和代表性文档
- 支持自定义prompt模板

### 优化使用策略
- 网格搜索时跳过GPT调用（节省成本）
- 仅为最佳模型生成描述
- 支持后期为已有模型添加描述

## 📈 输出结果

### 网格搜索输出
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

### 生成文件
- `grid_search_results.csv`: 所有模型结果
- `best_model/`: 最佳模型文件
- `visualizations/`: 主题可视化图表
- `labeled_data/`: 标注后的数据
- `topic_samples/`: 每个主题的样本
- `analysis_summary.txt`: 分析总结报告

## 📊 可视化功能

自动生成多种图表：
- 主题分布图
- 主题关键词柱状图
- 文档-主题关系图
- 主题相似性热力图

## ⚙️ 自定义配置

### 修改评分权重
编辑 `grid_search.py` 中的 `calculate_model_score` 函数：

```python
weights = {
    'coherence': 0.5,      # 一致性权重
    'topic_count': 0.2,    # 主题数量权重
    'unclassified': 0.3    # 分类覆盖率权重
}
```

### 调整主题数量范围
修改主题数量评分标准以适应您的数据特点。

### 自定义预处理
编辑 `preprocessing.py` 中的 `TwitterPreprocessor` 类来调整文本清理规则。

## 🔍 常见问题

### Q: 如何选择合适的参数？
A: 使用网格搜索功能，它会自动测试多种参数组合并选择最佳的。

### Q: GPT描述生成失败怎么办？
A: 检查网络连接和API密钥，或使用 `--no_gpt` 参数跳过GPT功能。

### Q: 内存不足怎么处理？
A: 减少 `max_combinations` 参数，或使用CPU模式（`--device cpu`）。

### Q: 如何处理不同语言的数据？
A: 修改 `preprocessing.py` 中的停用词列表和语言设置。

## 📋 系统要求

- Python 3.8+
- CUDA（可选，用于GPU加速）
- 8GB+ RAM（推荐16GB）
- 网络连接（用于GPT功能）

## 🔗 依赖库

主要依赖：
- `bertopic>=0.15.0`: 主题建模核心
- `transformers>=4.0.0`: 预训练模型
- `umap-learn>=0.5.0`: 降维算法
- `hdbscan>=0.8.0`: 聚类算法
- `openai>=1.0.0`: GPT集成
- `pandas>=1.3.0`: 数据处理
- `plotly>=5.0.0`: 可视化

完整依赖列表请查看 `requirements.txt`。

## 📄 许可证

本项目仅供学术研究使用。

## 🤝 贡献

欢迎提交Issue和Pull Request来改进本项目。

## 📞 支持

如有问题，请通过以下方式联系：
- 创建GitHub Issue
- 发送邮件至项目维护者

---

**🎯 专为电子烟推文分析优化 | 🤖 集成GPT-4智能描述 | 📊 完整分析流程** 