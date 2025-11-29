"""
Apply existing BERTopic model to data for topic labeling and sampling.
"""
import os
import argparse
import pickle
import logging
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from topic_analysis import apply_topic_labels, sample_topic_tweets

# 提高日志级别以减少输出
logging.basicConfig(
    level=logging.WARNING,  # 从INFO改为WARNING
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# 降低其他模块的日志级别
logging.getLogger('bertopic').setLevel(logging.WARNING)
logging.getLogger('gensim').setLevel(logging.WARNING)
logging.getLogger('umap').setLevel(logging.WARNING)
logging.getLogger('hdbscan').setLevel(logging.WARNING)
logging.getLogger('nltk').setLevel(logging.ERROR)
logging.getLogger('transformers').setLevel(logging.ERROR)

def main(model_path, input_file, output_dir, n_samples=200):
    """
    Apply a pre-trained BERTopic model to data.
    
    Args:
        model_path: Path to the saved BERTopic model
        input_file: Path to the original data file
        output_dir: Directory to save outputs
        n_samples: Number of samples to extract per topic
    """
    # 只打印重要信息
    logger.warning(f"Loading model from {model_path}")
    with open(model_path, 'rb') as file:
        topic_model = pickle.load(file)
    
    # 设置BERTopic的verbose为False以减少输出
    if hasattr(topic_model, 'verbose'):
        topic_model.verbose = False
    
    # 提取模型名称
    model_name = os.path.basename(model_path).replace('.pkl', '')
    
    # 应用主题标签
    labeled_data_path = apply_topic_labels(
        data_path=input_file,
        topic_model=topic_model,
        model_name=model_name,
        output_dir=output_dir
    )
    
    # 抽样每个主题的推文
    if labeled_data_path:
        sample_path = sample_topic_tweets(
            labeled_data_path=labeled_data_path,
            n_samples=n_samples,
            output_dir=output_dir
        )
        logger.warning(f"Process completed. Topic samples saved to {sample_path}")
    else:
        logger.error("Failed to generate labeled data.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Apply existing BERTopic model to data")
    
    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to the saved BERTopic model")
    parser.add_argument("--input_file", type=str, required=True,
                        help="Path to the input data file")
    parser.add_argument("--output_dir", type=str, default="output",
                        help="Directory to save outputs")
    parser.add_argument("--n_samples", type=int, default=200,
                        help="Number of samples to extract per topic")
    
    args = parser.parse_args()
    main(args.model_path, args.input_file, args.output_dir, args.n_samples) 