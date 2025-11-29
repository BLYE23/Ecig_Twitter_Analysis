"""
Topic analysis utilities for BERTopic models.
"""
import os
import logging
import pandas as pd
import numpy as np
from typing import Dict, List

# Configure logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.WARNING)  # 设置此模块的日志级别为WARNING

def apply_topic_labels(data_path: str, topic_model, model_name: str, output_dir: str):
    """
    Apply topic labels to the original dataset.
    
    Args:
        data_path: Path to the original data file
        topic_model: Trained BERTopic model
        model_name: Name of the model for output file naming
        output_dir: Directory to save labeled data
    
    Returns:
        Path to the labeled data file
    """
    logger.warning(f"Loading original data from {data_path}")
    
    # Load original data
    df = pd.read_excel(data_path)
    
    # 打印列名以便调试
    logger.info(f"Columns in dataset: {df.columns.tolist()}")
    
    # 检查'tweet_text'列是否存在
    if 'tweet_text' not in df.columns:
        logger.error(f"Dataset must contain a 'tweet_text' column. Available columns: {', '.join(df.columns)}")
        return None
    
    # 使用与训练时完全相同的预处理流程
    logger.warning("Preprocessing tweets with full pipeline")
    from preprocessing import clean_tweet, tokenize_tweet, lemmatize_tokens
    import spacy
    
    # 加载spaCy模型（与训练时相同）
    try:
        nlp = spacy.load('en_core_web_sm', disable=['parser', 'ner'])
    except OSError:
        logger.warning("Downloading spaCy model 'en_core_web_sm'")
        import subprocess
        subprocess.run(["python", "-m", "spacy", "download", "en_core_web_sm"])
        nlp = spacy.load('en_core_web_sm', disable=['parser', 'ner'])
    
    # 使用与训练模型完全相同的预处理方法
    tweets = df['tweet_text'].astype(str)
    
    # 步骤1：清理
    cleaned_tweets = tweets.apply(clean_tweet)
    
    # 步骤2：分词
    tokenized_tweets = cleaned_tweets.apply(tokenize_tweet)
    
    # 步骤3：词形还原
    lemmatized_tweets = tokenized_tweets.apply(lambda x: lemmatize_tokens(x, nlp))
    
    # 步骤4：重新组合成文本（与训练时相同）
    cleaned_texts = lemmatized_tweets.apply(lambda tokens: ' '.join(tokens)).tolist()
    
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    # Apply model to get topic assignments
    logger.warning("Assigning topics to documents")
    topics, _ = topic_model.transform(cleaned_texts)
    
    # Create new dataframe with topics
    df['topic'] = topics
    
    # Add topic names
    topic_info = topic_model.get_topic_info()
    topic_names = {row['Topic']: row['Name'] for _, row in topic_info.iterrows()}
    df['topic_name'] = df['topic'].map(topic_names)
    
    # Save labeled data
    output_path = os.path.join(output_dir, f"{model_name}_labeled_data.xlsx")
    df.to_excel(output_path, index=False)
    logger.warning(f"Labeled data saved to {output_path}")
    
    return output_path

def sample_topic_tweets(labeled_data_path: str, n_samples: int = 200, output_dir: str = None):
    """
    Sample tweets from each topic for detailed analysis.
    
    Args:
        labeled_data_path: Path to the data with topic labels
        n_samples: Number of tweets to sample from each topic
        output_dir: Directory to save samples
    
    Returns:
        Path to the samples file
    """
    logger.warning(f"Loading labeled data from {labeled_data_path}")
    
    # Load labeled data
    df = pd.read_excel(labeled_data_path)
    
    # Check required columns
    if 'topic' not in df.columns:
        logger.error("Dataset must contain a 'topic' column")
        return None
    
    # Check for tweet text column
    if 'tweet_text' in df.columns:
        text_column = 'tweet_text'
    else:
        logger.error("Dataset must contain 'tweet_text' column")
        return None
    
    # Check if tweet_id_str column exists
    if 'tweet_id_str' not in df.columns:
        logger.warning("tweet_id_str column not found, will not include in output")
    
    # Group by topic
    topic_groups = df.groupby('topic')
    
    # Sample from each topic
    samples = []
    for topic, group in topic_groups:
        # If group has fewer than n_samples, take all of them
        n = min(n_samples, len(group))
        topic_samples = group.sample(n=n, random_state=42)
        samples.append(topic_samples)
    
    # Combine samples
    sample_df = pd.concat(samples)
    
    # Only keep essential columns
    keep_columns = ['topic', 'topic_name', 'tweet_text']
    if 'tweet_id_str' in sample_df.columns:
        keep_columns.insert(0, 'tweet_id_str')
    
    # Filter to keep only selected columns
    sample_df = sample_df[keep_columns]
    
    # Save samples
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, f"topic_samples_{n_samples}_per_topic.xlsx")
        sample_df.to_excel(output_path, index=False)
        logger.warning(f"Topic samples saved to {output_path}")
        return output_path
    
    return sample_df 