"""
BERTopic model training and evaluation.
"""
import logging
from typing import List, Dict, Tuple
import numpy as np
from umap import UMAP
from hdbscan import HDBSCAN
from bertopic import BERTopic
from sklearn.feature_extraction.text import CountVectorizer
from gensim.corpora import Dictionary
from gensim.models.coherencemodel import CoherenceModel

from embeddings import TwitterEmbeddingModel
from preprocessing import STOP_WORDS

# Configure logging
logger = logging.getLogger(__name__)

def train_bertopic_model(
    data: List[str], 
    tokenized_data: List[List[str]],
    n_neighbors: int = 12,
    min_dist: float = 0.1,
    n_components: int = 12,
    min_cluster_size: int = 30,
    min_samples: int = 1,
    num_topics: int = 15,
    embedding_model_name: str = 'cardiffnlp/twitter-roberta-base',
    device: str = None,
    min_coherence: float = 0.4,
    use_gpt_representation: bool = True
) -> Tuple[BERTopic, float, Dict]:
    """Train a BERTopic model with the given parameters.
    
    Args:
        data: Preprocessed text data
        tokenized_data: Tokenized text data
        n_neighbors: UMAP n_neighbors parameter
        min_dist: UMAP min_dist parameter
        n_components: UMAP n_components parameter
        min_cluster_size: HDBSCAN min_cluster_size parameter
        min_samples: HDBSCAN min_samples parameter
        num_topics: Number of topics
        embedding_model_name: Name of pretrained embedding model
        device: Device to use for embeddings
        min_coherence: Minimum coherence score to consider a good model
        use_gpt_representation: Whether to use GPT for representation
        
    Returns:
        Tuple containing the trained model, coherence score, and model info
    """
    # Initialize embedding model
    embedding_model = TwitterEmbeddingModel(model_name=embedding_model_name, device=device)
    
    # Define UMAP model
    umap_model = UMAP(
        n_neighbors=n_neighbors,
        n_components=n_components,
        min_dist=min_dist,
        metric='cosine',
        random_state=42,
        init='random'
    )

    # Define HDBSCAN model
    hdbscan_model = HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        allow_single_cluster=True,
        gen_min_span_tree=True,
        prediction_data=True,
        metric='euclidean'
    )

    # Define vectorizer model
    vectorizer_model = CountVectorizer(
        max_df=0.99,
        min_df=1,
        ngram_range=(1, 2),
        stop_words=STOP_WORDS,
        lowercase=True,
        token_pattern='[a-zA-Z0-9]{3,}'
    )

    # Create ChatGPT representation model
    representation_model = None
    if use_gpt_representation:
        logger.info("GPT representation will be added after training to optimize nr_docs parameter")
    else:
        logger.info("Skipping GPT representation model (use_gpt_representation=False)")

    # Initialize BERTopic model
    topic_model = BERTopic(
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        embedding_model=embedding_model_name,
        vectorizer_model=vectorizer_model,
        representation_model=None,  # 先不使用GPT，训练后再添加
        nr_topics=num_topics,
        top_n_words=10,
        language='english',
        calculate_probabilities=True,
        verbose=True
    )
    
    # Use self-defined TwitterEmbeddingModel to compute embeddings
    logger.info(f"Computing embeddings using {embedding_model_name}")
    embeddings = embedding_model(data)
    topics, probs = topic_model.fit_transform(data, embeddings=embeddings)
    
    # Add GPT representation after training if requested
    if use_gpt_representation:
        logger.info("Adding GPT representation with optimized nr_docs...")
        topic_model = add_gpt_representation_to_model(topic_model, data)
    
    # Build dictionary and prepare topics
    dictionary = Dictionary(tokenized_data)
    
    topics_words = topic_model.get_topics()
    top_n_words = [
        [word for word, _ in topic[:10]] for topic in topics_words.values()
    ]
    
    # Calculate coherence
    logger.info("Calculating coherence score")
    if len(top_n_words) < 2:  # 或检查是否为空
        logger.warning("Too few topics to calculate coherence")
        coherence_cv = 0.0
    else:
        try:
            coherence_model_cv = CoherenceModel(
                topics=top_n_words,
                texts=tokenized_data,
                dictionary=dictionary,
                coherence='c_v'
            )
            coherence_cv = coherence_model_cv.get_coherence()
        except Exception as e:
            logger.warning(f"Error calculating coherence: {e}")
            coherence_cv = 0.0
    
    topic_info = topic_model.get_topic_info()
    num_topics_actual = len(topic_info[topic_info["Topic"] != -1])
    unclassified_count = (
        topic_info[topic_info["Topic"] == -1]["Count"].values[0]
        if -1 in topic_info["Topic"].values else 0
    )
    
    # 计算主题分布平衡性
    def calculate_topic_balance(topic_info):
        """计算主题分布的平衡性分数"""
        # 排除未分类主题
        valid_topics = topic_info[topic_info["Topic"] != -1]
        if len(valid_topics) <= 1:
            return 0.0
        
        topic_counts = valid_topics["Count"].values
        total_classified = topic_counts.sum()
        
        if total_classified == 0:
            return 0.0
        
        # 计算每个主题的比例
        proportions = topic_counts / total_classified
        
        # 使用基尼系数的反值来衡量平衡性
        # 基尼系数越小，分布越均匀
        n = len(proportions)
        sorted_props = np.sort(proportions)
        
        # 计算基尼系数
        gini = 0.0
        for i in range(n):
            gini += (2 * (i + 1) - n - 1) * sorted_props[i]
        gini = gini / (n * np.sum(sorted_props))
        
        # 转换为平衡性分数（0-1，越高越平衡）
        balance_score = 1 - abs(gini)
        
        # 额外惩罚极度不平衡的情况
        max_proportion = np.max(proportions)
        if max_proportion > 0.8:  # 如果某个主题占比超过80%
            balance_score *= 0.3
        elif max_proportion > 0.6:  # 如果某个主题占比超过60%
            balance_score *= 0.6
        elif max_proportion > 0.4:  # 如果某个主题占比超过40%
            balance_score *= 0.8
        
        return max(0.0, min(1.0, balance_score))
    
    topic_balance = calculate_topic_balance(topic_info)
    
    model_info = {
        "nr_topics": int(num_topics_actual),
        "n_neighbors": int(n_neighbors),
        "min_dist": float(min_dist),
        "min_cluster_size": int(min_cluster_size),
        "min_samples": int(min_samples),
        "coherence_score": float(coherence_cv),
        "unclassified_count": int(unclassified_count),
        "n_components": int(n_components),
        "topic_balance": float(topic_balance),
        "num_topics": int(num_topics)  # 添加这个键以确保完整性
    }
    
    logger.info(f"Model performance: Coherence={coherence_cv:.4f}, Topics={num_topics_actual}, Unclassified={unclassified_count}")
    
    return topic_model, coherence_cv, model_info 


def add_gpt_representation_to_model(topic_model: BERTopic, data: List[str]) -> BERTopic:
    """
    为已训练的BERTopic模型添加GPT表示模型来生成主题描述。
    
    Args:
        topic_model: 已训练的BERTopic模型
        data: 原始文本数据
        
    Returns:
        更新后的BERTopic模型（包含GPT生成的主题描述）
    """
    logger.info("Adding GPT representation to existing model")
    
    try:
        from bertopic.representation import OpenAI
        
        # 获取主题信息并计算合适的nr_docs
        topic_info = topic_model.get_topic_info()
        # 排除未分类主题（Topic -1）
        valid_topics = topic_info[topic_info["Topic"] != -1]
        
        if len(valid_topics) > 0:
            # 使用500作为每个主题的文档数量上限，让每个主题都能充分利用数据
            optimal_nr_docs = 500
            logger.info(f"Topic sizes range: {int(valid_topics['Count'].min())} - {int(valid_topics['Count'].max())}")
            logger.info(f"Using nr_docs={optimal_nr_docs} for GPT representation (each topic will use up to {optimal_nr_docs} documents)")
        else:
            optimal_nr_docs = 500
            logger.warning("No valid topics found, using default nr_docs=500")
        
        # 设置OpenAI API密钥
        import os
        os.environ["OPENAI_API_KEY"] = 'sk-xxxx-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx'
        
        # 创建OpenAI客户端
        from openai import OpenAI as OpenAIClient
        client = OpenAIClient()
        
        # 创建GPT表示模型
        representation_model = OpenAI(
            client=client,
            model="gpt-4o-2024-08-06",
            chat=True,
            prompt="I have a topic described by the following keywords: [KEYWORDS]. Based on these keywords and representative documents: [DOCUMENTS], provide a concise and descriptive topic name that captures the main theme: ",
            nr_docs=optimal_nr_docs,  # 动态调整文档数量
            delay_in_seconds=3
        )
        
        # 为模型更新表示
        logger.info("Updating topic representations with GPT...")
        topic_model.update_topics(
            docs=data,
            representation_model=representation_model
        )
        
        logger.info("GPT representation added successfully")
        return topic_model
        
    except Exception as e:
        logger.error(f"Failed to add GPT representation: {e}")
        logger.warning("Continuing with original model")
        return topic_model 