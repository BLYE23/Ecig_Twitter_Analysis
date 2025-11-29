"""
Utility functions for BERTopic models.
"""
import os
import pickle
import logging
from typing import Dict
from bertopic import BERTopic

# Configure logging
logger = logging.getLogger(__name__)

def save_model(topic_model: BERTopic, coherence_cv: float, model_info: Dict, output_dir: str):
    """Save the trained model and its information.
    
    Args:
        topic_model: Trained BERTopic model
        coherence_cv: Coherence score
        model_info: Model information dictionary
        output_dir: Directory to save model
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Create a model filename
    model_filename = f"model_coherence_{coherence_cv:.2f}_unclassified_{model_info['unclassified_count']}_topics_{model_info['nr_topics']}.pkl"
    model_path = os.path.join(output_dir, model_filename)
    
    # Save model with special handling for unpicklable objects
    try:
        # 首先尝试直接保存
        with open(model_path, "wb") as file:
            pickle.dump(topic_model, file)
        logger.info(f"Model saved successfully to {model_path}")
    except Exception as e:
        logger.warning(f"Direct pickle failed: {e}")
        logger.info("Attempting to save model with representation_model removed...")
        
        # 备份原始的representation_model
        original_representation_model = topic_model.representation_model
        
        try:
            # 临时移除representation_model（通常是不可序列化的部分）
            topic_model.representation_model = None
            
            # 尝试保存
            with open(model_path, "wb") as file:
                pickle.dump(topic_model, file)
            
            logger.info(f"Model saved (without representation_model) to {model_path}")
            logger.info("Note: GPT representation model was not saved due to serialization issues")
            
        except Exception as e2:
            logger.error(f"Failed to save model even without representation_model: {e2}")
            # 保存基本信息而不是完整模型
            basic_model_info = {
                'topics': topic_model.get_topics(),
                'topic_info': topic_model.get_topic_info().to_dict(),
                'model_info': model_info,
                'error': f"Could not pickle model: {str(e2)}"
            }
            
            basic_model_path = model_path.replace('.pkl', '_basic_info.pkl')
            with open(basic_model_path, "wb") as file:
                pickle.dump(basic_model_info, file)
            
            logger.info(f"Saved basic model information to {basic_model_path}")
        
        finally:
            # 恢复原始的representation_model
            topic_model.representation_model = original_representation_model
        
    # Save model info
    info_path = os.path.join(output_dir, f"{model_filename.replace('.pkl', '_info.pkl')}")
    with open(info_path, "wb") as file:
        pickle.dump(model_info, file)
    
    logger.info(f"Model info saved to {info_path}")
    
    # Save topic info as CSV
    topic_info_path = os.path.join(output_dir, f"{model_filename.replace('.pkl', '_topics.csv')}")
    topic_model.get_topic_info().to_csv(topic_info_path, index=False)
    logger.info(f"Topic info saved to {topic_info_path}")


def load_model(model_path: str) -> BERTopic:
    """Load a saved BERTopic model.
    
    Args:
        model_path: Path to the model file
        
    Returns:
        BERTopic: Loaded model
    """
    with open(model_path, 'rb') as file:
        topic_model = pickle.dump(file)
    return topic_model


def visualize_model(model, output_dir, filename_prefix):
    """Generate and save visualizations for the BERTopic model.
    
    Args:
        model: Trained BERTopic model
        output_dir: Directory to save visualizations
        filename_prefix: Prefix for visualization filenames
    """
    # Create visualizations directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Topic visualization
    try:
        fig = model.visualize_topics()
        output_path = os.path.join(output_dir, f"{filename_prefix}_topic_visualization.html")
        fig.write_html(output_path)
        logger.info(f"Topic visualization saved to {output_path}")
    except Exception as e:
        logger.warning(f"Failed to create topic visualization: {e}")
    
    # Topic barchart
    try:
        fig_bar = model.visualize_barchart(top_n_topics=15)
        output_path = os.path.join(output_dir, f"{filename_prefix}_topic_barchart.html")
        fig_bar.write_html(output_path)
        logger.info(f"Topic barchart saved to {output_path}")
    except Exception as e:
        logger.warning(f"Failed to create topic barchart: {e}")
    
    # Topics per class visualization - SKIP THIS OR ADD ERROR HANDLING
    try:
        # 只在有类别数据时才生成这个可视化
        if hasattr(model, 'topics_per_class') and model.topics_per_class:
            fig_words = model.visualize_topics_per_class(model.topics_per_class)
            output_path = os.path.join(output_dir, f"{filename_prefix}_topics_per_class.html")
            fig_words.write_html(output_path)
            logger.info(f"Topics per class visualization saved to {output_path}")
    except Exception as e:
        logger.warning(f"Skipping topics_per_class visualization: {e}")
    
    # Topics over time visualization - SKIP THIS OR ADD ERROR HANDLING
    try:
        # 只在有时间序列数据时才生成这个可视化
        if hasattr(model, 'topics_over_time') and model.topics_over_time is not None:
            fig_time = model.visualize_topics_over_time(model.topics_over_time)
            output_path = os.path.join(output_dir, f"{filename_prefix}_topics_over_time.html")
            fig_time.write_html(output_path)
            logger.info(f"Topics over time visualization saved to {output_path}")
    except Exception as e:
        logger.warning(f"Skipping topics_over_time visualization: {e}")

    # Document-topic distribution
    try:
        # 修复可视化函数参数
        fig_docs = model.visualize_documents()  # 移除n_neighbors参数
        output_path = os.path.join(output_dir, f"{filename_prefix}_document_visualization.html")
        fig_docs.write_html(output_path)
        logger.info(f"Document visualization saved to {output_path}")
    except Exception as e:
        logger.warning(f"Failed to create document visualization: {e}") 