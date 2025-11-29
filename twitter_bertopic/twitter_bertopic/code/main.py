#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Main entry point for BERTopic modeling of e-cigarette related tweets.
"""
import os
import argparse
import logging
import string
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from preprocessing import preprocess_data
from model import train_bertopic_model
from utils import save_model, visualize_model

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def main(
    input_file: str,
    output_dir: str = 'models',
    n_neighbors: int = 12,
    min_dist: float = 0.1,
    n_components: int = 12,
    min_cluster_size: int = 30,
    min_samples: int = 1,
    num_topics: int = 15,
    embedding_model: str = 'cardiffnlp/twitter-roberta-base',
    device: str = None,
    min_coherence: float = 0.4,
    min_doc_length: int = 3,
    create_visualizations: bool = True,
    use_gpt_representation: bool = True
):
    """Main function to run the BERTopic modeling pipeline.
    
    Args:
        input_file: Path to the input file with tweets
        output_dir: Directory to save the model
        n_neighbors: UMAP n_neighbors parameter
        min_dist: UMAP min_dist parameter
        n_components: UMAP n_components parameter
        min_cluster_size: HDBSCAN min_cluster_size parameter
        min_samples: HDBSCAN min_samples parameter
        num_topics: Number of topics
        embedding_model: Name of pretrained embedding model
        device: Device to use ('cuda' or 'cpu')
        min_coherence: Minimum coherence score to save model
        min_doc_length: Minimum document length to keep
        create_visualizations: Whether to create and save visualizations
        use_gpt_representation: Whether to use GPT representation
    """
    # Set device
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Preprocess data
    data, tokenized_data = preprocess_data(input_file, min_doc_length)
    
    # Train model
    topic_model, coherence_cv, model_info = train_bertopic_model(
        data, 
        tokenized_data,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        n_components=n_components,
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        num_topics=num_topics,
        embedding_model_name=embedding_model,
        device=device,
        min_coherence=min_coherence,
        use_gpt_representation=use_gpt_representation
    )
    
    # Save model if coherence is good enough
    if coherence_cv >= min_coherence:
        save_model(topic_model, coherence_cv, model_info, output_dir)
        
        # Create visualizations
        if create_visualizations:
            vis_dir = os.path.join(output_dir, 'visualizations')
            filename_prefix = f"coherence_{coherence_cv:.2f}_topics_{model_info['nr_topics']}_"
            visualize_model(topic_model, vis_dir, filename_prefix)
    else:
        logger.warning(f"Model coherence {coherence_cv:.4f} is below threshold {min_coherence}. Model not saved.")
    
    # Print topic information
    print("\nTopic Information:")
    print(topic_model.get_topic_info())
    
    return topic_model, coherence_cv, model_info


if __name__ == "__main__":
    import torch
    
    # Set up argument parser
    parser = argparse.ArgumentParser(description="BERTopic modeling for tweets")
    
    # Required arguments
    parser.add_argument("--input_file", type=str, required=True, 
                        help="Path to input file (Excel or CSV) with tweets")
    
    # Optional arguments
    parser.add_argument("--output_dir", type=str, default="models",
                        help="Directory to save models")
    parser.add_argument("--n_neighbors", type=int, default=12,
                        help="UMAP n_neighbors parameter")
    parser.add_argument("--min_dist", type=float, default=0.1,
                        help="UMAP min_dist parameter")
    parser.add_argument("--n_components", type=int, default=12,
                        help="UMAP n_components parameter")
    parser.add_argument("--min_cluster_size", type=int, default=30,
                        help="HDBSCAN min_cluster_size parameter")
    parser.add_argument("--min_samples", type=int, default=1,
                        help="HDBSCAN min_samples parameter")
    parser.add_argument("--num_topics", type=int, default=15,
                        help="Number of topics")
    parser.add_argument("--embedding_model", type=str, default="cardiffnlp/twitter-roberta-base",
                        help="Pretrained embedding model name")
    parser.add_argument("--device", type=str, choices=["cuda", "cpu"], default=None,
                        help="Device to use (cuda or cpu)")
    parser.add_argument("--min_coherence", type=float, default=0.4,
                        help="Minimum coherence score to save model")
    parser.add_argument("--min_doc_length", type=int, default=3,
                        help="Minimum document length to keep")
    parser.add_argument("--no_visualizations", action="store_true",
                        help="Do not create visualizations")
    parser.add_argument("--no_gpt", action="store_true",
                        help="Do not use GPT for topic representation")
    
    args = parser.parse_args()
    
    # Run main function
    main(
        input_file=args.input_file,
        output_dir=args.output_dir,
        n_neighbors=args.n_neighbors,
        min_dist=args.min_dist,
        n_components=args.n_components,
        min_cluster_size=args.min_cluster_size,
        min_samples=args.min_samples,
        num_topics=args.num_topics,
        embedding_model=args.embedding_model,
        device=args.device,
        min_coherence=args.min_coherence,
        min_doc_length=args.min_doc_length,
        create_visualizations=not args.no_visualizations,
        use_gpt_representation=not args.no_gpt
    ) 