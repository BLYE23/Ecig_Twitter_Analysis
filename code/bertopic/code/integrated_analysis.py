#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Integrated BERTopic analysis pipeline.
Combines grid search, best model selection, data labeling, and sampling.
"""
import os
import argparse
import logging
import pandas as pd
import json
from datetime import datetime
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from grid_search import run_grid_search
from topic_analysis import apply_topic_labels, sample_topic_tweets

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def integrated_analysis(
    input_file: str,
    output_dir: str = 'integrated_results',
    embedding_model: str = 'cardiffnlp/twitter-roberta-base',
    device: str = None,
    min_coherence: float = 0.4,
    min_doc_length: int = 3,
    max_combinations: int = 30,
    create_visualizations: bool = True
):
    """
    Complete integrated analysis pipeline.
    
    Args:
        input_file: Path to the input file with tweets
        output_dir: Directory to save all results
        embedding_model: Name of pretrained embedding model
        device: Device to use ('cuda' or 'cpu')
        min_coherence: Minimum coherence score to consider
        min_doc_length: Minimum document length to keep
        max_combinations: Maximum number of parameter combinations to test
        create_visualizations: Whether to create visualizations
    """
    
    print("="*60)
    print("INTEGRATED BERTopic ANALYSIS PIPELINE")
    print("="*60)
    print(f"Input file: {input_file}")
    print(f"Output directory: {output_dir}")
    print(f"Max combinations: {max_combinations}")
    print("="*60)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Step 1: Grid Search
    print("\n🔍 STEP 1: Running Grid Search...")
    best_model, best_coherence, best_params, all_results = run_grid_search(
        input_file=input_file,
        output_dir=os.path.join(output_dir, 'grid_search'),
        embedding_model=embedding_model,
        device=device,
        min_coherence=min_coherence,
        min_doc_length=min_doc_length,
        max_combinations=max_combinations
    )
    
    if best_model is None:
        logger.error("No valid model found during grid search!")
        return None
    
    print(f"✅ Best model found with coherence: {best_coherence:.4f}")
    print(f"✅ Best parameters: {best_params}")
    
    # Step 2: Apply topic labels to original data
    print("\n🏷️ STEP 2: Applying topic labels to original data...")
    
    # Generate model name for output files
    model_name = f"best_model_coherence_{best_coherence:.3f}_topics_{len(best_model.get_topic_info())}"
    
    labeled_data_path = apply_topic_labels(
        data_path=input_file,
        topic_model=best_model,
        model_name=model_name,
        output_dir=os.path.join(output_dir, 'labeled_data')
    )
    
    if labeled_data_path is None:
        logger.error("Failed to apply topic labels!")
        return None
    
    print(f"✅ Topic labels applied and saved to: {labeled_data_path}")
    
    # Step 3: Create summary report
    print("\n📋 STEP 3: Creating summary report...")
    
    summary_report = create_summary_report(
        best_model=best_model,
        best_coherence=best_coherence,
        best_params=best_params,
        all_results=all_results,
        labeled_data_path=labeled_data_path,
        sample_path=None,
        output_dir=output_dir
    )
    
    print(f"✅ Summary report saved to: {summary_report}")
    
    # Step 4: Save best model for future use
    print("\n💾 STEP 4: Saving best model...")
    
    model_save_dir = os.path.join(output_dir, 'best_model')
    
    # 使用专门的save_model函数来处理序列化问题
    from utils import save_model
    
    # 创建模型信息
    topic_info = best_model.get_topic_info()
    unclassified_count = (
        topic_info[topic_info["Topic"] == -1]["Count"].values[0]
        if -1 in topic_info["Topic"].values else 0
    )
    
    model_info = {
        'nr_topics': len(topic_info[topic_info["Topic"] != -1]),
        'unclassified_count': int(unclassified_count),
        'best_coherence': best_coherence,
        'best_params': best_params
    }
    
    save_model(best_model, best_coherence, model_info, model_save_dir)
    
    print(f"✅ Best model saved to: {model_save_dir}")
    
    # Final summary
    print("\n" + "="*60)
    print("🎉 INTEGRATED ANALYSIS COMPLETED SUCCESSFULLY!")
    print("="*60)
    print(f"📁 All results saved to: {output_dir}")
    print(f"🏆 Best model coherence: {best_coherence:.4f}")
    print(f"📊 Number of topics: {len(best_model.get_topic_info())}")
    print(f"📄 Labeled data: {labeled_data_path}")
    print(f"📈 Summary report: {summary_report}")
    print("="*60)
    
    return {
        'best_model': best_model,
        'best_coherence': best_coherence,
        'best_params': best_params,
        'labeled_data_path': labeled_data_path,
        'summary_report': summary_report
    }

def create_summary_report(best_model, best_coherence, best_params, all_results, 
                         labeled_data_path, sample_path, output_dir):
    """Create a comprehensive summary report."""
    
    # Load topic information
    topic_info = best_model.get_topic_info()
    
    # Load labeled data to get statistics
    labeled_df = pd.read_excel(labeled_data_path)
    
    # Create summary data
    summary_data = {
        'analysis_timestamp': datetime.now().isoformat(),
        'model_performance': {
            'best_coherence_score': best_coherence,
            'total_topics': len(topic_info),
            'unclassified_documents': len(labeled_df[labeled_df['topic'] == -1]) if -1 in labeled_df['topic'].values else 0,
            'total_documents': len(labeled_df)
        },
        'best_parameters': best_params,
        'topic_distribution': {},
        'grid_search_summary': {
            'total_combinations_tested': len(all_results),
            'successful_models': len([r for r in all_results if 'error' not in r]),
            'average_coherence': sum(r['coherence_score'] for r in all_results if 'error' not in r) / len([r for r in all_results if 'error' not in r]) if all_results else 0
        }
    }
    
    # Add topic distribution
    topic_counts = labeled_df['topic'].value_counts().to_dict()
    for topic_id, count in topic_counts.items():
        topic_name = labeled_df[labeled_df['topic'] == topic_id]['topic_name'].iloc[0] if topic_id != -1 else "Unclassified"
        summary_data['topic_distribution'][f"Topic_{topic_id}"] = {
            'name': topic_name,
            'count': int(count),
            'percentage': round(count / len(labeled_df) * 100, 2)
        }
    
    # Save summary as JSON
    summary_path = os.path.join(output_dir, 'analysis_summary.json')
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary_data, f, indent=2, ensure_ascii=False)
    
    # Create human-readable summary
    human_summary_path = os.path.join(output_dir, 'analysis_summary.txt')
    with open(human_summary_path, 'w', encoding='utf-8') as f:
        f.write("BERTopic Integrated Analysis Summary\n")
        f.write("="*50 + "\n\n")
        f.write(f"Analysis completed: {summary_data['analysis_timestamp']}\n\n")
        
        f.write("MODEL PERFORMANCE:\n")
        f.write(f"- Best coherence score: {best_coherence:.4f}\n")
        f.write(f"- Total topics discovered: {summary_data['model_performance']['total_topics']}\n")
        f.write(f"- Total documents: {summary_data['model_performance']['total_documents']}\n")
        f.write(f"- Unclassified documents: {summary_data['model_performance']['unclassified_documents']}\n\n")
        
        f.write("BEST PARAMETERS:\n")
        for param, value in best_params.items():
            f.write(f"- {param}: {value}\n")
        f.write("\n")
        
        f.write("TOPIC DISTRIBUTION:\n")
        for topic_id, info in summary_data['topic_distribution'].items():
            f.write(f"- {topic_id}: {info['name']} ({info['count']} docs, {info['percentage']}%)\n")
        f.write("\n")
        
        f.write("GRID SEARCH SUMMARY:\n")
        f.write(f"- Total combinations tested: {summary_data['grid_search_summary']['total_combinations_tested']}\n")
        f.write(f"- Successful models: {summary_data['grid_search_summary']['successful_models']}\n")
        f.write(f"- Average coherence: {summary_data['grid_search_summary']['average_coherence']:.4f}\n\n")
        
        f.write("OUTPUT FILES:\n")
        f.write(f"- Labeled data: {labeled_data_path}\n")
        f.write(f"- Best model: {os.path.join(output_dir, 'best_model')}\n")
        f.write(f"- Analysis summary: {summary_path}\n")
    
    return human_summary_path

if __name__ == "__main__":
    import torch
    
    # Set up argument parser
    parser = argparse.ArgumentParser(description="Integrated BERTopic analysis pipeline")
    
    # Required arguments
    parser.add_argument("--input_file", type=str, required=True, 
                        help="Path to input file (Excel or CSV) with tweets")
    
    # Optional arguments
    parser.add_argument("--output_dir", type=str, default="integrated_results",
                        help="Directory to save all results")
    parser.add_argument("--embedding_model", type=str, default="cardiffnlp/twitter-roberta-base",
                        help="Pretrained embedding model name")
    parser.add_argument("--device", type=str, choices=["cuda", "cpu"], default=None,
                        help="Device to use (cuda or cpu)")
    parser.add_argument("--min_coherence", type=float, default=0.4,
                        help="Minimum coherence score to consider")
    parser.add_argument("--min_doc_length", type=int, default=3,
                        help="Minimum document length to keep")
    parser.add_argument("--max_combinations", type=int, default=30,
                        help="Maximum number of parameter combinations to test")
    parser.add_argument("--no_visualizations", action="store_true",
                        help="Do not create visualizations")
    
    args = parser.parse_args()
    
    # Run integrated analysis
    integrated_analysis(
        input_file=args.input_file,
        output_dir=args.output_dir,
        embedding_model=args.embedding_model,
        device=args.device,
        min_coherence=args.min_coherence,
        min_doc_length=args.min_doc_length,
        max_combinations=args.max_combinations,
        create_visualizations=not args.no_visualizations
    ) 