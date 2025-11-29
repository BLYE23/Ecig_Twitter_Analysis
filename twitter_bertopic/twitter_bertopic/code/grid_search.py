#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Grid search script for BERTopic model optimization.
"""
import os
import argparse
import logging
import pandas as pd
import numpy as np
import itertools
import json
from datetime import datetime
from typing import Dict, List, Tuple
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from preprocessing import preprocess_data
from model import train_bertopic_model, add_gpt_representation_to_model
from utils import save_model, visualize_model

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def create_parameter_grid():
    """Create parameter grid for grid search - optimized for topic balance."""
    param_grid = {
        'n_neighbors': [8, 12, 15],
        'min_dist': [0.05, 0.1, 0.2],
        'n_components': [8, 12, 15],
        'min_cluster_size': [20, 30, 50],
        'min_samples': [2,5, 10, 15],
        'num_topics': [3, 5, 7, 9]
    }
    return param_grid

def calculate_model_score(coherence_cv: float, model_info: Dict, total_docs: int) -> float:
    """
    计算模型的综合评分，专门针对电子烟负面推文数据优化。
    
    Args:
        coherence_cv: 一致性分数
        model_info: 模型信息
        total_docs: 总文档数
        
    Returns:
        综合评分（0-1之间，越高越好）
    """
    # 权重配置（针对电子烟负面推文优化，增加主题平衡性）
    weights = {
        'coherence': 0.4,      # 一致性分数权重（降低）
        'topic_count': 0.2,    # 主题数量合理性权重
        'unclassified': 0.25,  # 未分类文档比例权重
        'balance': 0.15        # 新增：主题分布平衡性权重
    }
    
    # 1. 一致性分数
    coherence_score = coherence_cv * weights['coherence']
    
    # 2. 主题数量合理性分数（针对电子烟负面推文调整）
    num_topics = model_info['nr_topics']
    if 3 <= num_topics <= 8:
        # 最理想的主题数量范围：3-8个
        topic_count_norm = 1.0
    elif num_topics == 2 or num_topics == 9:
        # 次理想：2个或9个主题
        topic_count_norm = 0.8
    elif num_topics == 1 or (10 <= num_topics <= 12):
        # 可接受：1个或10-12个主题
        topic_count_norm = 0.6
    elif 13 <= num_topics <= 15:
        # 一般：13-15个主题
        topic_count_norm = 0.4
    else:
        # 不理想：过多或过少的主题
        topic_count_norm = 0.2
    
    topic_count_score = topic_count_norm * weights['topic_count']
    
    # 3. 未分类文档比例分数
    unclassified_count = model_info['unclassified_count']
    unclassified_ratio = unclassified_count / total_docs
    
    if unclassified_ratio < 0.05:
        # 优秀：未分类比例 < 5%
        unclassified_norm = 1.0
    elif unclassified_ratio < 0.10:
        # 良好：未分类比例 < 10%
        unclassified_norm = 0.9
    elif unclassified_ratio < 0.15:
        # 一般：未分类比例 < 15%
        unclassified_norm = 0.7
    elif unclassified_ratio < 0.20:
        # 较差：未分类比例 < 20%
        unclassified_norm = 0.5
    elif unclassified_ratio < 0.30:
        # 很差：未分类比例 < 30%
        unclassified_norm = 0.3
    else:
        # 极差：未分类比例 >= 30%
        unclassified_norm = 0.1
        
    unclassified_score = unclassified_norm * weights['unclassified']
    
    # 4. 新增：主题分布平衡性分数
    # 从model_info中获取主题平衡性分数
    topic_balance = model_info.get('topic_balance', 0.5)  # 默认值0.5
    balance_score = topic_balance * weights['balance']
    
    total_score = coherence_score + topic_count_score + unclassified_score + balance_score
    
    # 详细日志记录
    logger.debug(f"E-cig Model Scoring Details:")
    logger.debug(f"  - Topics: {num_topics} (norm: {topic_count_norm:.2f}, score: {topic_count_score:.3f})")
    logger.debug(f"  - Unclassified: {unclassified_count}/{total_docs} ({unclassified_ratio:.1%}, "
                f"norm: {unclassified_norm:.2f}, score: {unclassified_score:.3f})")
    logger.debug(f"  - Coherence: {coherence_cv:.3f} (score: {coherence_score:.3f})")
    logger.debug(f"  - Balance: score: {balance_score:.3f}")
    logger.debug(f"  - Total Score: {total_score:.3f}")
    
    return total_score

def run_grid_search(
    input_file: str,
    output_dir: str = 'grid_search_results',
    embedding_model: str = 'cardiffnlp/twitter-roberta-base',
    device: str = None,
    min_coherence: float = 0.4,
    min_doc_length: int = 3,
    max_combinations: int = 50
):
    """Run grid search to find optimal BERTopic parameters.
    
    Args:
        input_file: Path to the input file with tweets
        output_dir: Directory to save results
        embedding_model: Name of pretrained embedding model
        device: Device to use ('cuda' or 'cpu')
        min_coherence: Minimum coherence score to consider
        min_doc_length: Minimum document length to keep
        max_combinations: Maximum number of parameter combinations to test
    """
    # Set device
    if device is None:
        import torch
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Load and preprocess data
    logger.info(f"Loading data from {input_file}")
    data, tokenized_data = preprocess_data(input_file, min_doc_length)
    logger.info(f"Preprocessed {len(data)} documents")
    
    # Create parameter grid
    param_grid = create_parameter_grid()
    
    # Generate parameter combinations
    param_names = list(param_grid.keys())
    param_values = list(param_grid.values())
    combinations = list(itertools.product(*param_values))
    
    # Limit number of combinations if too many
    if len(combinations) > max_combinations:
        logger.info(f"Limiting combinations from {len(combinations)} to {max_combinations}")
        combinations = combinations[:max_combinations]
    
    logger.info(f"Testing {len(combinations)} parameter combinations")
    
    # Store results
    results = []
    best_model = None
    best_coherence = 0.0
    best_composite_score = 0.0  # 新增：最佳综合评分
    best_params = None
    total_docs = len(data)  # 总文档数
    
    # Run grid search
    for i, combination in enumerate(combinations):
        params = dict(zip(param_names, combination))
        
        logger.info(f"Testing combination {i+1}/{len(combinations)}: {params}")
        
        try:
            # Train model with current parameters
            topic_model, coherence_cv, model_info = train_bertopic_model(
                data=data,
                tokenized_data=tokenized_data,
                embedding_model_name=embedding_model,
                device=device,
                min_coherence=min_coherence,
                use_gpt_representation=False,
                **params
            )
            
            # Store results
            result = {
                'combination_id': i + 1,
                'coherence_score': coherence_cv,
                'num_topics': model_info['nr_topics'],
                'unclassified_count': model_info['unclassified_count'],
                'parameters': params,
                'model_info': model_info,
                'timestamp': datetime.now().isoformat()
            }
            
            # 计算综合评分（针对电子烟负面推文优化）
            result['composite_score'] = calculate_model_score(coherence_cv, model_info, total_docs)
            
            results.append(result)
            
            # 使用综合评分判定最佳模型
            if result['composite_score'] > best_composite_score:
                best_composite_score = result['composite_score']
                best_coherence = coherence_cv
                best_params = params
                best_model = topic_model
                
                unclassified_ratio = model_info['unclassified_count'] / total_docs
                logger.info(f"🎯 New best model found!")
                logger.info(f"   Composite Score: {result['composite_score']:.4f}")
                logger.info(f"   Coherence: {coherence_cv:.4f}")
                logger.info(f"   Topics: {model_info['nr_topics']} (optimal: 3-8)")
                logger.info(f"   Unclassified: {model_info['unclassified_count']}/{total_docs} ({unclassified_ratio:.1%})")
            
            # 记录一致性最高的模型（作为参考）
            elif coherence_cv > best_coherence:
                unclassified_ratio = model_info['unclassified_count'] / total_docs
                logger.info(f"📊 Higher coherence found: {coherence_cv:.4f} "
                           f"(composite: {result['composite_score']:.4f} vs best: {best_composite_score:.4f})")
                logger.info(f"   Topics: {model_info['nr_topics']}, "
                           f"Unclassified: {unclassified_ratio:.1%}")
            
            # Save model if coherence is good enough
            if coherence_cv >= min_coherence:
                model_dir = os.path.join(output_dir, f"model_{i+1}_coherence_{coherence_cv:.3f}")
                save_model(topic_model, coherence_cv, model_info, model_dir)
                
                # Create visualizations
                vis_dir = os.path.join(model_dir, 'visualizations')
                filename_prefix = f"coherence_{coherence_cv:.3f}_topics_{model_info['nr_topics']}_"
                visualize_model(topic_model, vis_dir, filename_prefix)
        
        except Exception as e:
            logger.error(f"Error with combination {i+1}: {e}")
            result = {
                'combination_id': i + 1,
                'coherence_score': 0.0,
                'composite_score': 0.0,
                'num_topics': 0,
                'unclassified_count': 0,
                'parameters': params,
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            }
            results.append(result)
    
    # Save results summary
    results_df = pd.DataFrame(results)
    results_file = os.path.join(output_dir, 'grid_search_results.csv')
    results_df.to_csv(results_file, index=False)
    
    # Save detailed results as JSON
    results_json = os.path.join(output_dir, 'grid_search_results.json')
    
    # Convert numpy/pandas types to JSON-serializable types
    def convert_to_serializable(obj):
        """Convert numpy/pandas types to JSON-serializable types"""
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (pd.Int64Dtype, pd.Float64Dtype)):
            return obj.item() if hasattr(obj, 'item') else obj
        elif hasattr(obj, 'dtype') and hasattr(obj, 'item'):
            # Handle pandas/numpy scalars
            return obj.item()
        elif isinstance(obj, dict):
            return {key: convert_to_serializable(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_serializable(item) for item in obj]
        else:
            return obj
    
    serializable_results = convert_to_serializable(results)
    
    with open(results_json, 'w', encoding='utf-8') as f:
        json.dump(serializable_results, f, indent=2, ensure_ascii=False)
    
    # Save best model
    if best_model is not None:
        # 为最佳模型添加GPT描述
        logger.info("Adding GPT representation to best model...")
        best_model = add_gpt_representation_to_model(best_model, data)
        
        best_model_dir = os.path.join(output_dir, 'best_model')
        # 获取最佳模型的完整信息
        best_topic_info = best_model.get_topic_info()
        best_num_topics_actual = len(best_topic_info[best_topic_info["Topic"] != -1])
        best_unclassified_count = (
            best_topic_info[best_topic_info["Topic"] == -1]["Count"].values[0]
            if -1 in best_topic_info["Topic"].values else 0
        )
        
        best_model_info = {
            'parameters': best_params, 
            'coherence_score': best_coherence,
            'nr_topics': best_num_topics_actual,
            'unclassified_count': best_unclassified_count,
            'n_neighbors': best_params['n_neighbors'],
            'min_dist': best_params['min_dist'],
            'min_cluster_size': best_params['min_cluster_size'],
            'min_samples': best_params['min_samples'],
            'n_components': best_params['n_components'],
            'num_topics': best_params['num_topics']
        }
        
        save_model(best_model, best_coherence, best_model_info, best_model_dir)
        
        # Create visualizations for best model
        vis_dir = os.path.join(best_model_dir, 'visualizations')
        filename_prefix = f"best_coherence_{best_coherence:.3f}_"
        visualize_model(best_model, vis_dir, filename_prefix)
    
    # Print summary
    print("\n" + "="*60)
    print("GRID SEARCH RESULTS SUMMARY (电子烟负面推文优化版)")
    print("="*60)
    print(f"Total combinations tested: {len(combinations)}")
    print(f"Best composite score: {best_composite_score:.4f}")
    print(f"Best coherence score: {best_coherence:.4f}")
    print(f"Best parameters: {best_params}")
    
    if best_model is not None:
        best_topic_info = best_model.get_topic_info()
        best_unclassified = len(best_topic_info[best_topic_info["Topic"] == -1]) if -1 in best_topic_info["Topic"].values else 0
        best_unclassified_ratio = best_unclassified / total_docs
        print(f"\n🎯 BEST MODEL DETAILS:")
        print(f"   Topics: {len(best_topic_info)} (理想范围: 3-8)")
        print(f"   Unclassified: {best_unclassified}/{total_docs} ({best_unclassified_ratio:.1%})")
        print(f"   Classification Coverage: {(1-best_unclassified_ratio):.1%}")
    
    if len(results) > 0:
        valid_results = [r for r in results if 'error' not in r]
        if valid_results:
            avg_coherence = sum(r['coherence_score'] for r in valid_results) / len(valid_results)
            avg_composite = sum(r['composite_score'] for r in valid_results) / len(valid_results)
            print(f"\n📊 OVERALL STATISTICS:")
            print(f"   Successful models: {len(valid_results)}/{len(results)}")
            print(f"   Average coherence: {avg_coherence:.4f}")
            print(f"   Average composite score: {avg_composite:.4f}")
            
            # 显示评分分布（按综合评分排序）
            top_5 = sorted(valid_results, key=lambda x: x['composite_score'], reverse=True)[:5]
            print(f"\n🏆 TOP 5 MODELS BY COMPOSITE SCORE:")
            for idx, model in enumerate(top_5, 1):
                unclassified_pct = (model['unclassified_count'] / total_docs) * 100
                optimal_topics = "✅" if 3 <= model['num_topics'] <= 8 else "⚠️"
                good_coverage = "✅" if unclassified_pct < 15 else "⚠️"
                
                print(f"   {idx}. Score: {model['composite_score']:.4f}")
                print(f"      Coherence: {model['coherence_score']:.4f}")
                print(f"      Topics: {model['num_topics']} {optimal_topics}")
                print(f"      Unclassified: {unclassified_pct:.1f}% {good_coverage}")
                print()
    
    print(f"Results saved to: {output_dir}")
    print(f"Best model saved to: {os.path.join(output_dir, 'best_model')}")
    print("\n💡 评分标准说明:")
    print("   - 综合评分 = 一致性(40%) + 主题数量合理性(20%) + 分类覆盖率(25%) + 主题分布平衡性(15%)")
    print("   - 理想主题数量: 3-8个（针对电子烟负面推文优化）")
    print("   - 理想未分类比例: < 5% (优秀), < 10% (良好), < 15% (一般)")
    print("="*60)
    
    return best_model, best_coherence, best_params, results

if __name__ == "__main__":
    import torch
    
    # Set up argument parser
    parser = argparse.ArgumentParser(description="Grid search for BERTopic model optimization")
    
    # Required arguments
    parser.add_argument("--input_file", type=str, required=True, 
                        help="Path to input file (Excel or CSV) with tweets")
    
    # Optional arguments
    parser.add_argument("--output_dir", type=str, default="grid_search_results",
                        help="Directory to save results")
    parser.add_argument("--embedding_model", type=str, default="cardiffnlp/twitter-roberta-base",
                        help="Pretrained embedding model name")
    parser.add_argument("--device", type=str, choices=["cuda", "cpu"], default=None,
                        help="Device to use (cuda or cpu)")
    parser.add_argument("--min_coherence", type=float, default=0.4,
                        help="Minimum coherence score to save model")
    parser.add_argument("--min_doc_length", type=int, default=3,
                        help="Minimum document length to keep")
    parser.add_argument("--max_combinations", type=int, default=50,
                        help="Maximum number of parameter combinations to test")
    
    args = parser.parse_args()
    
    # Run grid search
    run_grid_search(
        input_file=args.input_file,
        output_dir=args.output_dir,
        embedding_model=args.embedding_model,
        device=args.device,
        min_coherence=args.min_coherence,
        min_doc_length=args.min_doc_length,
        max_combinations=args.max_combinations
    ) 