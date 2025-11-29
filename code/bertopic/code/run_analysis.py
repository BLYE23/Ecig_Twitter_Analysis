#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Simplified script to run BERTopic analysis on tweet data.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from main import main

if __name__ == "__main__":
    # 配置参数 - 您可以根据需要修改这些参数
    input_file = "your_data_file.csv"  # 请替换为您的实际文件路径
    output_dir = "topic_analysis_results"
    
    # 运行主题分析
    print("开始运行BERTopic主题分析...")
    print(f"输入文件: {input_file}")
    print(f"输出目录: {output_dir}")
    
    try:
        topic_model, coherence_cv, model_info = main(
            input_file=input_file,
            output_dir=output_dir,
            n_neighbors=15,
            min_dist=0.1,
            n_components=15,
            min_cluster_size=100,
            min_samples=1,
            num_topics=20,
            embedding_model='cardiffnlp/twitter-roberta-base',
            device=None,  # 自动选择GPU或CPU
            min_coherence=0.4,
            min_doc_length=3,
            create_visualizations=True
        )
        
        print(f"\n分析完成!")
        print(f"模型一致性分数: {coherence_cv:.4f}")
        print(f"发现的主题数量: {model_info['nr_topics']}")
        print(f"未分类文档数量: {model_info['unclassified_count']}")
        
    except Exception as e:
        print(f"运行过程中出现错误: {e}")
        import traceback
        traceback.print_exc() 