#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Simplified script to run integrated BERTopic analysis.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from integrated_analysis import integrated_analysis

if __name__ == "__main__":
    # 配置参数 - 您可以根据需要修改这些参数
    input_file = "data/final_data/final_data_neg.xlsx"  # 请替换为您的实际文件路径
    output_dir = "ecig/code/bertopic/output_neg_tweet/"
    
    # 运行整合分析
    print("开始运行整合BERTopic分析...")
    print(f"输入文件: {input_file}")
    print(f"输出目录: {output_dir}")
    
    try:
        results = integrated_analysis(
            input_file=input_file,
            output_dir=output_dir,
            embedding_model='cardiffnlp/twitter-roberta-base',
            device=None,  # 自动选择GPU或CPU
            min_coherence=0.4,
            min_doc_length=3,
            max_combinations=30,  # 测试30个参数组合
            create_visualizations=True
        )
        
        if results:
            print(f"\n✅ 整合分析完成!")
            print(f"🏆 最佳模型一致性分数: {results['best_coherence']:.4f}")
            print(f"📊 发现的主题数量: {len(results['best_model'].get_topic_info())}")
            print(f"📄 标注数据文件: {results['labeled_data_path']}")
            print(f"📈 分析报告: {results['summary_report']}")
        else:
            print("❌ 分析过程中出现错误")
        
    except Exception as e:
        print(f"❌ 运行过程中出现错误: {e}")
        import traceback
        traceback.print_exc() 