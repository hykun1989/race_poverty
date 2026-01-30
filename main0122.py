# import os
# import argparse
# import joblib
# import pandas as pd
# import numpy as np
# from config.config import Config
# from src.data_loader import DataLoader
# from src.feature_engineering import FeatureEngineer
# from src.model_trainer_hybrid import HybridModelTrainer
# from src.submission_generator import SubmissionGenerator

# def train_mode(config):
#     print("\n=== [1/3] 数据加载与预处理 ===")
#     data_loader = DataLoader(config)
#     # 加载特征、家庭真值（含消费）和贫困率真值
#     train_features, train_hh_gt, _ = data_loader.load_training_data()

#     # 合并目标变量到特征集
#     if 'cons_ppp17' not in train_features.columns:
#         train_features = train_features.merge(
#             train_hh_gt[['hhid', 'cons_ppp17']], 
#             on='hhid', 
#             how='left'
#         )

#     print(f"训练样本数: {len(train_features)}, 调查数量: {train_features['survey_id'].nunique()}")

#     print("\n=== [2/3] 特征工程 (FE) ===")
#     fe = FeatureEngineer(config)
#     # 1. 创建交互特征（平方、分桶等）
#     train_features = fe.create_interaction_features(train_features)
#     # 2. Fit & Transform (地理目标编码、归一化)
#     fe.fit(train_features)
#     train_prepared = fe.transform(train_features)

#     print("\n=== [3/3] 模型训练 (Hybrid Model) ===")
#     # 初始化三引擎模型 (CatBoost x2 + Ridge)
#     model = HybridModelTrainer(config)
#     model.train(train_prepared)

#     # 保存模型和特征工程对象
#     os.makedirs(config.MODEL_DIR, exist_ok=True)
#     model.save_models(config.MODEL_DIR)
#     joblib.dump(fe, os.path.join(config.MODEL_DIR, 'feature_engineer.pkl'))
    
#     print(f"\n✅ 训练完成！模型已保存至: {config.MODEL_DIR}")

# def predict_mode(config, test_data_path):
#     print("\n=== [1/4] 加载模型与特征工程配置 ===")
#     if not os.path.exists(os.path.join(config.MODEL_DIR, "hybrid_models.pkl")):
#         raise FileNotFoundError("未找到训练好的模型文件，请先运行 --mode train")

#     model = HybridModelTrainer(config)
#     model.load_models(config.MODEL_DIR)
#     fe = joblib.load(os.path.join(config.MODEL_DIR, 'feature_engineer.pkl'))

#     print("\n=== [2/4] 加载并转换测试数据 ===")
#     # 加载测试集特征
#     test_df = pd.read_csv(test_data_path)
    
#     # 严格执行与训练一致的 FE 流程
#     test_prepared = fe.create_interaction_features(test_df)
#     test_prepared = fe.transform(test_prepared)

#     print("\n=== [3/4] 执行三引擎融合预测 ===")
#     # 1. 预测家庭消费水平 (包含内部的特征选择过滤)
#     hh_pred = model.predict_household(test_prepared)
    
#     # 2. 通过残差模拟预测贫困率 (Aggregate Poverty Rates)
#     pov_pred = model.predict_poverty(hh_pred, test_prepared)

#     print("\n=== [4/4] 生成提交文件 ===")
#     sub_gen = SubmissionGenerator(config)
    
#     # 生成官方要求的两个 CSV 文件
#     hh_file, pov_file = sub_gen.generate_submission_files(
#         hh_pred, 
#         pov_pred, 
#         config.SUBMISSION_DIR
#     )
    
#     print(f"\n🎉 预测完成！提交文件已生成：")
#     print(f"  - 家庭预测: {hh_file}")
#     print(f"  - 贫困预测: {pov_file}")

# def main():
#     parser = argparse.ArgumentParser(description="Poverty Prediction Hybrid Model Pipeline")
#     parser.add_argument('--mode', choices=['train', 'predict'], required=True, 
#                         help="运行模式: train (训练) 或 predict (预测)")
#     parser.add_argument('--test_data', type=str, default="data/raw/test_hh_features.csv",
#                         help="测试集特征文件路径 (仅在 predict 模式下使用)")

#     args = parser.parse_args()
#     config = Config()

#     if args.mode == 'train':
#         train_mode(config)
#     else:
#         predict_mode(config, args.test_data)

# if __name__ == "__main__":
#     main()



# +++++++++++++++++++新版本++++++++++++++++++++

import os
import argparse
import joblib
import pandas as pd
import numpy as np
from config.config import Config
from src.data_loader import DataLoader
from src.feature_engineering import FeatureEngineer
from src.model_trainer_hybrid import HybridModelTrainer
from src.submission_generator import SubmissionGenerator

def train_mode(config):
    print("\n=== [1/3] 数据加载与预处理 ===")
    data_loader = DataLoader(config)
    # 加载原始特征、家庭真值
    train_features, train_hh_gt, _ = data_loader.load_training_data()

    # 🔴 关键：确保合并时 survey_id 和 hhid 双重锁定，防止 ID 冲突
    if 'cons_ppp17' not in train_features.columns:
        train_features = train_features.merge(
            train_hh_gt[['survey_id', 'hhid', 'cons_ppp17']], 
            on=['survey_id', 'hhid'], 
            how='left'
        )

    print(f"训练样本数: {len(train_features)}, 调查数量: {train_features['survey_id'].nunique()}")

    print("\n=== [2/3] 特征工程 (FE) ===")
    fe = FeatureEngineer(config)
    
    # 🔴 关键逻辑：
    # 我们不在 create_interaction_features 里做 fit，
    # 而是统一在 fe.fit 中根据 train_features 确定所有的特征状态。
    # 这一步会处理 Rank 排名、教育编码和独热编码
    fe.fit(train_features)
    train_prepared = fe.transform(train_features)
    
    # 检查是否有列全是 NaN
    nan_cols = train_prepared.columns[train_prepared.isna().all()].tolist()
    if nan_cols:
        print(f"⚠️ 警告: 发现全空列并移除: {nan_cols}")
        train_prepared = train_prepared.drop(columns=nan_cols)

    print(f"特征工程完成，最终特征维度: {train_prepared.shape}")

    print("\n=== [3/3] 模型训练 (Hybrid Model) ===")
    # 初始化 Hybrid 训练器
    model = HybridModelTrainer(config)
    model.train(train_prepared)

    # 保存模型和特征工程对象
    os.makedirs(config.MODEL_DIR, exist_ok=True)
    model.save_models(config.MODEL_DIR)
    # 🔴 必须保存 fe 对象，因为它记录了 scaler 的均值/标准差和类别映射
    joblib.dump(fe, os.path.join(config.MODEL_DIR, 'feature_engineer.pkl'))
    
    print(f"\n✅ 训练完成！模型已保存至: {config.MODEL_DIR}")

def predict_mode(config, test_data_path):

    print("\n=== [1/4] 加载模型与特征工程配置 ===")
    fe_path = os.path.join(config.MODEL_DIR, 'feature_engineer.pkl')
    if not os.path.exists(fe_path):
        raise FileNotFoundError("未找到特征工程配置文件，请先运行 --mode train")

    model = HybridModelTrainer(config)
    model.load_models(config.MODEL_DIR)
    fe = joblib.load(fe_path)

    print("\n=== [2/4] 加载并转换测试数据 ===")
    test_df = pd.read_csv(test_data_path)
    
    # 🔴 关键：测试集绝对不能调用 fe.fit()，只能调用 transform
    # transform 内部会应用训练集学到的 Rank 计算逻辑和 Scaler
    test_prepared = fe.transform(test_df)

    # 调试打印
    print("\n" + "="*80)
    print("🔍 预测模式诊断信息")
    print("="*80)

    fe = joblib.load(fe_path)
    print(f"\n1. FeatureEngineer属性检查:")
    print(f"   - 是否有global_stats: {hasattr(fe, 'global_stats')}")
    if hasattr(fe, 'global_stats'):
        print(f"   - global_stats: {fe.global_stats}")

    print(f"\n2. 测试集特征工程前:")
    print(test_df[['utl_exp_ppp17', 'hsize']].describe())

    test_prepared = fe.transform(test_df)

    print(f"\n3. 测试集特征工程后:")
    print(f"   - 总列数: {len(test_prepared.columns)}")
    print(f"   - 是否有consumption_level: {'consumption_level' in test_prepared.columns}")
    print(f"   - 是否有utl_rel_median: {'utl_rel_median' in test_prepared.columns}")
    print(f"   - 是否有consumption_rank: {'consumption_rank' in test_prepared.columns}")

    if 'consumption_level' in test_prepared.columns:
        print(f"\n4. consumption_level分布:")
        print(test_prepared['consumption_level'].value_counts().sort_index())

    print("\n=== [3/4] 执行三引擎融合预测 ===")
    # 预测家庭消费水平
    hh_pred = model.predict_household(test_prepared)
    
    # 🔴 诊断：打印预测结果的统计信息，确保没有出现极端异常值
    print(f"预测消费均值: {hh_pred['cons_ppp17'].mean():.4f}")
    
    # 执行贫困率蒙特卡洛模拟
    pov_pred = model.predict_poverty(hh_pred, test_prepared)

    print("\n=== [4/4] 生成提交文件 ===")
    sub_gen = SubmissionGenerator(config)
    
    hh_file, pov_file = sub_gen.generate_submission_files(
        hh_pred, 
        pov_pred, 
        config.SUBMISSION_DIR
    )
    
    print(f"\n🎉 预测完成！提交文件已生成：")
    print(f"  - 家庭预测: {hh_file}")
    print(f"  - 贫困预测: {pov_file}")

    # 预测完后添加
    print(f"\n5. 预测值统计:")
    print(f"   - 均值: {hh_pred['cons_ppp17'].mean():.2f}")
    print(f"   - 中位数: {hh_pred['cons_ppp17'].median():.2f}")
    print(f"   - 标准差: {hh_pred['cons_ppp17'].std():.2f}")
    print(f"   - 最小值: {hh_pred['cons_ppp17'].min():.2f}")
    print(f"   - 最大值: {hh_pred['cons_ppp17'].max():.2f}")

    # 对比训练集的真实消费分布
    train_hh_gt = pd.read_csv("data/raw/train_hh_gt.csv")
    print(f"\n6. 训练集真实消费统计:")
    print(f"   - 均值: {train_hh_gt['cons_ppp17'].mean():.2f}")
    print(f"   - 中位数: {train_hh_gt['cons_ppp17'].median():.2f}")
    print(f"   - 标准差: {train_hh_gt['cons_ppp17'].std():.2f}")

def main():
    parser = argparse.ArgumentParser(description="Poverty Prediction Hybrid Model Pipeline")
    parser.add_argument('--mode', choices=['train', 'predict'], required=True, 
                        help="运行模式: train (训练) 或 predict (预测)")
    parser.add_argument('--test_data', type=str, default="data/raw/test_hh_features.csv",
                        help="测试集特征文件路径")

    args = parser.parse_args()
    config = Config()

    if args.mode == 'train':
        train_mode(config)
    else:
        predict_mode(config, args.test_data)

if __name__ == "__main__":
    main()