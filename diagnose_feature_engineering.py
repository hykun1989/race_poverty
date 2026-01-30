"""
诊断脚本：检查feature_engineering是否正确使用全局统计量
"""
import pandas as pd
import numpy as np
import sys
sys.path.append('/path/to/your/project')  # 修改为你的项目路径

from src.feature_engineering import FeatureEngineer
from config.config import Config

# 加载数据
print("=" * 80)
print("🔍 特征工程诊断脚本")
print("=" * 80)

config = Config()
train_feat = pd.read_csv("data/raw/train_hh_features.csv")
train_hh = pd.read_csv("data/raw/train_hh_gt.csv")
data = train_feat.merge(train_hh[['survey_id','hhid','cons_ppp17']], on=['survey_id','hhid'])

# 模拟CV的Fold 1: 训练集为Survey 200000+300000，验证集为Survey 100000
train_df = data[data.survey_id != 100000].copy()
val_df = data[data.survey_id == 100000].copy()

print(f"\n训练集包含的Surveys: {sorted(train_df['survey_id'].unique())}")
print(f"验证集包含的Survey: {val_df['survey_id'].unique()[0]}")

# 执行特征工程
fe = FeatureEngineer(config)
print("\n1️⃣ 执行 fe.fit(train_df)...")
fe.fit(train_df)

print("\n2️⃣ 检查是否生成了 global_stats...")
if hasattr(fe, 'global_stats') and fe.global_stats:
    print("✅ global_stats 存在！")
    print(f"   包含的键: {list(fe.global_stats.keys())}")
    
    if 'cons_div_quantiles' in fe.global_stats:
        print(f"\n   消费多样性全局分位数:")
        for k, v in fe.global_stats['cons_div_quantiles'].items():
            print(f"     {k}: {v:.2f}")
    
    if 'utl_median' in fe.global_stats:
        print(f"\n   水电费全局中位数: {fe.global_stats['utl_median']:.2f}")
    
    if 'avg_strata_pct' in fe.global_stats:
        print(f"   Strata平均占比: {fe.global_stats['avg_strata_pct']:.4f}")
else:
    print("❌ global_stats 不存在或为空！")
    print("   这说明你可能没有使用修复版的 feature_engineering.py")

print("\n3️⃣ 执行 fe.transform(train_df) 和 fe.transform(val_df)...")
train_transformed = fe.transform(train_df)
val_transformed = fe.transform(val_df)

print(f"\n   训练集转换后的列数: {len(train_transformed.columns)}")
print(f"   验证集转换后的列数: {len(val_transformed.columns)}")

# 检查关键特征是否存在
key_features = ['consumption_level', 'utl_rel_median', 'strata_pct', 
                'consumption_rank', 'utl_rank', 'rarity_rank']

print("\n4️⃣ 检查关键特征是否存在:")
for feat in key_features:
    train_has = feat in train_transformed.columns
    val_has = feat in val_transformed.columns
    symbol = "✅" if (train_has and val_has) else "❌"
    print(f"   {symbol} {feat}: train={train_has}, val={val_has}")

# 检查是否还在使用旧的rank特征
if 'consumption_rank' in val_transformed.columns or 'utl_rank' in val_transformed.columns:
    print("\n⚠️  警告：仍然在使用 rank 特征！")
    print("   这说明可能使用的是旧版 feature_engineering.py")
elif 'consumption_level' in val_transformed.columns and 'utl_rel_median' in val_transformed.columns:
    print("\n✅ 正在使用新的特征（consumption_level, utl_rel_median）")

# 验证验证集是否使用了全局统计量
if 'consumption_level' in val_transformed.columns:
    print("\n5️⃣ 验证 Survey 100000 是否使用了全局统计量...")
    
    # 检查consumption_level的分布
    val_level_dist = val_transformed['consumption_level'].value_counts().sort_index()
    print(f"\n   验证集 consumption_level 分布:")
    for level, count in val_level_dist.items():
        pct = count / len(val_transformed) * 100
        print(f"     Level {level}: {count} ({pct:.1f}%)")
    
    # 如果是基于全局分位数，分布应该不是完美的均匀分布
    # 如果是基于自己的数据计算rank，应该接近均匀分布
    
    # 计算分布的标准差
    expected_pct = 100 / 5  # 期望每个level 20%
    actual_pcts = [count / len(val_transformed) * 100 for count in val_level_dist.values]
    std = np.std(actual_pcts)
    
    print(f"\n   分布标准差: {std:.2f}")
    if std < 2:
        print("   ⚠️  分布接近均匀 → 可能基于自己的数据计算")
    else:
        print("   ✅ 分布不均匀 → 正在使用全局统计量")

# 直接测试：手动检查一个样本
if 'consumption_diversity' in val_transformed.columns:
    print("\n6️⃣ 手动验证一个样本...")
    
    sample_idx = 0
    sample_cons_div = val_transformed.iloc[sample_idx]['consumption_diversity']
    
    if 'cons_div_quantiles' in fe.global_stats:
        q = fe.global_stats['cons_div_quantiles']
        print(f"\n   样本的 consumption_diversity: {sample_cons_div:.2f}")
        print(f"   全局分位数边界: 0.2={q[0.2]:.2f}, 0.4={q[0.4]:.2f}, 0.6={q[0.6]:.2f}, 0.8={q[0.8]:.2f}")
        
        # 手动计算应该的level
        if sample_cons_div < q[0.2]:
            expected_level = 0
        elif sample_cons_div < q[0.4]:
            expected_level = 1
        elif sample_cons_div < q[0.6]:
            expected_level = 2
        elif sample_cons_div < q[0.8]:
            expected_level = 3
        else:
            expected_level = 4
        
        if 'consumption_level' in val_transformed.columns:
            actual_level = val_transformed.iloc[sample_idx]['consumption_level']
            print(f"\n   预期的 level: {expected_level}")
            print(f"   实际的 level: {actual_level}")
            
            if expected_level == actual_level:
                print("   ✅ 匹配！正在使用全局统计量")
            else:
                print("   ❌ 不匹配！可能有问题")

print("\n" + "=" * 80)
print("诊断完成")
print("=" * 80)