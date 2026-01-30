import pandas as pd
import numpy as np
from src.model_trainer_hybrid import HybridModelTrainer
from src.feature_engineering import FeatureEngineer
from config.config import Config
from tqdm import tqdm

# ===============================
# WMAPE 计算函数（安全处理极小值）
# ===============================
def calculate_wmape(y_true, y_pred, weights=None):
    """計算比賽標準的加權 WMAPE"""
    if weights is None:
        weights = np.ones_like(y_true)
    y_true_safe = np.maximum(y_true, 1e-6)
    return np.sum(weights * np.abs(y_true - y_pred) / y_true_safe) / np.sum(weights)

# ===============================
# 诊断预测
# ===============================
def diagnose_predictions(val_df, hh_pred, survey_id):
    val_merged = val_df.merge(
        hh_pred[['survey_id','hhid','cons_ppp17']], 
        on=['survey_id','hhid'], 
        suffixes=('_gt','_pred')
    )

    val_merged['weight'] = val_merged['weight'].fillna(1.0)
    val_merged['abs_error'] = np.abs(val_merged['cons_ppp17_gt'] - val_merged['cons_ppp17_pred'])
    val_merged['rel_error'] = val_merged['abs_error'] / np.maximum(val_merged['cons_ppp17_gt'], 1e-6)
    val_merged['log_error'] = np.abs(np.log1p(val_merged['cons_ppp17_gt']) - np.log1p(val_merged['cons_ppp17_pred']))

    print(f"\n{'='*80}")
    print(f"📊 Survey {survey_id} 详细诊断报告")
    print(f"{'='*80}")

    # 1. 基本统计
    print(f"\n【1. 基本统计】")
    print(f"样本数: {len(val_merged)}")
    print(f"真实消费 - 均值: {val_merged['cons_ppp17_gt'].mean():.2f}, "
          f"中位数: {val_merged['cons_ppp17_gt'].median():.2f}, "
          f"标准差: {val_merged['cons_ppp17_gt'].std():.2f}")
    print(f"预测消费 - 均值: {val_merged['cons_ppp17_pred'].mean():.2f}, "
          f"中位数: {val_merged['cons_ppp17_pred'].median():.2f}, "
          f"标准差: {val_merged['cons_ppp17_pred'].std():.2f}")

    # 2. 误差分布
    print(f"\n【2. 误差分布】")
    print(f"相对误差 (Relative Error):")
    print(f"  - 均值: {val_merged['rel_error'].mean():.4f}")
    print(f"  - 中位数: {val_merged['rel_error'].median():.4f}")
    print(f"  - 75分位: {val_merged['rel_error'].quantile(0.75):.4f}")
    print(f"  - 90分位: {val_merged['rel_error'].quantile(0.90):.4f}")
    print(f"  - 95分位: {val_merged['rel_error'].quantile(0.95):.4f}")
    print(f"  - 99分位: {val_merged['rel_error'].quantile(0.99):.4f}")
    print(f"  - 最大值: {val_merged['rel_error'].max():.4f}")

    # 3. 按消费水平分段分析
    print(f"\n【3. 按真实消费水平分段分析】")
    thresholds = [0, 2.15, 3.65, 6.85, float('inf')]
    labels = ['极贫(<2.15)', '贫困(2.15-3.65)', '中等(3.65-6.85)', '富裕(>6.85)']
    val_merged['cons_segment'] = pd.cut(
        val_merged['cons_ppp17_gt'],
        bins=thresholds,
        labels=labels
    )

    for label in labels:
        seg_data = val_merged[val_merged['cons_segment'] == label]
        if len(seg_data) > 0:
            wmape_seg = calculate_wmape(
                seg_data['cons_ppp17_gt'].values,
                seg_data['cons_ppp17_pred'].values,
                seg_data['weight'].values
            )
            print(f"\n  {label}:")
            print(f"    样本数: {len(seg_data)} ({len(seg_data)/len(val_merged)*100:.1f}%)")
            print(f"    WMAPE: {wmape_seg:.4f}")
            print(f"    相对误差中位数: {seg_data['rel_error'].median():.4f}")
            print(f"    真实均值: {seg_data['cons_ppp17_gt'].mean():.2f}")
            print(f"    预测均值: {seg_data['cons_ppp17_pred'].mean():.2f}")
            print(f"    预测偏差: {(seg_data['cons_ppp17_pred'].mean() - seg_data['cons_ppp17_gt'].mean()):.2f}")

    # 4. 高误差样本分析
    print(f"\n【4. 高误差样本分析 (Top 10% 相对误差)】")
    top10_error = val_merged.nlargest(int(len(val_merged)*0.1), 'rel_error')
    feature_cols = [c for c in ['hhsize','urban','nrooms','has_electricity','has_water','has_toilet','num_children','num_adults']
                    if c in val_merged.columns]
    if feature_cols:
        print(f"\n高误差样本的特征分布:")
        print(top10_error[['cons_ppp17_gt','cons_ppp17_pred','rel_error'] + feature_cols].describe())
        print(f"\n全体样本的特征分布 (对比):")
        print(val_merged[['cons_ppp17_gt','cons_ppp17_pred','rel_error'] + feature_cols].describe())

    # 5. 预测偏差分析
    print(f"\n【5. 预测偏差分析】")
    total_bias = val_merged['cons_ppp17_pred'].sum() - val_merged['cons_ppp17_gt'].sum()
    total_gt = val_merged['cons_ppp17_gt'].sum()
    print(f"总体预测偏差: {total_bias:.2f} ({total_bias/total_gt*100:.2f}%)")
    over_pred = val_merged[val_merged['cons_ppp17_pred'] > val_merged['cons_ppp17_gt']]
    under_pred = val_merged[val_merged['cons_ppp17_pred'] <= val_merged['cons_ppp17_gt']]
    print(f"过度预测样本: {len(over_pred)} ({len(over_pred)/len(val_merged)*100:.1f}%)")
    print(f"预测不足样本: {len(under_pred)} ({len(under_pred)/len(val_merged)*100:.1f}%)")

    # 6. 贫困线附近的预测准确度
    print(f"\n【6. 关键贫困线附近预测准确度】")
    for threshold in [2.15, 3.65, 6.85]:
        near_threshold = val_merged[(val_merged['cons_ppp17_gt'] >= threshold*0.8) &
                                    (val_merged['cons_ppp17_gt'] <= threshold*1.2)]
        if len(near_threshold) > 0:
            gt_poor = (near_threshold['cons_ppp17_gt'] < threshold).astype(int)
            pred_poor = (near_threshold['cons_ppp17_pred'] < threshold).astype(int)
            accuracy = (gt_poor == pred_poor).mean()
            print(f"\n  阈值 {threshold}:")
            print(f"    附近样本数: {len(near_threshold)}")
            print(f"    分类准确率: {accuracy:.4f}")
            print(f"    平均相对误差: {near_threshold['rel_error'].mean():.4f}")

    # 7. 权重影响分析
    print(f"\n【7. 权重影响分析】")
    val_merged_sorted = val_merged.sort_values('weight', ascending=False)
    top10_weight = val_merged_sorted.head(int(len(val_merged)*0.1))
    print(f"权重最高的 10% 样本:")
    print(f"  样本数: {len(top10_weight)}")
    print(f"  权重占比: {top10_weight['weight'].sum()/val_merged['weight'].sum()*100:.1f}%")
    print(f"  平均相对误差: {top10_weight['rel_error'].mean():.4f}")
    print(f"  这部分的 WMAPE 贡献: {(top10_weight['weight']*top10_weight['rel_error']).sum()/val_merged['weight'].sum():.4f}")

    return val_merged

# ===============================
# LOSO CV (优化版)
# ===============================
def evaluate_fold(train_df, val_df, config, survey_id):
    """
    修改逻辑：
    1. 不再在 CV 脚本里做 transform，全部交给 Trainer 内部完成，保证训练/预测逻辑一致。
    2. 模拟“新 Survey”环境：Survey ID 在这一折中对模型是完全不可见的。
    """
    # 1. 实例化特征工程对象
    fe = FeatureEngineer(config)
    
    # 2. 🔴 统一特征生成
    # 注意：我们只在 CV 脚本里做基础特征构建，标准化留给 Trainer 内部做，防止双重缩放
    print(f"  [FE] Processing Survey {survey_id}...")
    
    # 拟合特征工程（如教育编码器的类别等）
    fe.fit(train_df)
    train_feat = fe.transform(train_df)
    val_feat = fe.transform(val_df)

    # 3. 训练模型
    # 现在的 Trainer 会自动处理：缺失值填充、筛选特征、内部二次标准化(对线性模型)
    model = HybridModelTrainer(config)
    model.train(train_feat)

    # 4. Household 预测
    hh_pred = model.predict_household(val_feat)

    # 5. 诊断分析
    # 注意：diagnose_predictions 需要原始的 val_df 来获取真实的 cons_ppp17
    val_merged = diagnose_predictions(val_df, hh_pred, survey_id)

    # 6. 计算家庭层 WMAPE
    hh_wmape = calculate_wmape(
        val_merged['cons_ppp17_gt'].values,
        val_merged['cons_ppp17_pred'].values,
        val_merged['weight'].fillna(1.0).values
    )

    # 7. 聚合贫困率预测
    # 使用修改后的蒙特卡洛模拟逻辑
    pov_pred = model.predict_poverty(hh_pred, val_df)
    
    # 计算 GT 贫困率
    gt_rates = []
    sid = survey_id
    sub = val_df.copy()
    row = {'survey_id': sid}
    for t in config.POVERTY_THRESHOLDS:
        # 使用真实的 cons_ppp17 计算 ground truth
        poor = (sub['cons_ppp17'] < t).astype(float)
        row[f'pct_hh_below_{t:.2f}'] = np.average(poor, weights=sub['weight'].fillna(1.0))
    gt_rates_df = pd.DataFrame([row])

    # 8. 计算聚合层 wS-wMAPE
    agg_scores = []
    print(f"\n【贫困率预测对比 - Survey {sid}】")
    for t in config.POVERTY_THRESHOLDS:
        col = f"pct_hh_below_{t:.2f}"
        gt_rate = gt_rates_df[col].values[0]
        pred_rate = pov_pred[col].values[0]
        # wS-wMAPE 逻辑
        rel_err = np.abs(gt_rate - pred_rate) / np.maximum(gt_rate, 1e-6)
        agg_scores.append(rel_err)
        print(f"  阈值 {t:.2f}: GT={gt_rate:.4f}, Pred={pred_rate:.4f}, Error={rel_err:.4f}")
    
    avg_agg_wmape = np.mean(agg_scores)

    return hh_wmape, avg_agg_wmape, val_merged

# ===============================
# Main
# ===============================
if __name__=="__main__":
    config = Config()
    print("正在加载数据...")
    feat = pd.read_csv("data/raw/train_hh_features.csv")
    hh = pd.read_csv("data/raw/train_hh_gt.csv")
    data = feat.merge(hh[['survey_id','hhid','cons_ppp17']], on=['survey_id','hhid'])

    cv_results = []
    all_predictions = []

    surveys = data['survey_id'].unique()
    for sid in tqdm(surveys, desc="CV Fold"):
        train_df = data[data.survey_id!=sid].copy()
        val_df = data[data.survey_id==sid].copy()

        hh_w, agg_w, val_merged = evaluate_fold(train_df, val_df, config, sid)
        final_score = 0.1*hh_w + 0.9*agg_w

        print(f"\n{'='*80}")
        print(f"Survey {sid} 总结:")
        print(f"  - Household WMAPE: {hh_w:.5f}")
        print(f"  - Aggregate wS-wMAPE: {agg_w:.5f}")
        print(f"  - Combined Score: {final_score:.5f}")
        print(f"{'='*80}\n")

        cv_results.append({'sid':sid,'hh_w':hh_w,'agg_w':agg_w,'combined':final_score})
        all_predictions.append(val_merged)

    # 全局分析
    res_df = pd.DataFrame(cv_results)
    print("\n" + "="*80)
    print("🎯 全局分析报告")
    print("="*80)
    print(f"\n【CV 结果汇总】")
    print(f"Mean Household WMAPE: {res_df['hh_w'].mean():.5f} (std: {res_df['hh_w'].std():.5f})")
    print(f"Mean Aggregate wS-wMAPE: {res_df['agg_w'].mean():.5f} (std: {res_df['agg_w'].std():.5f})")
    print(f"Final Mean CV Score: {res_df['combined'].mean():.5f}")

    print(f"\n【各 Survey 的 Household WMAPE】")
    for _, row in res_df.iterrows():
        print(f"  Survey {row['sid']}: {row['hh_w']:.5f}")

    # 合并所有预测用于全局分析
    all_preds_df = pd.concat(all_predictions, ignore_index=True)
    print(f"\n【全局误差分布】")
    print(f"所有样本数: {len(all_preds_df)}")
    print(f"相对误差分位数:")
    for q in [0.5,0.75,0.9,0.95,0.99]:
        print(f"  {q*100:.0f}%: {all_preds_df['rel_error'].quantile(q):.4f}")

    all_preds_df.to_csv("cv_detailed_predictions.csv", index=False)
    print(f"\n详细预测结果已保存到: cv_detailed_predictions.csv")