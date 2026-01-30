import numpy as np
import pandas as pd
import os
import pickle
from tqdm import tqdm
from catboost import CatBoostRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

class HybridModelTrainer:
    def __init__(self, config):
        self.config = config
        # 全局引擎
        self.global_model_log = None    # 引擎 1: Log-Target (CatBoost)
        self.global_model_raw = None    # 引擎 2: Raw-Target (Tweedie CatBoost)
        self.global_model_ridge = None  # 引擎 3: Linear (Ridge)
        self.global_scaler = None       # 线性模型专用标准化器
        
        self.global_fill_stats = None   # 全局缺失值填充统计量
        self.selected_features = None   # 经过筛选的全局特征列表
        self.global_residuals  = None    # 全局残差（用于贫困率模拟）

    def _robust_fill_numeric(self, X: pd.DataFrame, fit_mode=True, stats=None):
        X = X.copy()
        # 强制转换为浮点数处理
        X = X.select_dtypes(include=[np.number]).astype(float)
        
        if fit_mode:
            stats = {}
            for col in X.columns:
                col_vals = X[col].replace([np.inf, -np.inf], np.nan)
                # 裁剪极端异常值，防止噪声干扰
                lo = col_vals.quantile(0.01)
                hi = col_vals.quantile(0.99)
                median = col_vals.median()
                stats[col] = {"lo": lo, "hi": hi, "median": median}
                X[col] = col_vals.clip(lo, hi).fillna(median)
            return X, stats
        else:
            for col, s in stats.items():
                if col in X.columns:
                    col_vals = X[col].replace([np.inf, -np.inf], np.nan)
                    X[col] = col_vals.clip(s["lo"], s["hi"]).fillna(s["median"])
                else:
                    # 如果测试集缺列，补训练集中位数
                    X[col] = s["median"]
            return X[list(stats.keys())], stats # 保持列顺序一致

    def _prepare_features(self, df):
        """
        修正：由于 FeatureEngineer 已经处理了大部分文本，
        这里只需提取数值列并确保没有非数值残留。
        """
        df = df.copy()
        # 排除非特征列
        ID_AND_TARGETS = ['hhid', 'com', 'survey_id', 'weight', 'cons_ppp17', 'strata']
        X = df.drop(columns=[c for c in ID_AND_TARGETS if c in df.columns])
        
        # 确保所有列都是数值型，非数值转 NaN
        X = X.apply(pd.to_numeric, errors='coerce')
        return X

    def train(self, train_df: pd.DataFrame):
        print(f"\n🚀 开始执行“鲁棒性三引擎融合 (Robust Hybrid)”训练...")
        
        y = train_df["cons_ppp17"]
        X_raw = self._prepare_features(train_df)
        
        # 1. 稳健填充与统计
        X_filled, self.global_fill_stats = self._robust_fill_numeric(X_raw, fit_mode=True)
        
        # 2. 样本权重：优化低收入人群的拟合
        sample_w = train_df["weight"].fillna(1.0).values.copy().astype(float)
        sample_w[y < 2.15] *= 2.0  

        # 3. 特征筛选 (针对 CatBoost)
        print("   正在筛选重要特征...")
        selector = CatBoostRegressor(iterations=300, learning_rate=0.05, depth=6, silent=True, random_seed=42)
        selector.fit(X_filled, y, sample_weight=sample_w)
        
        fi = pd.DataFrame({'f': X_filled.columns, 'imp': selector.get_feature_importance()})
        # 核心逻辑：保留有贡献的特征，或者非消费项的基础特征
        keep_mask = (fi['imp'] > 0.01) | (~fi['f'].str.startswith('consumed'))
        self.selected_features = fi.loc[keep_mask, 'f'].tolist()
        
        X = X_filled[self.selected_features]
        print(f"   特征数筛选结果: {X.shape[1]}")

        # 4. 模型训练
        # --- 引擎 1: Log-CatBoost ---
        self.global_model_log = CatBoostRegressor(
            iterations=1500, learning_rate=0.03, depth=6, l2_leaf_reg=5,
            loss_function='MAE', random_seed=42, verbose=False
        )
        self.global_model_log.fit(X, np.log1p(y), sample_weight=sample_w)

        # --- 引擎 2: Tweedie-CatBoost (对右偏消费数据极好) ---
        self.global_model_raw = CatBoostRegressor(
            iterations=1500, learning_rate=0.02, depth=7,
            loss_function='Tweedie:variance_power=1.65', random_seed=99, verbose=False
        )
        self.global_model_raw.fit(X, y, sample_weight=sample_w)

        # --- 引擎 3: 稳健 Ridge (线性) ---
        # 关键修正：对 X 进行 log1p 转换，压缩不同 Survey 间的数值差异
        X_ridge_input = np.log1p(X.clip(lower=0)) 
        self.global_scaler = StandardScaler()
        X_scaled = self.global_scaler.fit_transform(X_ridge_input)
        
        self.global_model_ridge = Ridge(alpha=20.0) # 增大 alpha 抑制新编号带来的波动
        self.global_model_ridge.fit(X_scaled, y, sample_weight=sample_w)

        # 5. 计算残差
        p1 = np.expm1(self.global_model_log.predict(X))
        p2 = np.maximum(self.global_model_raw.predict(X), 0)
        p3 = np.maximum(self.global_model_ridge.predict(X_scaled), 0)
        
        y_pred_final = 0.45 * p1 + 0.3 * p2 + 0.25 * p3
        self.global_residuals = np.log1p(y.values) - np.log1p(y_pred_final)

    def predict_household(self, test_df: pd.DataFrame) -> pd.DataFrame:
        X_test = self._prepare_features(test_df)
        # 使用训练集的统计量进行填充和列对齐（解决编号完全不同的问题）
        X, _ = self._robust_fill_numeric(X_test, fit_mode=False, stats=self.global_fill_stats)
        
        # 只选取训练时见过的特征，如果测试集有新 strata，对应的 dummy 此时会被排除或设为默认
        X_sub = X[self.selected_features]
        
        # 预测
        p_log = np.expm1(self.global_model_log.predict(X_sub))
        p_raw = np.maximum(self.global_model_raw.predict(X_sub), 0)
        
        # Ridge 预测也要做相同的对数转换
        X_ridge_input = np.log1p(X_sub.clip(lower=0))
        X_scaled = self.global_scaler.transform(X_ridge_input)
        p_ridge = np.maximum(self.global_model_ridge.predict(X_scaled), 0)
        
        # 融合预测
        y_pred = 0.45 * p_log + 0.3 * p_raw + 0.25 * p_ridge
        
        # 安全裁剪
        y_pred = np.clip(y_pred, self.config.PRED_MIN_CLIP, self.config.PRED_MAX_CLIP)
        
        return pd.DataFrame({
            "survey_id": test_df["survey_id"].values,
            "hhid": test_df["hhid"].values,
            "cons_ppp17": y_pred
        })

    def predict_poverty(self, hh_pred: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
        """基于全局残差的蒙特卡洛模拟预测贫困率"""
        results = []
        n_sims = 300 
        df = test_df.copy()
        # 确保消费预测按 hhid 挂载
        if 'cons_ppp17' in df.columns: df = df.drop(columns=['cons_ppp17'])
        df = df.merge(hh_pred[['hhid','cons_ppp17']], on='hhid', how='left')
            
        for sid in df['survey_id'].unique():
            sub = df[df.survey_id==sid].copy()
            mu = sub['cons_ppp17'].values
            log_mu = np.log1p(mu)
            weights = sub['weight'].fillna(1.0).values
            weights = weights / (weights.sum() + 1e-9)
            
            sim_rates = np.zeros((n_sims, len(self.config.POVERTY_THRESHOLDS)))
            
            for i in range(n_sims):
                # 从训练集的残差池中随机抽样
                noise = np.random.choice(self.global_residuals, size=len(log_mu))
                sim_log = log_mu + noise * 0.9  # 略微收缩噪音增加稳定性
                sim_cons = np.expm1(sim_log)
                for j, t in enumerate(self.config.POVERTY_THRESHOLDS):
                    sim_rates[i,j] = np.sum((sim_cons < t) * weights)
            
            avg_rates = sim_rates.mean(axis=0)
            row = {'survey_id': sid}
            for j, t in enumerate(self.config.POVERTY_THRESHOLDS):
                row[f'pct_hh_below_{t:.2f}'] = avg_rates[j]
            results.append(row)
            
        return pd.DataFrame(results)

    def save_models(self, path:str):
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, "hybrid_models.pkl"), "wb") as f:
            pickle.dump(self.__dict__, f)

    def load_models(self, path:str):
        with open(os.path.join(path, "hybrid_models.pkl"), "rb") as f:
            state = pickle.load(f)
            self.__dict__.update(state)