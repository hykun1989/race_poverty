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
        self.household_models_log = {}    # 引擎 1: Log-Target (CatBoost)
        self.household_models_raw = {}    # 引擎 2: Raw-Target (CatBoost)
        self.household_models_ridge = {}  # 引擎 3: Linear (Ridge) - 新增
        self.household_scalers = {}       # 线性模型专用标准化器
        
        self.household_fill_stats = {}    # 缺失值填充统计量
        self.household_feature_cols = {}  # 记录每个 Survey 最终筛选出的特征列表
        self.residuals = {}               # 残差

    def _robust_fill_numeric(self, X: pd.DataFrame, fit_mode=True, stats=None):
        X = X.copy().astype(float)
        if fit_mode:
            stats = {}
            for col in X.columns:
                col_vals = X[col].replace([np.inf, -np.inf], np.nan)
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
                    X[col] = s["median"]
            return X, stats

    def _prepare_features_for_linear(self, df):
        """
        [还原至原始版本]：只处理列剔除和类型检查，不新增任何特征。
        """
        df = df.copy()
        
        # 1. 定义绝对不能进入模型训练的 ID、权重和目标列
        ID_AND_TARGETS = ['hhid', 'com', 'survey_id', 'weight', 'cons_ppp17', 'strata']
        
        # 2. 剔除这些列（如果存在）
        cols_to_drop = [c for c in ID_AND_TARGETS if c in df.columns]
        df = df.drop(columns=cols_to_drop)
        
        # 3. 强制转换为数值
        return df.apply(pd.to_numeric)

    def train(self, train_df: pd.DataFrame):
        print(f"\n🚀 开始执行“三引擎融合 (CatBoost x2 + Ridge) + 特征筛选”训练...")
        self.importances = []

        for sid in tqdm(train_df["survey_id"].unique(), desc="训练中"):
            sub = train_df[train_df.survey_id == sid].copy()
            y = sub["cons_ppp17"]
            
            # 1. 准备原始特征 (不含你原本没有的特征)
            X_all = self._prepare_features_for_linear(sub)
            X_all, stats = self._robust_fill_numeric(X_all, fit_mode=True)
            self.household_fill_stats[sid] = stats

            # 2. 权重手术：针对极贫群体加权
            sample_w = sub["weight"].fillna(1.0).values.copy().astype(float)
            sample_w[y < 2.15] *= 2.0  

            # ==========================================
            # 3. 🔍 自动特征选择 (Feature Selection)
            # ==========================================
            # 使用快速 CatBoost 跑一轮，找出那些重要性极低的特征（噪音）
            # print(f"  [Survey {sid}] 正在筛选特征...", end="\r")
            selector = CatBoostRegressor(iterations=200, learning_rate=0.1, depth=4, silent=True, random_seed=0)
            selector.fit(X_all, y, sample_weight=sample_w)
            
            fi = pd.DataFrame({'f': X_all.columns, 'imp': selector.get_feature_importance()})
            
            # 【策略】：
            # 保留重要性 > 0.01 的特征（剔除尾部噪音）
            # 同时强制保留基础特征（如 household size, education 等非消费列），防止误删关键指标
            
            # 识别主要特征（假设 consumed_ 开头的是细分消费项，可以被筛选）
            keep_mask = (fi['imp'] > 0.01) | (~fi['f'].str.startswith('consumed'))
            selected_cols = fi.loc[keep_mask, 'f'].tolist()
            
            # 如果筛选太狠导致特征太少，至少保留 Top 50
            if len(selected_cols) < 50:
                selected_cols = fi.sort_values('imp', ascending=False).head(50)['f'].tolist()
            
            self.household_feature_cols[sid] = selected_cols
            X = X_all[selected_cols] # ✂️ 裁剪特征矩阵
            
            # ==========================================
            # 4. 模型训练 (三引擎)
            # ==========================================

            # --- 引擎 1: Log-Target (CatBoost MAE) ---
            model_log = CatBoostRegressor(
                iterations=1200, learning_rate=0.03, depth=6, l2_leaf_reg=3,
                loss_function='MAE', random_seed=42, verbose=False
            )
            model_log.fit(X, np.log1p(y), sample_weight=sample_w)
            self.household_models_log[sid] = model_log

            # --- 引擎 2: Raw-Target (CatBoost Tweedie) ---
            model_raw = CatBoostRegressor(
                iterations=1200, learning_rate=0.02, depth=7,
                loss_function='Tweedie:variance_power=1.5', 
                random_seed=99, verbose=False
            )
            model_raw.fit(X, y, sample_weight=sample_w)
            self.household_models_raw[sid] = model_raw

            # --- 引擎 3: Ridge (Linear Regression) ---
            # 线性模型需要标准化
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            model_ridge = Ridge(alpha=5.0) # L2 正则化
            model_ridge.fit(X_scaled, y, sample_weight=sample_w)
            
            self.household_models_ridge[sid] = model_ridge
            self.household_scalers[sid] = scaler

            # 5. 融合预测 (计算残差)
            pred_log = np.expm1(model_log.predict(X))
            pred_raw = np.maximum(model_raw.predict(X), 0)
            pred_ridge = np.maximum(model_ridge.predict(X_scaled), 0)
            
            # 融合比例：Log(50%) + Raw(35%) + Ridge(15%)
            y_pred_final = 0.5 * pred_log + 0.35 * pred_raw + 0.15 * pred_ridge
            self.residuals[sid] = np.log1p(y.values) - np.log1p(y_pred_final)

            # 记录重要性
            imp = pd.DataFrame({'feature': X.columns, 'importance': model_log.get_feature_importance()})
            self.importances.append(imp)

        print("\n✅ 训练完成")
        if self.importances:
            avg_imp = pd.concat(self.importances).groupby('feature').mean().sort_values('importance', ascending=False)
            print("\n🔝 全局 Top 10 重要特征:")
            print(avg_imp.head(10))

    def predict_household(self, test_df: pd.DataFrame) -> pd.DataFrame:
        results = []
        for sid in tqdm(test_df["survey_id"].unique(), desc="Predict HH"):
            sub = test_df[test_df.survey_id == sid].copy()
            all_preds = []

            for m_sid in self.household_models_log.keys():
                # 1. 准备原始特征
                X = self._prepare_features_for_linear(sub)
                
                # 2. 填充 (使用训练集的统计量)
                X, _ = self._robust_fill_numeric(X, fit_mode=False, stats=self.household_fill_stats[m_sid])
                
                # 3. ✂️ 特征对齐 (Reindex)
                # 关键：只保留训练阶段筛选出的特征 (Selected Features)
                train_cols = self.household_feature_cols[m_sid]
                X = X.reindex(columns=train_cols, fill_value=0)
                
                # 4. 三引擎预测
                # Log Engine
                p_log = np.expm1(self.household_models_log[m_sid].predict(X))
                
                # Raw Engine
                p_raw = np.maximum(self.household_models_raw[m_sid].predict(X), 0)
                
                # Ridge Engine (需标准化)
                X_scaled = self.household_scalers[m_sid].transform(X)
                p_ridge = np.maximum(self.household_models_ridge[m_sid].predict(X_scaled), 0)
                
                # 5. 融合
                final_pred = 0.5 * p_log + 0.35 * p_raw + 0.15 * p_ridge
                all_preds.append(final_pred)
                
            y_pred = np.mean(all_preds, axis=0)
            y_pred = np.clip(y_pred, self.config.PRED_MIN_CLIP, self.config.PRED_MAX_CLIP)
            results.append(pd.DataFrame({"survey_id":sid, "hhid":sub["hhid"].values, "cons_ppp17":y_pred}))

        return pd.concat(results, ignore_index=True)

    def predict_poverty(self, hh_pred: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
        results = []
        n_sims = 250
        
        df = test_df.drop(columns=['cons_ppp17'], errors='ignore').merge(
            hh_pred[['survey_id','hhid','cons_ppp17']], on=['survey_id','hhid'], how='left', validate='one_to_one'
        )
        df['cons_ppp17'] = df['cons_ppp17'].fillna(df['cons_ppp17'].median())
            
        for sid in df['survey_id'].unique():
            sub = df[df.survey_id==sid].copy()
            if sid in self.residuals:
                train_res = self.residuals[sid]
            else:
                train_res = np.concatenate(list(self.residuals.values()))
            
            mu = sub['cons_ppp17'].values
            log_mu = np.log1p(mu)
            weights = sub['weight'].fillna(1.0).values
            weights = weights / (weights.sum()+1e-9)
            sim_rates = np.zeros((n_sims, len(self.config.POVERTY_THRESHOLDS)))
            
            for i in range(n_sims):
                scaling_factor = np.sqrt(np.maximum(log_mu, 0) / (np.median(log_mu) + 1e-9))
                noise = np.random.choice(train_res, size=len(log_mu)) * scaling_factor
                sim_log = log_mu + noise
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
            self.__dict__.update(pickle.load(f))