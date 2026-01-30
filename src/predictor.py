import os
import pandas as pd
import joblib
import numpy as np
# from src.model_trainer import SurveyIndependentModel
from src.model_trainer_hybrid import HybridModelTrainer

class Predictor:
    def __init__(self, config):
        self.config = config
        self.model = HybridModelTrainer(config)
        self.feature_engineer = None

    def load_trained_model(self, model_dir):
        """加載訓練好的模型字典與特徵工程對象"""
        print(f"正在從 {model_dir} 加載模型...")
        # 調用 model_trainer 的加載邏輯（會加載 linear, dist, encoder, best_params 等）
        self.model.load_models(model_dir)
        
        # 加載特徵工程對象（內含 MinMaxScaler 的狀態）
        fe_path = os.path.join(model_dir, 'feature_engineer.pkl')
        if os.path.exists(fe_path):
            self.feature_engineer = joblib.load(fe_path)
            print("✅ 成功加載特徵工程對象 (包含縮放器與稀疏處理邏輯)")
        else:
            print("⚠️ 警告: 未找到特徵工程對象 pkl 文件，這可能導致量綱不一致")

    def predict(self, test_data_path, save_dir):
        """
        執行完整預測流程：
        1. 數據讀取
        2. 特徵工程 (包含稀疏類別歸類與 [-1, 1] 縮放)
        3. Household 點預測 (使用 Optuna 優化後的 Ridge)
        4. Poverty 分佈預測 (使用 CatBoost + MC 模擬 + 修正後的 scaling_factor)
        """
        os.makedirs(save_dir, exist_ok=True)
        
        print(f"正在讀取測試數據: {test_data_path}")
        test_df = pd.read_csv(test_data_path)

        # 1. 應用特徵工程
        # 注意：這裡會自動執行 handle_sparse_categories 和 MinMaxScaler.transform
        if self.feature_engineer is not None:
            print("正在應用交互特徵工程、稀疏處理與量綱縮放...")
            test_df = self.feature_engineer.create_interaction_features(test_df)

        # 2. 預測家庭消費 (使用 Ridge)
        # 這裡會自動處理跨調查的 Encoder 轉換與列對齊
        print("正在執行 Household 消費點預測 (使用最佳 Alpha Ridge)...")
        hh_pred = self.model.predict_household(test_df)
        
        # 3. 預測貧困率分佈 (使用 CatBoost + MC)
        # 這裡已經整合了 sqrt(max(..., 0)) 的安全修復
        print("正在執行 Poverty 分佈模擬 (Monte Carlo Simulation)...")
        poverty_pred = self.model.predict_poverty(hh_pred, test_df)

        # 4. 驗證結果合理性
        self.validate_predictions(hh_pred, poverty_pred)

        # 5. 保存文件
        hh_path = os.path.join(save_dir, "predicted_household_consumption.csv")
        pov_path = os.path.join(save_dir, "predicted_poverty_distribution.csv")
        
        hh_pred.to_csv(hh_path, index=False)
        poverty_pred.to_csv(pov_path, index=False)
        
        print(f"✅ 預測結果已保存至: {save_dir}")
        return hh_pred, poverty_pred

    def validate_predictions(self, hh_pred, pov_pred):
        """
        驗證預測結果的合理性
        """
        # 檢查空值
        if hh_pred['cons_ppp17'].isnull().any():
            print("❌ 警告: Household 預測值中發現空值！")
            hh_pred['cons_ppp17'] = hh_pred['cons_ppp17'].fillna(hh_pred['cons_ppp17'].median())
        
        # 檢查極值（防止 expm1 產生過大的天文數字）
        max_val = 1000 # 假設消費不可能超過 1000 (根據 PPP17 基準)
        if (hh_pred['cons_ppp17'] > max_val).any():
            num_outliers = (hh_pred['cons_ppp17'] > max_val).sum()
            print(f"⚠️ 提示: 發現 {num_outliers} 個極高消費預測值，已進行截斷處理以穩定 WMAPE")
            hh_pred['cons_ppp17'] = hh_pred['cons_ppp17'].clip(upper=max_val)

        # 檢查負值
        if (hh_pred['cons_ppp17'] < 0).any():
            print("⚠️ 警告: 發現負數預測值，已截斷為 0")
            hh_pred['cons_ppp17'] = hh_pred['cons_ppp17'].clip(lower=0)
            
        # 檢查貧困率區間 (應在 0-1 之間)
        rate_cols = [c for c in pov_pred.columns if 'pct_hh_below' in c]
        for col in rate_cols:
            if not pov_pred[col].between(0, 1).all():
                print(f"⚠️ 警告: 貧困率 {col} 超出有效範圍，執行強制歸一化")
                pov_pred[col] = pov_pred[col].clip(0, 1)

        print("📊 預測數據邏輯校驗完成。")