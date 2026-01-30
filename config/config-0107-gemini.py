"""
配置文件
包含所有模型的配置参数
"""

import os


class Config:
    """配置类"""
    
    # ==================== 基础路径配置 ====================
    DATA_DIR = "data"  
    RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")  
    PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")  
    MODEL_DIR = "models"  
    SUBMISSION_DIR = "submissions"  
    
    # ==================== 数据文件名 ====================
    TRAIN_FEATURES = "train_hh_features.csv"  
    TRAIN_HH_GT = "train_hh_gt.csv"  
    TRAIN_RATES_GT = "train_rates_gt.csv"  
    TEST_FEATURES = "test_hh_features.csv" 
    
    # ==================== 贫困阈值 ====================
    POVERTY_THRESHOLDS = [1.90, 3.20, 5.50, 21.70]
    
    # ==================== 标识特征 ====================
    IDENTIFIER_FEATURES = ['survey_id', 'hhid']
    
    # ==================== 混合模型专用配置 ====================
    # （新增部分）
    
    # Ridge回归配置 (Model A - 家庭精准预测)
    RIDGE_CONFIG = {
        'alpha': 1.0,              # L2正则化强度
        'fit_intercept': True,     # 是否拟合截距
        'random_state': 42         # 随机种子
    }
    
    # CatBoost配置 (Model B - 聚合分布预测)
    CATBOOST_CONFIG = {
        'iterations': 1000,
        'learning_rate': 0.03,
        'depth': 6,
        'loss_function': 'MAE',
        'eval_metric': 'MAPE',
        'random_seed': 42,
        'verbose': False,
        'early_stopping_rounds': 50
    }
    
    # 蒙特卡罗模拟配置
    MC_SIMULATIONS = 200           # 模拟次数
    MC_NOISE_SCALE = 0.8           # 噪声缩放因子
    
    # 样本加权配置
    USE_SAMPLE_WEIGHTING = True    # 是否使用样本加权
    
    # 交叉验证配置
    CV_WEIGHTS = (0.1, 0.9)        # (家庭, 聚合)权重
    
    # ==================== 方法 ====================
    
    def __init__(self):
        """初始化，创建必要目录"""
        self._create_directories()
    
    def _create_directories(self):
        """创建所有必要的目录"""
        dirs = [
            self.RAW_DATA_DIR,
            self.PROCESSED_DATA_DIR,
            self.MODEL_DIR,
            self.SUBMISSION_DIR
        ]
        
        for dir_path in dirs:
            os.makedirs(dir_path, exist_ok=True)
    
    def print_config_summary(self):
        """打印配置摘要"""
        print("\n" + "="*60)
        print("📋 当前配置摘要")
        print("="*60)
        print(f"\n【路径配置】")
        print(f"  原始数据目录: {self.RAW_DATA_DIR}")
        print(f"  模型保存目录: {self.MODEL_DIR}")
        print(f"  提交文件目录: {self.SUBMISSION_DIR}")
        
        print(f"\n【贫困阈值】")
        for i, t in enumerate(self.POVERTY_THRESHOLDS, 1):
            print(f"  阈值{i}: ${t:.2f}/天")
        
        print(f"\n【Ridge回归配置】")
        for k, v in self.RIDGE_CONFIG.items():
            print(f"  {k}: {v}")
        
        print(f"\n【CatBoost配置】")
        for k, v in self.CATBOOST_CONFIG.items():
            print(f"  {k}: {v}")
        
        print(f"\n【蒙特卡罗配置】")
        print(f"  模拟次数: {self.MC_SIMULATIONS}")
        print(f"  噪声缩放: {self.MC_NOISE_SCALE}")
        
        print(f"\n【交叉验证权重】")
        print(f"  家庭层面: {self.CV_WEIGHTS[0]}")
        print(f"  聚合层面: {self.CV_WEIGHTS[1]}")
        
        print("="*60 + "\n")


# ==================== 使用示例 ====================
if __name__ == "__main__":
    config = Config()
    config.print_config_summary()