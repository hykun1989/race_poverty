"""  
贫困预测比赛解决方案包  
  
这个包包含了完整的端到端解决方案，用于世界银行贫困预测比赛。  
主要模块包括：  
- data_loader: 数据加载和验证  
- feature_engineering: 特征工程和预处理  
- model_trainer: 模型训练（符合调查独立性要求）  
- predictor: 预测器  
- submission_generator: 提交文件生成  
- utils: 工具函数  
"""  
  
__version__ = "1.0.0"  
__author__ = "Poverty Prediction Team"  
  
# 导入主要类  
from .data_loader import DataLoader  
from .feature_engineering import FeatureEngineer  
# from .model_trainer import SurveyIndependentModel  
from .model_trainer_hybrid import HybridModelTrainer
from .predictor import Predictor  
from .submission_generator import SubmissionGenerator  
  
__all__ = [  
    'DataLoader',  
    'FeatureEngineer',   
    'HybridModelTrainer',  
    'Predictor',  
    'SubmissionGenerator'  
]