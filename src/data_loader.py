import pandas as pd  
import numpy as np  
import os  
from typing import Tuple, Dict  
from config.config import Config  
  
class DataLoader:  
    """数据加载器，负责加载和验证比赛数据"""  
      
    def __init__(self, config: Config):  
        self.config = config  
        self._ensure_directories()  
      
    def _ensure_directories(self):  
        """确保必要的目录存在"""  
        for dir_path in [self.config.RAW_DATA_DIR, self.config.PROCESSED_DATA_DIR,   
                        self.config.MODEL_DIR, self.config.SUBMISSION_DIR]:  
            os.makedirs(dir_path, exist_ok=True)  
      
    def load_training_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:  
        """加载训练数据"""  
        # 加载特征数据  
        features_path  = os.path.join(self.config.RAW_DATA_DIR, self.config.TRAIN_FEATURES)  
        train_features = pd.read_csv(features_path)  
          
        # 加载家庭消费标签  
        hh_gt_path  = os.path.join(self.config.RAW_DATA_DIR, self.config.TRAIN_HH_GT)  
        train_hh_gt = pd.read_csv(hh_gt_path)  
          
        # 加载贫困率标签  
        rates_gt_path  = os.path.join(self.config.RAW_DATA_DIR, self.config.TRAIN_RATES_GT)  
        train_rates_gt = pd.read_csv(rates_gt_path)  
          
        # 验证数据一致性  
        self._validate_training_data(train_features, train_hh_gt, train_rates_gt)  
          
        return train_features, train_hh_gt, train_rates_gt  
      
    def load_test_data(self) -> pd.DataFrame:  
        """加载测试数据"""  
        test_path = os.path.join(self.config.RAW_DATA_DIR, self.config.TEST_FEATURES)  
        test_features = pd.read_csv(test_path)  
        return test_features  
      
    def _validate_training_data(self, features: pd.DataFrame,   
                               hh_gt: pd.DataFrame, rates_gt: pd.DataFrame):  
        """验证训练数据的一致性"""  
        # 检查家庭标识符一致性  
        hh_merge = features.merge(hh_gt, on=['survey_id', 'hhid'], how='inner', indicator=True)  
        if len(hh_merge) != len(features):  
            raise ValueError("特征数据和家庭标签数据不匹配")  
          
        # 检查调查标识符一致性  
        survey_ids_features = set(features['survey_id'].unique())  
        survey_ids_rates = set(rates_gt['survey_id'].unique())  
          
        if survey_ids_features != survey_ids_rates:  
            raise ValueError("特征数据和贫困率数据的调查ID不匹配")  
      
    def _validate_data_columns(self, data: pd.DataFrame, data_type: str):  
        """验证数据列是否与预期一致"""  
        expected_columns = self.config.ALL_COLUMNS  
          
        if data_type == 'train':  
            # 训练数据应包含所有列  
            missing_columns = set(expected_columns) - set(data.columns)  
            if missing_columns:  
                raise ValueError(f"训练数据缺少列: {missing_columns}")  
        else:  
            # 测试数据至少应包含特征列  
            required_columns = self.config.IDENTIFIER_FEATURES + self.config.ALL_FEATURES  
            missing_columns  = set(required_columns) - set(data.columns)  
            if missing_columns:  
                raise ValueError(f"测试数据缺少列: {missing_columns}")  
          
        print(f"{data_type}数据列验证通过")  
      
    def get_survey_statistics(self, data: pd.DataFrame) -> Dict:  
        """获取数据集的统计信息"""  
        stats = {  
            'total_surveys': data['survey_id'].nunique(),  
            'total_households': len(data),  
            'avg_households_per_survey': len(data) / data['survey_id'].nunique(),  
            'surveys': data['survey_id'].unique().tolist()  
        }  
        return stats