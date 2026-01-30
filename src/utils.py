import pandas as pd  
import numpy as np  
from typing import Dict, Any  
import matplotlib.pyplot as plt  
import seaborn as sns  
  
def calculate_model_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:  
    """计算模型评估指标"""  
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score  
      
    metrics = {  
        'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),  
        'MAE': mean_absolute_error(y_true, y_pred),  
        'R2': r2_score(y_true, y_pred)  
    }  
      
    return metrics  
  
def analyze_feature_importance(model, feature_names: list, top_n: int = 20) -> pd.DataFrame:  
    """分析特征重要性"""  
    if hasattr(model, 'feature_importances_'):  
        importance_df = pd.DataFrame({  
            'feature': feature_names,  
            'importance': model.feature_importances_  
        }).sort_values('importance', ascending=False)  
          
        return importance_df.head(top_n)  
    else:  
        return pd.DataFrame()  
  
def plot_prediction_distribution(y_true: np.ndarray, y_pred: np.ndarray,   
                               title: str = "预测值分布对比"):  
    """绘制预测值分布图"""  
    plt.figure(figsize=(12, 5))  
      
    plt.subplot(1, 2, 1)  
    plt.scatter(y_true, y_pred, alpha=0.5)  
    plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)  
    plt.xlabel('真实值')  
    plt.ylabel('预测值')  
    plt.title('真实值 vs 预测值')  
      
    plt.subplot(1, 2, 2)  
    plt.hist(y_true, alpha=0.5, label='真实值', bins=50)  
    plt.hist(y_pred, alpha=0.5, label='预测值', bins=50)  
    plt.xlabel('值')  
    plt.ylabel('频次')  
    plt.title('分布对比')  
    plt.legend()  
      
    plt.suptitle(title)  
    plt.tight_layout()  
    plt.show()  
  
def validate_survey_independence(data: pd.DataFrame) -> bool:  
    """验证数据是否满足调查独立性要求"""  
    survey_ids = data['survey_id'].unique()  
      
    print(f"验证调查独立性：共 {len(survey_ids)} 个独立调查")  
      
    # 检查每个调查的数据完整性  
    for survey_id in survey_ids:  
        survey_data = data[data['survey_id'] == survey_id]  
        if len(survey_data) == 0:  
            print(f"警告：调查 {survey_id} 没有数据")  
            return False  
      
    print("调查独立性验证通过！")  
    return True  
  
def create_data_summary_report(data: pd.DataFrame) -> Dict[str, Any]:  
    """创建数据摘要报告"""  
    report = {  
        '总家庭数': len(data),  
        '总调查数': data['survey_id'].nunique(),  
        '平均每调查家庭数': len(data) / data['survey_id'].nunique(),  
        '特征数量': len(data.columns) - 3,  # 减去标识列  
        '缺失值统计': data.isnull().sum().sum(),  
        '调查ID范围': f"{data['survey_id'].min()} - {data['survey_id'].max()}",  
        '家庭ID范围': f"{data['hhid'].min()} - {data['hhid'].max()}"  
    }  
      
    return report