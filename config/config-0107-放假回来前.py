import os  
  
class Config:  
    # 数据路径  
    DATA_DIR = "data"  
    RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")  
    PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")  
    MODEL_DIR = "models"  
    SUBMISSION_DIR = "submissions"  
      
    # 数据文件名  
    TRAIN_FEATURES = "train_hh_features.csv"  
    TRAIN_HH_GT = "train_hh_gt.csv"  
    TRAIN_RATES_GT = "train_rates_gt.csv"  
    TEST_FEATURES = "test_hh_features.csv"  
      
    # 更新特征列名（基于实际数据表头）  
    IDENTIFIER_FEATURES = ['hhid', 'com', 'survey_id']  
    SAMPLING_FEATURES = ['weight', 'strata']  
      
    DEMOGRAPHIC_FEATURES = [  
        'male', 'age', 'hsize', 'num_children5', 'num_children10',   
        'num_children18', 'num_adult_female', 'num_adult_male', 'num_elderly'  
    ]  
      
    HOUSING_FEATURES = [  
        'owner', 'dweltyp', 'water', 'water_source', 'toilet',   
        'sewer', 'sanitation_source', 'elect'  
    ]  
      
    EDUCATION_EMPLOYMENT_FEATURES = [  
        'educ_max', 'employed', 'sector1d', 'any_nonagric',  
        'sworkershh', 'sfworkershh', 'share_secondary'  
    ]  
      
    GEOGRAPHIC_FEATURES = ['urban'] + [f'region{i}' for i in range(1, 8)]  
      
    # 消费特征：从100到5000，步长100，共50个特征  
    CONSUMPTION_FEATURES = [f'consumed{i}' for i in range(100, 5001, 100)]  
      
    # 公用事业支出特征  
    UTILITY_FEATURES = ['utl_exp_ppp17']  
      
    # 所有可用于建模的特征（排除标识符和抽样变量）  
    ALL_FEATURES = (DEMOGRAPHIC_FEATURES + HOUSING_FEATURES +   
                   EDUCATION_EMPLOYMENT_FEATURES + GEOGRAPHIC_FEATURES +   
                   CONSUMPTION_FEATURES + UTILITY_FEATURES)  
      
    # 完整的特征列表（包含所有列）  
    ALL_COLUMNS = (IDENTIFIER_FEATURES + SAMPLING_FEATURES +   
                   ALL_FEATURES)  
      
    # 修正贫困率阈值（基于实际数据列名，保持2位小数）  
    POVERTY_THRESHOLDS = [  
        3.17, 3.94, 4.60, 5.26, 5.88, 6.47, 7.06, 7.70, 8.40, 9.13,  
        9.87, 10.70, 11.62, 12.69, 14.03, 15.64, 17.76, 20.99, 27.37  
    ]  
      
    # 模型参数  
    RANDOM_STATE = 42  
    TEST_SIZE = 0.2