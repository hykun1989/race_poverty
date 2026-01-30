# import pandas as pd
# import numpy as np
# from sklearn.preprocessing import MinMaxScaler

# class FeatureEngineer:
#     def __init__(self, config):
#         self.config = config
#         self.scaler = MinMaxScaler(feature_range=(-1, 1))
#         self.categorical_cols = []
#         self.rare_dict = {} # 存储每个特征的稀疏类别

#     def create_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
#         df = df.copy()
        
#         # --- 1. 家庭结构与人口压力 (Household Structure & Pressure) ---
#         if "hsize" in df.columns:
#             # 基础抚养比与成人数量
#             if "num_children18" in df.columns:
#                 df["dependency_ratio"] = df["num_children18"] / (df["hsize"] + 1e-6)
#                 df["adult_per_hh"] = df["hsize"] - df["num_children18"]
#                 # 非线性压力特征
#                 df["dep_ratio_sq"] = df["dependency_ratio"] ** 2
            
#             # 住房拥挤度：人均房间数
#             if "num_rooms" in df.columns:
#                 df["rooms_per_capita"] = df["num_rooms"] / (df["hsize"] + 1e-6)
#                 df["person_per_room"] = df["hsize"] / (df["num_rooms"] + 1e-6)

#         # --- 2. 资产财富维度 (Wealth & Asset Index) ---
#         # 整合两套资产识别关键字
#         asset_keywords = ['owns_', 'has_', 'access_', 'asset_', 'prop_']
#         asset_cols = [c for c in df.columns if any(k in c.lower() for k in asset_keywords)]
        
#         if asset_cols:
#             # 财富得分 A：简单加总（反映资产总量）
#             df['wealth_index_score'] = df[asset_cols].sum(axis=1)
#             # 财富得分 B：多样性计数（反映消费档次，更稳健）
#             df['asset_diversity'] = df[asset_cols].gt(0).sum(axis=1)
            
#             # 人均资产密度
#             if "hsize" in df.columns:
#                 df['asset_density'] = df['asset_diversity'] / (df['hsize'] + 1e-6)

#         # --- 3. 基础设施质量 (Infrastructure Quality) ---
#         infra_keywords = ['electricity', 'water', 'toilet', 'floor_material', 'roof_material', 'wall_material']
#         infra_cols = [c for c in df.columns if any(k in c.lower() for k in infra_keywords)]
#         if infra_cols:
#             # 综合生活质量指数
#             df['living_condition_idx'] = df[infra_cols].apply(lambda x: pd.factorize(x)[0]).sum(axis=1)

#         # --- 4. 💡 调查内相对地位 (Survey-Relative Status) ---
#         # 这是跨调查预测最核心的特征，因为它消除了不同调查间的币值/物价差异
#         if 'wealth_index_score' in df.columns:
#             # 相对财富排名 (0-1)
#             df['survey_wealth_rank'] = df.groupby('survey_id')['wealth_index_score'].rank(pct=True)
#             # 财富偏差值
#             df['wealth_dev_from_survey_avg'] = df['wealth_index_score'] - \
#                                               df.groupby('survey_id')['wealth_index_score'].transform('mean')
        
#         if 'asset_diversity' in df.columns:
#             # 基于多样性的相对排名
#             df['relative_asset_rank'] = df.groupby('survey_id')['asset_diversity'].rank(pct=True)

#         return df

#     # def create_interaction_features(self, df):
#     #     curr_df = df.copy()
        
#     #     # 1. 自动挖掘资产指数 (Asset Index)
#     #     # 识别特征中包含 'has_', 'own_', 'is_' 等布尔类特征并求和
#     #     asset_keywords = ['has_', 'own_', 'is_', 'utility_', 'house_']
#     #     asset_cols = [c for c in curr_df.columns if any(k in c.lower() for k in asset_keywords)]
#     #     if asset_cols:
#     #         # 假设 1 代表拥有，0 代表无
#     #         curr_df['asset_index'] = curr_df[asset_cols].sum(axis=1)
        
#     #     # 2. 类别降噪处理 (Rare Category Clipping)
#     #     cat_cols = curr_df.select_dtypes(include=['object']).columns.tolist()
#     #     self.categorical_cols = [c for c in cat_cols if c not in ["hhid", "survey_id", "cons_ppp17"]]
        
#     #     for col in self.categorical_cols:
#     #         # 统计频率
#     #         if col not in self.rare_dict:
#     #             freq = curr_df[col].value_counts(normalize=True)
#     #             self.rare_dict[col] = freq[freq < 0.02].index.tolist()
            
#     #         # 替换稀疏类别
#     #         curr_df[col] = curr_df[col].replace(self.rare_dict[col], 'rare_value')
            
#     #     # 3. 基础家庭特征比率
#     #     if 'num_children' in curr_df.columns and 'family_size' in curr_df.columns:
#     #         curr_df['dependency_ratio'] = curr_df['num_children'] / (curr_df['family_size'] + 1e-9)

#     #     return curr_df

#     def fit(self, df):
#         # 识别数值列进行缩放
#         num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
#         num_cols = [c for c in num_cols if c not in ["hhid", "cons_ppp17", "weight", "survey_rank"]]
        
#         if num_cols:
#             self.scaler.fit(df[num_cols].fillna(0))
#         return self

#     def transform(self, df):
#         curr_df = df.copy()
#         num_cols = self.scaler.feature_names_in_
#         curr_df[num_cols] = self.scaler.transform(curr_df[num_cols].fillna(0))
#         return curr_df


# ++++++++++++++++++++++++++++++
# 1月21号修改的代码
# ++++++++++++++++++++++++++++++
# import pandas as pd
# import numpy as np
# from sklearn.preprocessing import MinMaxScaler, OrdinalEncoder

# class FeatureEngineer:
#     def __init__(self, config):
#         self.config = config
#         self.scaler = MinMaxScaler(feature_range=(-1, 1))
        
#         # 定义学历编码器
#         self.educ_categories = [[
#             'Never attended', 'Incomplete Primary Education', 'Complete Primary Education', 
#             'Incomplete Secondary Education', 'Complete Secondary Education',
#             'Incomplete Tertiary Education', 'Complete Tertiary Education'
#         ]]
#         self.educ_encoder = OrdinalEncoder(categories=self.educ_categories, 
#                                            handle_unknown='use_encoded_value', 
#                                            unknown_value=-1)
#         self.target_encodings = {}
#         self.scale_cols = [] # 记录需要归一化的列

#     def create_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
#         df = df.copy()

#         # --- 1. 消费行为特征 ---
#         consumed_cols = [c for c in df.columns if c.startswith('consumed')]
#         if consumed_cols:
#             # 转换 Yes/No 为 1/0
#             temp_consumed = df[consumed_cols].apply(lambda x: x.map({'Yes': 1, 'No': 0})).fillna(0).astype(int)
            
#             # 基础特征
#             df['consumption_diversity'] = temp_consumed.sum(axis=1)
#             df['consumption_diversity_sq'] = df['consumption_diversity'] ** 2
            
#             # 分桶特征
#             n_cols = len(consumed_cols)
#             n_bins = 5
#             chunk_size = n_cols // n_bins
#             for i in range(n_bins):
#                 start = i * chunk_size
#                 end = (i + 1) * chunk_size if i < n_bins - 1 else n_cols
#                 bin_cols = consumed_cols[start:end]
#                 df[f'consumption_bin_{i}'] = temp_consumed[bin_cols].sum(axis=1)

#             # 稀缺性得分
#             item_freqs = temp_consumed.mean(axis=0)
#             item_weights = 1.0 / (item_freqs + 0.05)
#             df['consumption_rarity_score'] = temp_consumed.dot(item_weights)

#             if 'hsize' in df.columns:
#                 df['consumption_diversity_per_capita'] = df['consumption_diversity'] / (df['hsize'] + 1e-6)

#             df = df.drop(columns=consumed_cols)

#         # --- 2. 城乡特征 ---
#         if 'urban' in df.columns:
#             df['is_urban'] = df['urban'].map({'Urban': 1, 'Rural': 0}).fillna(0).astype(int)

#         # --- 3. 地理特征 (Target Encoding + Dummy) ---
#         # 如果是 transform 阶段，应用 target encoding
#         if 'strata' in df.columns and 'strata_target_enc' in self.target_encodings:
#             mean_map = self.target_encodings['strata_target_enc']
#             global_mean = self.target_encodings['global_mean']
#             df['strata_avg_cons'] = df['strata'].map(mean_map).fillna(global_mean)
        
#         # 始终生成 Dummy
#         if 'strata' in df.columns:
#             strata_dummies = pd.get_dummies(df['strata'], prefix='strata')
#             df = pd.concat([df, strata_dummies], axis=1)

#         # --- 4. 教育特征 ---
#         if 'educ_max' in df.columns:
#             df['educ_max'] = df['educ_max'].fillna('Never attended')
#             df['educ_max_encoded'] = self.educ_encoder.fit_transform(df[['educ_max']])
#             if 'is_urban' in df.columns:
#                  df['urban_x_educ'] = df['is_urban'] * df['educ_max_encoded']

#         # --- 5. 水电费特征 ---
#         if 'utl_exp_ppp17' in df.columns:
#             df['utl_exp_raw'] = df['utl_exp_ppp17'].fillna(0)
#             df['log_utl'] = np.log1p(df['utl_exp_ppp17'].fillna(0))
#             if 'hsize' in df.columns:
#                 df['utl_per_capita'] = df['utl_exp_ppp17'].fillna(0) / (df['hsize'] + 1e-6)

#         # --- 6. 人口结构 ---
#         if "hsize" in df.columns:
#             num_kids = df.get("num_children18", 0)
#             num_elder = df.get("num_elderly", 0)
#             labor_force = df["hsize"] - num_kids - num_elder
#             df["dependency_ratio_broad"] = (num_kids + num_elder) / (labor_force.clip(lower=0.5))
            
#             if "num_rooms" in df.columns:
#                 df["rooms_per_capita"] = df["num_rooms"] / (df["hsize"] + 1e-6)
            
#             if 'sworkershh' in df.columns:
#                  df['worker_ratio'] = df['sworkershh'] / (df['hsize'] + 1e-6)
#                  raw_burden = (df['hsize'] - df['sworkershh']) / (df['sworkershh'] + 0.1)
#                  df['log_non_worker_burden'] = np.log1p(raw_burden)
#                  df['non_worker_burden'] = df['log_non_worker_burden']

#         # --- 7. 资产特征 ---
#         asset_keywords = ['owns_', 'has_', 'access_', 'asset_', 'prop_']
#         asset_cols = [c for c in df.columns if any(k in c.lower() for k in asset_keywords)]
#         if asset_cols:
#             df['asset_diversity'] = df[asset_cols].apply(pd.to_numeric, errors='coerce').fillna(0).gt(0).sum(axis=1)
#             df['asset_diversity_sq'] = df['asset_diversity'] ** 2
#             if "hsize" in df.columns:
#                 df['asset_density'] = df['asset_diversity'] / (df['hsize'] + 1e-6)
#             df['survey_asset_rank'] = df.groupby('survey_id')['asset_diversity'].rank(pct=True)

#         return df

#     def fit(self, df):
#         # 1. Fit Target Encoding
#         if 'cons_ppp17' in df.columns and 'strata' in df.columns:
#             mean_enc = df.groupby('strata')['cons_ppp17'].mean()
#             self.target_encodings['strata_target_enc'] = mean_enc
#             self.target_encodings['global_mean'] = df['cons_ppp17'].mean()

#         # 2. Fit Scaler (MinMaxScaler)
#         # 排除不需要缩放的列
#         cols = df.columns.tolist()
#         exclude = ["hhid", "cons_ppp17", "weight", "survey_rank", "survey_id", "com", "strata"]
        
#         # 找出需要缩放的数值列 (float/int 且不是二值特征)
#         num_cols = df.select_dtypes(include=['float64', 'float32', 'int64', 'int32']).columns
#         self.scale_cols = [c for c in num_cols if c not in exclude and df[c].nunique() > 2]
        
#         if self.scale_cols:
#             self.scaler.fit(df[self.scale_cols].fillna(0))
            
#         return self

#     def transform(self, df):
#         curr_df = df.copy()
#         # 应用 MinMaxScaler
#         if self.scale_cols:
#             # 仅转换存在的列
#             valid_cols = [c for c in self.scale_cols if c in curr_df.columns]
#             if valid_cols:
#                 curr_df[valid_cols] = self.scaler.transform(curr_df[valid_cols].fillna(0))
#         return curr_df



# +++++++++++++++++++++++++++++
# 下面的性能达到了：  Survey 100000.0: 0.28863
#   Survey 200000.0: 0.27975
#   Survey 100000.0: 0.28863
#   Survey 200000.0: 0.27975
#   Survey 200000.0: 0.27975
#   Survey 300000.0: 0.27787
# ++++++++++++++++++++++++++++
# import pandas as pd
# import numpy as np
# from sklearn.preprocessing import StandardScaler, OrdinalEncoder

# class FeatureEngineer:
#     def __init__(self, config):
#         self.config = config
#         # 🔴 升级：使用 StandardScaler，更适合包含离群值的经济数据
#         self.scaler = StandardScaler()
        
#         self.educ_categories = [[
#             'Never attended', 'Incomplete Primary Education', 'Complete Primary Education', 
#             'Incomplete Secondary Education', 'Complete Secondary Education',
#             'Incomplete Tertiary Education', 'Complete Tertiary Education'
#         ]]
#         self.educ_encoder = OrdinalEncoder(categories=self.educ_categories, 
#                                            handle_unknown='use_encoded_value', 
#                                            unknown_value=-1)
#         self.target_encodings = {}
#         self.scale_cols = []

#     def create_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
#         df = df.copy()

#         # --- 1. 消费行为特征 (保留 v4.0 的精华) ---
#         consumed_cols = [c for c in df.columns if c.startswith('consumed')]
#         if consumed_cols:
#             temp_consumed = df[consumed_cols].apply(lambda x: x.map({'Yes': 1, 'No': 0})).fillna(0).astype(int)
            
#             df['consumption_diversity'] = temp_consumed.sum(axis=1)
#             df['consumption_diversity_sq'] = df['consumption_diversity'] ** 2
            
#             # 分桶特征
#             n_cols = len(consumed_cols)
#             n_bins = 5
#             chunk_size = n_cols // n_bins
#             for i in range(n_bins):
#                 start = i * chunk_size
#                 end = (i + 1) * chunk_size if i < n_bins - 1 else n_cols
#                 bin_cols = consumed_cols[start:end]
#                 df[f'consumption_bin_{i}'] = temp_consumed[bin_cols].sum(axis=1)

#             # 稀缺性得分
#             item_freqs = temp_consumed.mean(axis=0)
#             item_weights = 1.0 / (item_freqs + 0.05)
#             df['consumption_rarity_score'] = temp_consumed.dot(item_weights)

#             if 'hsize' in df.columns:
#                 df['consumption_diversity_per_capita'] = df['consumption_diversity'] / (df['hsize'] + 1e-6)

#             df = df.drop(columns=consumed_cols)

#         # --- 2. 城乡与地理 ---
#         if 'urban' in df.columns:
#             df['is_urban'] = df['urban'].map({'Urban': 1, 'Rural': 0}).fillna(0).astype(int)

#         # Target Encoding
#         if 'strata' in df.columns and 'strata_target_enc' in self.target_encodings:
#             mean_map = self.target_encodings['strata_target_enc']
#             global_mean = self.target_encodings['global_mean']
#             df['strata_avg_cons'] = df['strata'].map(mean_map).fillna(global_mean)
        
#         # Strata Dummy
#         if 'strata' in df.columns:
#             strata_dummies = pd.get_dummies(df['strata'], prefix='strata')
#             df = pd.concat([df, strata_dummies], axis=1)

#         # --- 3. 教育 ---
#         if 'educ_max' in df.columns:
#             df['educ_max'] = df['educ_max'].fillna('Never attended')
#             df['educ_max_encoded'] = self.educ_encoder.fit_transform(df[['educ_max']])
#             if 'is_urban' in df.columns:
#                  df['urban_x_educ'] = df['is_urban'] * df['educ_max_encoded']

#         # --- 4. 水电费 (强特征) ---
#         if 'utl_exp_ppp17' in df.columns:
#             df['utl_exp_raw'] = df['utl_exp_ppp17'].fillna(0)
#             df['log_utl'] = np.log1p(df['utl_exp_ppp17'].fillna(0))
#             if 'hsize' in df.columns:
#                 df['utl_per_capita'] = df['utl_exp_ppp17'].fillna(0) / (df['hsize'] + 1e-6)

#         # --- 5. 人口结构 ---
#         if "hsize" in df.columns:
#             num_kids = df.get("num_children18", 0)
#             num_elder = df.get("num_elderly", 0)
#             labor_force = df["hsize"] - num_kids - num_elder
#             df["dependency_ratio_broad"] = (num_kids + num_elder) / (labor_force.clip(lower=0.5))
            
#             if "num_rooms" in df.columns:
#                 df["rooms_per_capita"] = df["num_rooms"] / (df["hsize"] + 1e-6)
            
#             if 'sworkershh' in df.columns:
#                  df['worker_ratio'] = df['sworkershh'] / (df['hsize'] + 1e-6)
#                  raw_burden = (df['hsize'] - df['sworkershh']) / (df['sworkershh'] + 0.1)
#                  df['log_non_worker_burden'] = np.log1p(raw_burden)
#                  df['non_worker_burden'] = df['log_non_worker_burden']

#         # --- 6. 资产 ---
#         asset_keywords = ['owns_', 'has_', 'access_', 'asset_', 'prop_']
#         asset_cols = [c for c in df.columns if any(k in c.lower() for k in asset_keywords)]
#         if asset_cols:
#             df['asset_diversity'] = df[asset_cols].apply(pd.to_numeric, errors='coerce').fillna(0).gt(0).sum(axis=1)
#             df['asset_diversity_sq'] = df['asset_diversity'] ** 2
#             if "hsize" in df.columns:
#                 df['asset_density'] = df['asset_diversity'] / (df['hsize'] + 1e-6)
#             df['survey_asset_rank'] = df.groupby('survey_id')['asset_diversity'].rank(pct=True)

#         return df

#     def fit(self, df):
#         # 1. Target Encoding Fit
#         if 'cons_ppp17' in df.columns and 'strata' in df.columns:
#             mean_enc = df.groupby('strata')['cons_ppp17'].mean()
#             self.target_encodings['strata_target_enc'] = mean_enc
#             self.target_encodings['global_mean'] = df['cons_ppp17'].mean()

#         # 2. Scaler Fit (StandardScaler)
#         cols = df.columns.tolist()
#         exclude = ["hhid", "cons_ppp17", "weight", "survey_rank", "survey_id", "com", "strata"]
        
#         # 找出连续数值列
#         num_cols = df.select_dtypes(include=['float64', 'float32', 'int64', 'int32']).columns
#         # 排除二值特征 (nunique <= 2) 和排除列
#         self.scale_cols = [c for c in num_cols if c not in exclude and df[c].nunique() > 2]
        
#         if self.scale_cols:
#             print(f"  [FE] Standardizing {len(self.scale_cols)} features...")
#             self.scaler.fit(df[self.scale_cols].fillna(0))
            
#         return self

#     def transform(self, df):
#         curr_df = df.copy()
#         if self.scale_cols:
#             valid_cols = [c for c in self.scale_cols if c in curr_df.columns]
#             if valid_cols:
#                 curr_df[valid_cols] = self.scaler.transform(curr_df[valid_cols].fillna(0))
#         return curr_df


# ++++++++++++++++++++++++++++++++++
# 新的代码
# ++++++++++++++++++++++++++++++++++

# import pandas as pd
# import numpy as np
# from sklearn.preprocessing import StandardScaler, OrdinalEncoder

# class FeatureEngineer:
#     def __init__(self, config):
#         self.config = config
#         self.scaler = StandardScaler()
#         # 1. 严格匹配源数据的教育等级
#         self.educ_categories = [[
#             'Never attended', 
#             'Incomplete Primary Education', 'Complete Primary Education', 
#             'Incomplete Secondary Education', 'Complete Secondary Education',
#             'Incomplete Tertiary Education', 'Complete Tertiary Education'
#         ]]
#         self.educ_encoder = OrdinalEncoder(
#             categories=self.educ_categories, 
#             handle_unknown='use_encoded_value', 
#             unknown_value=-1
#         )
#         # 需要进行独热编码（One-Hot）的分类列
#         self.cat_cols = ['water_source', 'sanitation_source', 'dweltyp', 'sector1d']
#         self.scale_cols = []

#     def create_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
#         df = df.copy()

#         # --- A. 处理二值化列 (Yes/No, Male/Female, Urban/Rural) ---
#         binary_map = {
#             'Male': 1, 'Female': 0, 'Urban': 1, 'Rural': 0, 
#             'Owner': 1, 'Renter': 0, 'Access': 1, 'No access': 0, 
#             'Yes': 1, 'No': 0, 'Employed': 1, 'Not employed': 0
#         }
        
#         # 自动识别所有二进制文本列（包括 51 个 consumedXXX）
#         obj_cols = df.select_dtypes(include=['object']).columns
#         for col in obj_cols:
#             if col not in self.cat_cols and col != 'educ_max':
#                 # 尝试映射，如果列中包含 binary_map 里的键
#                 if any(val in binary_map for val in df[col].dropna().unique()):
#                     df[col] = df[col].map(binary_map).fillna(0).astype(int)

#         # --- B. 处理教育 (顺序编码) ---
#         if 'educ_max' in df.columns:
#             df['educ_max'] = df['educ_max'].fillna('Never attended')
#             df['educ_max_encoded'] = self.educ_encoder.fit_transform(df[['educ_max']])
#             # 🔴 关键：删除原始字符串列，防止被后续代码错误处理
#             df = df.drop(columns=['educ_max'])

#         # --- C. 处理分类变量 (One-Hot) ---
#         for col in self.cat_cols:
#             if col in df.columns:
#                 # 处理缺失值
#                 df[col] = df[col].fillna('MISSING')
#                 # 生成 Dummy
#                 dummies = pd.get_dummies(df[col], prefix=col, dummy_na=False)
#                 df = pd.concat([df, dummies], axis=1)
#                 # 🔴 关键：删除原始列
#                 df = df.drop(columns=[col])

#         # --- D. 处理 Strata (独热编码) ---
#         if 'strata' in df.columns:
#             strata_dummies = pd.get_dummies(df['strata'], prefix='strata')
#             df = pd.concat([df, strata_dummies], axis=1)
#             # 🔴 关键：删除原始数值列，避免模型产生多重共线性
#             df = df.drop(columns=['strata'])

#         # --- E. 消费项聚合特征 ---
#         consumed_cols = [c for c in df.columns if c.startswith('consumed')]
#         if consumed_cols:
#             df['consumption_diversity'] = df[consumed_cols].sum(axis=1)
#             # 稀缺性得分：越少人拥有的商品权重越高
#             item_freqs = df[consumed_cols].mean(axis=0)
#             item_weights = 1.0 / (item_freqs + 0.05)
#             df['consumption_rarity_score'] = df[consumed_cols].dot(item_weights)

#         # --- F. 其他特征工程 ---
#         if 'utl_exp_ppp17' in df.columns:
#             df['log_utl'] = np.log1p(df['utl_exp_ppp17'].fillna(0))
#             if 'hsize' in df.columns:
#                 df['utl_per_capita'] = df['utl_exp_ppp17'] / (df['hsize'] + 0.1)

#         return df

#     def fit(self, df):
#         # 排除非训练列
#         exclude = ["hhid", "cons_ppp17", "weight", "survey_id", "com"]
#         num_cols = df.select_dtypes(include=['number']).columns
        
#         # 只对真正的连续变量进行标准化（排除 0/1 的 Dummy 列）
#         self.scale_cols = [c for c in num_cols if c not in exclude and df[c].nunique() > 2]
        
#         if self.scale_cols:
#             self.scaler.fit(df[self.scale_cols].fillna(0))
#         return self

#     def transform(self, df):
#         curr_df = df.copy()
#         if self.scale_cols:
#             valid_cols = [c for c in self.scale_cols if c in curr_df.columns]
#             curr_df[valid_cols] = self.scaler.transform(curr_df[valid_cols].fillna(0))
#         return curr_df


# import pandas as pd
# import numpy as np
# from sklearn.preprocessing import StandardScaler, OrdinalEncoder

# class FeatureEngineer:
#     def __init__(self, config):
#         self.config = config
#         self.scaler = StandardScaler()
#         self.educ_categories = [[
#             'Never attended', 
#             'Incomplete Primary Education', 'Complete Primary Education', 
#             'Incomplete Secondary Education', 'Complete Secondary Education',
#             'Incomplete Tertiary Education', 'Complete Tertiary Education'
#         ]]
#         self.educ_encoder = OrdinalEncoder(
#             categories=self.educ_categories, 
#             handle_unknown='use_encoded_value', 
#             unknown_value=-1
#         )
#         self.cat_cols = ['water_source', 'sanitation_source', 'dweltyp', 'sector1d']
#         self.scale_cols = []

#     def create_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
#         df = df.copy()

#         # --- A. 处理二值化列 ---
#         binary_map = {
#             'Male': 1, 'Female': 0, 'Urban': 1, 'Rural': 0, 
#             'Owner': 1, 'Renter': 0, 'Access': 1, 'No access': 0, 
#             'Yes': 1, 'No': 0, 'Employed': 1, 'Not employed': 0
#         }
#         obj_cols = df.select_dtypes(include=['object']).columns
#         for col in obj_cols:
#             if col not in self.cat_cols and col != 'educ_max':
#                 if any(val in binary_map for val in df[col].dropna().unique()):
#                     df[col] = df[col].map(binary_map).fillna(0).astype(int)

#         # --- B. 处理教育 (顺序编码) ---
#         if 'educ_max' in df.columns:
#             df['educ_max'] = df['educ_max'].fillna('Never attended')
#             df['educ_max_encoded'] = self.educ_encoder.fit_transform(df[['educ_max']])
#             df = df.drop(columns=['educ_max'])

#         # --- C. 处理分类变量 (One-Hot) ---
#         for col in self.cat_cols:
#             if col in df.columns:
#                 df[col] = df[col].fillna('MISSING')
#                 dummies = pd.get_dummies(df[col], prefix=col)
#                 df = pd.concat([df, dummies], axis=1)
#                 df = df.drop(columns=[col])

#         # --- D. 🔴 关键修改：处理 Strata 和地理特征 ---
#         # 不再直接做 One-Hot，因为编号不一致。我们改为提取 Strata 的统计属性
#         if 'strata' in df.columns:
#             # 统计每个 strata 内部的人口规模、资产多样性等，让模型学习“层”的性质
#             # 注意：这些特征在 transform 阶段需要基于 survey_id 局部计算
#             df['strata_size'] = df.groupby(['survey_id', 'strata'])['hhid'].transform('count')
#             # 这种特征是“编号无关”的
#             df = df.drop(columns=['strata']) 

#         # --- E. 消费项聚合与【排名特征】 ---
#         consumed_cols = [c for c in df.columns if c.startswith('consumed')]
#         if consumed_cols:
#             df['consumption_diversity'] = df[consumed_cols].sum(axis=1)
#             # 🔴 关键：调查内排名 (解决编号不同、物价不同的核心)
#             df['consumption_rank'] = df.groupby('survey_id')['consumption_diversity'].rank(pct=True)
            
#             item_freqs = df[consumed_cols].mean(axis=0)
#             item_weights = 1.0 / (item_freqs + 0.05)
#             df['consumption_rarity_score'] = df[consumed_cols].dot(item_weights)
#             # 🔴 关键：稀缺性得分排名
#             df['rarity_rank'] = df.groupby('survey_id')['consumption_rarity_score'].rank(pct=True)

#         # --- F. 水电费与【相对支出】 ---
#         if 'utl_exp_ppp17' in df.columns:
#             # 1. 绝对值的 log（配合我们 trainer 里的 log 转换）
#             df['log_utl'] = np.log1p(df['utl_exp_ppp17'].fillna(0))
#             # 2. 🔴 调查内支出排名 (即使测试集水电费贵 10 倍，排名也稳健)
#             df['utl_rank'] = df.groupby('survey_id')['utl_exp_ppp17'].rank(pct=True)
#             # 3. 相对于该调查平均水平的倍数
#             survey_avg_utl = df.groupby('survey_id')['utl_exp_ppp17'].transform('mean')
#             df['utl_rel_mean'] = df['utl_exp_ppp17'] / (survey_avg_utl + 1e-6)

#             if 'hsize' in df.columns:
#                 df['utl_per_capita'] = df['utl_exp_ppp17'] / (df['hsize'] + 0.1)

#         return df

#     def fit(self, df):
#         # 排除非训练列
#         exclude = ["hhid", "cons_ppp17", "weight", "survey_id", "com"]
#         # 先执行一遍特征创建，确定会有哪些列
#         temp_df = self.create_interaction_features(df)
#         num_cols = temp_df.select_dtypes(include=['number']).columns
        
#         # 只对真正的连续变量进行标准化
#         self.scale_cols = [c for c in num_cols if c not in exclude and temp_df[c].nunique() > 2]
        
#         if self.scale_cols:
#             self.scaler.fit(temp_df[self.scale_cols].fillna(0))
#         return self

#     def transform(self, df):
#         curr_df = self.create_interaction_features(df)
#         if self.scale_cols:
#             # 容错处理：只转换存在的列
#             valid_cols = [c for c in self.scale_cols if c in curr_df.columns]
#             curr_df[valid_cols] = self.scaler.transform(curr_df[valid_cols].fillna(0))
#         return curr_df

# 特征工程
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OrdinalEncoder


class FeatureEngineer:
    def __init__(self, config):
        self.config = config

        # 数值标准化器（只用于连续变量）
        self.scaler = StandardScaler()

        # 教育顺序编码器（必须：fit 在训练集，transform 在验证/测试集）
        self.educ_categories = [[
            'Never attended',
            'Incomplete Primary Education', 'Complete Primary Education',
            'Incomplete Secondary Education', 'Complete Secondary Education',
            'Incomplete Tertiary Education', 'Complete Tertiary Education'
        ]]
        self.educ_encoder = OrdinalEncoder(
            categories=self.educ_categories,
            handle_unknown='use_encoded_value',
            unknown_value=-1
        )
        self.educ_fitted = False  # 🔴 新增：标记 encoder 是否已 fit

        # 分类列（one-hot）
        self.cat_cols = ['water_source', 'sanitation_source', 'dweltyp', 'sector1d']

        # scaler 要处理的列（fit 后确定）
        self.scale_cols = []

        # 🔴 训练统计信息
        self.survey_stats = {}   # 每个 survey 的统计量
        self.global_stats = {}   # 全局统计量（用于未见过 survey）

    # ------------------------------
    # 工具函数：安全构造 cut bins
    # ------------------------------
    @staticmethod
    def _make_safe_bins_from_quantiles(q_dict):
        """
        输入 q_dict: {0.2:...,0.4:...,0.6:...,0.8:...}
        输出适合 pd.cut 的 bins，确保严格递增，否则会导致 cut 出错或切分异常
        """
        q20 = float(q_dict[0.2])
        q40 = float(q_dict[0.4])
        q60 = float(q_dict[0.6])
        q80 = float(q_dict[0.8])

        # 处理分位数重复：确保严格递增
        qs = [q20, q40, q60, q80]
        safe_qs = []
        eps = 1e-6
        for i, v in enumerate(qs):
            if i == 0:
                safe_qs.append(v)
            else:
                safe_qs.append(max(v, safe_qs[-1] + eps))

        return [-np.inf, safe_qs[0], safe_qs[1], safe_qs[2], safe_qs[3], np.inf]

    def create_interaction_features(self, df: pd.DataFrame, is_train=False) -> pd.DataFrame:
        """
        特征构造主函数：
        - is_train=True：学习统计量（survey_stats/global_stats）
        - is_train=False：只使用已学到的统计量
        """
        df = df.copy()

        # ------------------------------
        # A. 二值化列映射
        # ------------------------------
        binary_map = {
            'Male': 1, 'Female': 0,
            'Urban': 1, 'Rural': 0,
            'Owner': 1, 'Renter': 0,
            'Access': 1, 'No access': 0,
            'Yes': 1, 'No': 0,
            'Employed': 1, 'Not employed': 0
        }

        obj_cols = df.select_dtypes(include=['object']).columns
        for col in obj_cols:
            if col not in self.cat_cols and col != 'educ_max':
                uniq = df[col].dropna().unique()
                if any(val in binary_map for val in uniq):
                    df[col] = df[col].map(binary_map).fillna(0).astype(int)

        # ------------------------------
        # B. 教育顺序编码（修复：训练 fit，预测 transform）
        # ------------------------------
        if 'educ_max' in df.columns:
            df['educ_max'] = df['educ_max'].fillna('Never attended')

            if is_train:
                # 🔴 训练阶段：fit + transform
                self.educ_encoder.fit(df[['educ_max']])
                self.educ_fitted = True
                df['educ_max_encoded'] = self.educ_encoder.transform(df[['educ_max']])
            else:
                # 🔴 预测/验证阶段：只 transform
                if self.educ_fitted:
                    df['educ_max_encoded'] = self.educ_encoder.transform(df[['educ_max']])
                else:
                    # 容错：如果忘记 fit，就退化成简单映射（但建议不要走到这里）
                    mapping = {cat: i for i, cat in enumerate(self.educ_categories[0])}
                    df['educ_max_encoded'] = df['educ_max'].map(mapping).fillna(-1).astype(int)

            df = df.drop(columns=['educ_max'])

        # ------------------------------
        # C. 分类变量 One-Hot
        # ------------------------------
        for col in self.cat_cols:
            if col in df.columns:
                df[col] = df[col].fillna('MISSING')
                dummies = pd.get_dummies(df[col], prefix=col)
                df = pd.concat([df, dummies], axis=1)
                df = df.drop(columns=[col])

        # ------------------------------
        # D. Strata：使用 survey 内 strata 占比映射
        # ------------------------------
        if 'strata' in df.columns:
            if is_train:
                all_strata_pcts = []
                for sid in df['survey_id'].unique():
                    mask = df['survey_id'] == sid
                    sub = df.loc[mask]

                    if sid not in self.survey_stats:
                        self.survey_stats[sid] = {}

                    strata_counts = sub.groupby('strata').size()
                    total = len(sub)
                    strata_pct_dict = (strata_counts / total).to_dict()

                    self.survey_stats[sid]['strata_pct'] = strata_pct_dict
                    all_strata_pcts.extend(list(strata_pct_dict.values()))

                # 全局平均占比（未见 survey fallback）
                self.global_stats['avg_strata_pct'] = float(np.mean(all_strata_pcts)) if all_strata_pcts else 0.0

            df['strata_pct'] = 0.0
            for sid in df['survey_id'].unique():
                mask = df['survey_id'] == sid

                if sid in self.survey_stats and 'strata_pct' in self.survey_stats[sid]:
                    pct_map = self.survey_stats[sid]['strata_pct']
                    default_val = float(pd.Series(list(pct_map.values())).median()) if len(pct_map) > 0 else 0.0
                    df.loc[mask, 'strata_pct'] = df.loc[mask, 'strata'].map(pct_map).fillna(default_val)
                else:
                    # 未见 survey：用全局平均
                    if 'avg_strata_pct' in self.global_stats:
                        df.loc[mask, 'strata_pct'] = float(self.global_stats['avg_strata_pct'])
                    else:
                        # 降级：用当前数据估计
                        sub = df.loc[mask]
                        strata_counts = sub.groupby('strata').size()
                        total = len(sub)
                        strata_pct_map = (strata_counts / total).to_dict()
                        df.loc[mask, 'strata_pct'] = df.loc[mask, 'strata'].map(strata_pct_map).fillna(0.0)

            df = df.drop(columns=['strata'])

        # ------------------------------
        # E. 消费项特征：consumption_diversity + consumption_level
        # ------------------------------
        consumed_cols = [c for c in df.columns if c.startswith('consumed')]
        if consumed_cols:
            # 原始计数：不应该标准化（后面 fit() 会排除）
            df['consumption_diversity'] = df[consumed_cols].sum(axis=1)

            if is_train:
                all_cons_div = []
                for sid in df['survey_id'].unique():
                    mask = df['survey_id'] == sid
                    sub = df.loc[mask]

                    if sid not in self.survey_stats:
                        self.survey_stats[sid] = {}

                    self.survey_stats[sid]['cons_div_quantiles'] = sub['consumption_diversity'] \
                        .quantile([0.2, 0.4, 0.6, 0.8]).to_dict()

                    all_cons_div.extend(sub['consumption_diversity'].values.tolist())

                all_cons_div = pd.Series(all_cons_div)
                self.global_stats['cons_div_quantiles'] = all_cons_div.quantile([0.2, 0.4, 0.6, 0.8]).to_dict()

            df['consumption_level'] = 0
            for sid in df['survey_id'].unique():
                mask = df['survey_id'] == sid

                if sid in self.survey_stats and 'cons_div_quantiles' in self.survey_stats[sid]:
                    q = self.survey_stats[sid]['cons_div_quantiles']
                else:
                    if 'cons_div_quantiles' in self.global_stats:
                        q = self.global_stats['cons_div_quantiles']
                    else:
                        sub = df.loc[mask]
                        q = sub['consumption_diversity'].quantile([0.2, 0.4, 0.6, 0.8]).to_dict()

                vals = df.loc[mask, 'consumption_diversity']
                bins = self._make_safe_bins_from_quantiles(q)

                df.loc[mask, 'consumption_level'] = pd.cut(
                    vals,
                    bins=bins,
                    labels=[0, 1, 2, 3, 4],
                    include_lowest=True
                ).astype(int)

            # 稀有度分数（连续值，可选是否缩放；默认保留）
            item_freqs = df[consumed_cols].mean(axis=0)
            item_weights = 1.0 / (item_freqs + 0.05)
            df['consumption_rarity_score'] = df[consumed_cols].dot(item_weights)

        # ------------------------------
        # F. 水电费特征：utl_rel_median / utl_per_capita
        # ------------------------------
        if 'utl_exp_ppp17' in df.columns:
            df['log_utl'] = np.log1p(df['utl_exp_ppp17'].fillna(0))

            if is_train:
                all_utl = []
                for sid in df['survey_id'].unique():
                    mask = df['survey_id'] == sid
                    sub = df.loc[mask]

                    if sid not in self.survey_stats:
                        self.survey_stats[sid] = {}

                    median_val = float(sub['utl_exp_ppp17'].median())
                    self.survey_stats[sid]['utl_median'] = median_val
                    all_utl.extend(sub['utl_exp_ppp17'].values.tolist())

                all_utl = pd.Series(all_utl)
                self.global_stats['utl_median'] = float(all_utl.median())

            df['utl_rel_median'] = 0.0
            for sid in df['survey_id'].unique():
                mask = df['survey_id'] == sid

                if sid in self.survey_stats and 'utl_median' in self.survey_stats[sid]:
                    median = float(self.survey_stats[sid]['utl_median'])
                else:
                    if 'utl_median' in self.global_stats:
                        median = float(self.global_stats['utl_median'])
                    else:
                        median = float(df.loc[mask, 'utl_exp_ppp17'].median())

                df.loc[mask, 'utl_rel_median'] = df.loc[mask, 'utl_exp_ppp17'] / (median + 1e-6)

            if 'hsize' in df.columns:
                df['utl_per_capita'] = df['utl_exp_ppp17'] / (df['hsize'] + 0.1)

        return df

    def fit(self, df: pd.DataFrame):
        """
        训练模式：
        - 构造特征（is_train=True）
        - 学习 scaler 的均值方差（只对连续变量）
        """
        exclude = ["hhid", "cons_ppp17", "weight", "survey_id", "com"]

        # 🔴 训练阶段构造特征 + 学习 survey_stats/global_stats
        temp_df = self.create_interaction_features(df, is_train=True)

        num_cols = temp_df.select_dtypes(include=['number']).columns

        # 🔴 关键修复：明确排除离散/计数/解释型变量，不做标准化
        discrete_features = [
            'consumption_level',       # 离散等级
            'strata_pct',              # 占比（本身已是相对量）
            'consumption_diversity'    # 计数型（避免被标准化导致诊断/解释错乱）
        ]

        # 只对连续变量进行标准化
        self.scale_cols = [
            c for c in num_cols
            if c not in exclude
            and c not in discrete_features
            and temp_df[c].nunique() > 2
        ]

        if self.scale_cols:
            self.scaler.fit(temp_df[self.scale_cols].fillna(0))

        return self

    def transform(self, df: pd.DataFrame):
        """
        预测模式：
        - 构造特征（is_train=False）
        - 使用训练好的 scaler 做 transform（只对 scale_cols）
        """
        curr_df = self.create_interaction_features(df, is_train=False)

        if self.scale_cols:
            valid_cols = [c for c in self.scale_cols if c in curr_df.columns]
            if valid_cols:
                curr_df[valid_cols] = self.scaler.transform(curr_df[valid_cols].fillna(0))

        return curr_df