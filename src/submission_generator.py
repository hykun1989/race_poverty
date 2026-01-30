import os
import pandas as pd
from typing import Tuple
from config.config import Config


class SubmissionGenerator:
    """提交文件生成与校验"""

    def __init__(self, config: Config):
        self.config = config

    def generate_submission_files(
        self,
        household_pred: pd.DataFrame,
        poverty_pred: pd.DataFrame,
        output_dir: str
    ) -> Tuple[str, str]:

        os.makedirs(output_dir, exist_ok=True)

        hh_path = os.path.join(output_dir, 'predicted_household_consumption.csv')
        pov_path = os.path.join(output_dir, 'predicted_poverty_distribution.csv')

        household_pred.to_csv(hh_path, index=False)
        poverty_pred.to_csv(pov_path, index=False)

        print("提交文件已生成:")
        print(f"  家庭消费预测: {hh_path}")
        print(f"  贫困率分布预测: {pov_path}")

        return hh_path, pov_path

    def validate_submission_format(
        self,
        household_file: str,
        poverty_file: str
    ):
        """严格校验提交格式（与官方模板一致）"""

        # ---------- 校验 household ----------
        hh_df = pd.read_csv(household_file)
        required_hh_cols = ['survey_id', 'hhid', 'cons_ppp17']

        if list(hh_df.columns) != required_hh_cols:
            raise ValueError(
                f"家庭消费文件列名不匹配，应为: {required_hh_cols}"
            )

        # ---------- 校验 poverty ----------
        pov_df = pd.read_csv(poverty_file)

        # ✅ 关键修复：统一两位小数
        expected_pov_cols = (
            ['survey_id'] +
            [f"pct_hh_below_{t:.2f}" for t in self.config.POVERTY_THRESHOLDS]
        )

        if list(pov_df.columns) != expected_pov_cols:
            raise ValueError(
                f"贫困率文件列名不匹配\n"
                f"期望: {expected_pov_cols}\n"
                f"实际: {list(pov_df.columns)}"
            )

        print("提交文件格式校验通过 ✅")
