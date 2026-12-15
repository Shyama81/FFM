#converters.py

import torch

class CustomFFMConverter:
    """
    Transforms a DataFrame with categorical features into a format suitable for an FFM model,
    creating feature and field indices.
    """
    def __init__(self):
        self.field_map = {}
        self.feature_map = {}
        self.current_feature_idx = 1
        self.col_names = []
        self.num_features = 0
        self.num_fields = 0

    def fit(self, df, feature_cols):
        self.col_names = feature_cols
        self.num_fields = len(self.col_names)
        for field_idx, col_name in enumerate(self.col_names):
            self.field_map[col_name] = field_idx
            unique_values = df[col_name].astype(str).unique()
            for val in unique_values:
                feature_key = (col_name, val)
                if feature_key not in self.feature_map:
                    self.feature_map[feature_key] = self.current_feature_idx
                    self.current_feature_idx += 1
        self.num_features = self.current_feature_idx
        return self

    def transform(self, df):
        df_transformed = df.copy()
        final_feature_cols = []
        final_field_cols = []

        for col_name in self.col_names:
            field_id = self.field_map.get(col_name)
            if field_id is None: continue

            feature_col_name = f'{col_name}_feature_idx'
            field_col_name = f'{col_name}_field_idx'

            feature_ids = df_transformed[col_name].astype(str).map(
                lambda x: self.feature_map.get((col_name, x), 0)
            )

            df_transformed[feature_col_name] = feature_ids
            df_transformed[field_col_name] = field_id

            final_feature_cols.append(feature_col_name)
            final_field_cols.append(field_col_name)

        return df_transformed, final_feature_cols, final_field_cols
