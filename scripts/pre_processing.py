## pre_processing.py

import random
from collections import defaultdict
import pandas as pd
import numpy as np
from configuration.redis_config import *
print("DataProcessor module loaded.")



def combine_csv_files(input_folder, output_file):
    df_list = []

    if not os.path.exists(input_folder):
        print(f"Error: Input folder '{input_folder}' does not exist.")
        return

    all_files = os.listdir(input_folder)
    csv_files = [f for f in all_files if f.endswith('.csv')]

    if not csv_files:
        print(f"No CSV files found in '{input_folder}'.")
        return

    print(f"Found {len(csv_files)} CSV files in '{input_folder}':")
    for csv_file in csv_files:
        print(f"- {csv_file}")

    for csv_file in csv_files:
        file_path = os.path.join(input_folder, csv_file)
        try:
            df = pd.read_csv(file_path)
            df_list.append(df)
            print(f"  Successfully loaded: {csv_file}")
        except Exception as e:
            print(f"  Error loading {csv_file}: {e}")

    if df_list:
        combined_df = pd.concat(df_list, ignore_index=True)
        print("\n--- Combined DataFrame Head ---")
        print(combined_df.head())
        print(f"\nCombined DataFrame shape: {combined_df.shape}")

        try:
            combined_df.to_csv(output_file, index=False)
            print(f"\nSuccessfully combined and saved data to '{output_file}'")
        except Exception as e:
            print(f"Error saving combined data to '{output_file}': {e}")
    else:
        print("No DataFrames were loaded to combine.")


class DataProcessor:
    """
    A class to handle loading, cleaning, feature engineering, and sampling of event data.
    """
    def __init__(self, file_path, neg_ratio=4):
        """
        Initializes the processor with the file path and negative sampling ratio.

        Args:
            file_path (str): The path to the input CSV file.
            neg_ratio (int): The ratio of negative to positive samples to generate.
        """
        self.file_path = file_path
        self.neg_ratio = neg_ratio
        self.df = None
        self.processed_df = None
        self.redis_conn = connect_to_redis()

    def _load_and_clean(self):
        """Loads data from CSV and performs initial cleaning."""
        print("--- 1. Loading and Cleaning Data ---")
        try:
            df  = load_from_redis(redis_conn, "merge_data")     # merged_data from redis
            if df is None:
                df = combine_csv_files("resources/pinot_dump/",self.file_path)  # merged data by calling function if not available in redis
#            df = pd.read_csv(self.file_path)
        except FileNotFoundError:
            print(f"Error: '{self.file_path}' not found.")
            return None

        # Drop NA and duplicates
        initial_rows = df.shape[0]
        df.dropna(how='any', inplace=True)
        print(f"Dropped {initial_rows - df.shape[0]} rows with missing values.")

        df = df[['countryISO', 'eventName', 'eventTimeStamp', 'userId']]
        df['eventTimeStamp'] = pd.to_datetime(df['eventTimeStamp'], errors='coerce')
        df = df.drop_duplicates().copy()
        # Filter for 'f_' events
        df['eventName'] = df['eventName'].astype(str)
        initial_rows_before_filter = df.shape[0]
        df = df[df['eventName'].str.startswith('f_')].copy()
        print(f"Kept only 'f_' events. Dropped {initial_rows_before_filter - df.shape[0]} rows.")

        return df

    def _engineer_features(self, df):
        """Engineers time-based features from the timestamp."""
        print("--- 2. Engineering Time-Based Features ---")
        df['hour'] = df['eventTimeStamp'].dt.hour
        df['day_of_week'] = df['eventTimeStamp'].dt.dayofweek
        df['day_of_month'] = df['eventTimeStamp'].dt.day
        df['month'] = df['eventTimeStamp'].dt.month
        df = df.drop(columns=['eventTimeStamp'])
        print("Created features: hour, day_of_week, day_of_month, month.")
        return df

    def _generate_samples(self, df):
        """Generates positive and negative samples for model training."""
        print(f"--- 3. Generating Samples (Negative Ratio: {self.neg_ratio}) ---")
        # Positive samples
        df_positive = df.copy()
        df_positive['label'] = 1

        # Negative samples
        all_events = df['eventName'].unique()
        event_popularity = df['eventName'].value_counts().to_dict()
        popular_events = sorted(event_popularity, key=event_popularity.get, reverse=True)
        negative_samples = []
        user_events = defaultdict(set)
        user_context = {}

        for _, row in df.iterrows():
            user_events[row['userId']].add(row['eventName'])
            user_context[row['userId']] = {col: row[col] for col in df.columns if col != 'eventName'}

        for user in df['userId'].unique():
            interacted_events = user_events[user]
            popular_non_interacted_events = [e for e in popular_events if e not in interacted_events]
            n_positives = len(interacted_events)
            n_negatives = int(n_positives * self.neg_ratio)
            n_negatives = min(n_negatives, len(popular_non_interacted_events))

            if n_negatives > 0 and popular_non_interacted_events:
                weights = [event_popularity[e] for e in popular_non_interacted_events]
                if sum(weights) == 0:
                    sampled_events = random.sample(popular_non_interacted_events, n_negatives)
                else:
                    weights_norm = np.array(weights) / sum(weights)
                    sampled_events = np.random.choice(popular_non_interacted_events, n_negatives, replace=False, p=weights_norm)

                for event in sampled_events:
                    neg_sample = user_context[user].copy()
                    neg_sample['eventName'] = event
                    neg_sample['label'] = 0
                    negative_samples.append(neg_sample)
        df_negative = pd.DataFrame(negative_samples)
        # Combine and shuffle
        combined_df = pd.concat([df_positive, df_negative], ignore_index=True)
        combined_df = combined_df.sample(frac=1, random_state=42).reset_index(drop=True)

        print(f"Positive samples: {len(df_positive)}")
        print(f"Negative samples: {len(df_negative)}")
        print(f"Final combined dataset shape: {combined_df.shape}")

        return combined_df, df_positive

    def process(self):
        """Runs the full preprocessing pipeline and return s all necessary Dataframes """
        df_raw_cleaned = self._load_and_clean()
        if df_raw_cleaned is None:
            return None, None, None
        df_with_features = self._engineer_features(df_raw_cleaned)
        combined_df, df_positive = self._generate_samples(df_with_features)

        print("\n Preprocessing complete.")
        return combined_df, df_with_features, df_positive 


