# recommender.py

import os
import pickle
import numpy as np
import pandas as pd
import zstandard as zstd

print("Recommender module loaded.")

# Helper function to load compressed artifacts from disk
def _load_compressed_artifact(file_path):
    """Loads and de-serializes a zstd-compressed, pickled object."""
    try:
        with open(file_path, "rb") as f, zstd.ZstdDecompressor().stream_reader(f) as reader:
            return pickle.load(reader)
    except FileNotFoundError:
        print(f"ERROR: Artifact file not found at {file_path}. Cannot proceed.")
        return None
    except Exception as e:
        print(f"ERROR: Failed to load or decompress artifact at {file_path}. Error: {e}")
        return None

class EventRecommender:
    """
    A recommender system that suggests events using a tiered logic:
    1. Country-Specific Popularity (Primary)
    2. Global Popularity (Fallback)
    """
    def __init__(self, artifacts_dir="resources"):
        """Initializes the recommender by specifying the artifact directory."""
        self.artifacts_dir = artifacts_dir
        self.country_popularity = None
        self.global_popularity = None
        print("Recommender initialized. Call .fit() to load and process artifacts.")

    def fit(self):
        """
        Loads artifacts and pre-calculates all popularity scores.
        This method should be called once when the application starts.
        """
        print("\n--- Loading and fitting recommender artifacts ---")
        
        # Load the single, essential data artifact: the positive interactions DataFrame
        positive_df_path = os.path.join(self.artifacts_dir, "df_positive.pkl.zstd")
        df_positive = _load_compressed_artifact(positive_df_path)
        
        if df_positive is None:
            print("Could not load df_positive. Aborting fit.")
            return self

        # 1. Calculate Global Popularity using the robust log-transform method
        print("Calculating global event popularity...")
        global_counts = df_positive['eventName'].value_counts()
        self.global_popularity = np.log1p(global_counts).sort_values(ascending=False)

        # 2. Calculate Country-Specific Popularity
        print("Calculating country-specific event popularity...")
        country_counts = df_positive.groupby('countryISO')['eventName'].value_counts()
        log_country_pop = np.log1p(country_counts)

        # Pivot the data into a clean [country x event] matrix for easy lookup
        # Fill missing values with 0, indicating no popularity in that country
        self.country_popularity = log_country_pop.unstack(level='eventName').fillna(0)

        print("--- Recommender fitting complete. Ready to make recommendations. ---\n")
        return self

    def recommend(self, country_iso, n=10, user_id=None):
        """
        Generates recommendations using a sequential fallback strategy.

        Returns:
            list: A list of dictionaries with 'event_name', 'source', and 'score'.
                  Returns an error dictionary if not fitted.
        """
        if self.global_popularity is None:
            return [{"error": "Recommender has not been fitted. Please call .fit() first."}]

        final_recommendations = []
        recommended_events = set()
        seen_events = set()

        # Tier 1: Process Country-Specific Recommendations
        if country_iso in self.country_popularity.index:
            country_series = self.country_popularity.loc[country_iso]
            # Filter out events with a score of 0 and sort
            country_recs = country_series[country_series > 0].sort_values(ascending=False)

            for event_name, score in country_recs.items():
                if len(final_recommendations) >= n:
                    break

                if event_name not in recommended_events and event_name not in seen_events :
                    final_recommendations.append({
                        'event_name': event_name,
                        'source': 'Country Popularity',
                        'score': round(score, 4)
                    })
                    recommended_events.add(event_name)

        # Tier 2: Process Global Fallback Recommendations (if needed)
        if len(final_recommendations) < n:
            for event_name, score in self.global_popularity.items():
                if len(final_recommendations) >= n:
                    break

                if event_name not in recommended_events and event_name not in seen_events:
                    final_recommendations.append({
                        'event_name': event_name,
                        'source': 'Global Fallback',
                        'score': round(score, 4)
                    })
                    recommended_events.add(event_name)

        return final_recommendations
