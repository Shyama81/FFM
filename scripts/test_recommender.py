# test_recommender.py

from recommender import EventRecommender
import json # Used for pretty-printing the dictionary output

def run_recommender_tests():
    """
    A simple script to test the EventRecommender functionality.
    """
    print("--- Starting Recommender Test Script ---")

    # 1. Instantiate the recommender engine
    # It points to the directory where your artifacts are stored.
    reco_engine = EventRecommender(artifacts_dir="resources")

    # 2. Fit the engine with data from the artifacts
    # In a real application (like FastAPI), this would be done once at startup.
    reco_engine.fit()
    
    # Check if fitting was successful before proceeding
    if reco_engine.global_popularity is None:
        print("\n--- Test Failed: Recommender could not be fitted. Check for missing artifacts. ---")
        return

    print("--- Testing Recommendation Scenarios ---")

    # --- Test Case 1: A major country, likely with specific data ---
    # We expect to see mostly 'Country Popularity' recommendations.
    country_us = 'US'
    recommendations_us = reco_engine.recommend(country_iso=country_us, n=10)
    print(f"\nTop 10 recommendations for a user in '{country_us}':")
    print(json.dumps(recommendations_us, indent=2))

    # --- Test Case 2: Another country, to see if results differ ---
    # This demonstrates the contextual nature of the recommendations.
    country_de = 'DE'
    recommendations_de = reco_engine.recommend(country_iso=country_de, n=10)
    print(f"\nTop 10 recommendations for a user in '{country_de}':")
    print(json.dumps(recommendations_de, indent=2))

    # --- Test Case 3: A fictional country code to force a global fallback ---
    # We expect to see only 'Global Fallback' recommendations.
    country_xx = 'XX' 
    recommendations_xx = reco_engine.recommend(country_iso=country_xx, n=10)
    print(f"\nTop 10 recommendations for a user in '{country_xx}' (testing fallback):")
    print(json.dumps(recommendations_xx, indent=2))

    print("\n--- Recommender Test Script Finished ---")


if __name__ == "__main__":
    run_recommender_tests()
