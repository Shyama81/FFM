# FFM Event Recommender

An event recommendation system for app users. It trains a **Field-aware Factorization
Machine (FFM)** in PyTorch on user event logs. It also includes a popularity-based
recommender that suggests events by country and falls back to global rankings.

## Overview

The project has two parts:

1. **Training pipeline** (`main.py`): loads raw event data, cleans it, adds time-based
   features, creates negative samples, trains an FFM model to predict whether a user
   will interact with an event, evaluates it, and saves the production files.
2. **Recommender** (`recommender.py`): loads the saved interaction data and returns the
   top-N events for a country. It ranks in two tiers:
   - **Country popularity**: events ranked by log-scaled interaction counts in the user's country
   - **Global fallback**: fills any remaining slots with the most popular events worldwide

## How It Works

### 1. Data ingestion & cleaning (`pre_processing.py`)
- Loads merged event data from Redis. If it isn't there, it combines the CSV dumps in
  `resources/pinot_dump/`.
- Keeps the columns `countryISO`, `eventName`, `eventTimeStamp` and `userId`.
- Drops missing values and duplicates.
- Keeps only events whose names start with `f_`.

### 2. Feature engineering
Takes these features from the timestamp: `hour`, `day_of_week`, `day_of_month` and `month`.

### 3. Negative sampling
- Each real user–event interaction is a positive sample (`label = 1`).
- For each user, it samples events they did **not** interact with, weighted by
  popularity, as negatives (`label = 0`). The default ratio is 4 negatives per positive.

### 4. Encoding (`converters.py`, `data_preperation.py`)
- `CustomFFMConverter` maps each categorical value to a feature index and each column to
  a field index. Unseen values map to index 0.
- The data is split into train, validation and test sets (64 / 16 / 20, stratified) and
  wrapped in PyTorch `DataLoader`s.

### 5. Model (`models.py`)
A PyTorch FFM with:
- a global bias
- linear (first-order) weights for each feature
- field-aware embeddings for pairwise (second-order) feature interactions
- dropout on the embeddings

### 6. Training & evaluation (`training.py`)
- Loss: `BCEWithLogitsLoss`. Optimizer: Adam with weight decay.
- The final model trains on train + validation combined, then is evaluated on the
  held-out test set.
- Metrics: **AUC**, **Log Loss**, and **Precision / Recall / F1** at a 0.5 threshold.

### 7. Artifacts (`artifacts.py`)
Saved to `resources/`, compressed with zstd:

| File | Contents |
|------|----------|
| `best_ffm_model.pth` | Trained FFM weights |
| `ffm_converter.pkl.zstd` | Fitted feature/field encoder |
| `ffm_meta.pkl.zstd` | Model metadata (num_features, num_fields, embedding_dim, dropout) |
| `df_positive.pkl.zstd` | Positive interactions (used by the recommender) |
| `df_cleaned_with_features.pkl.zstd` | Cleaned data with time features |

## Default Hyperparameters

| Parameter | Value |
|-----------|-------|
| Batch size | 2048 |
| Learning rate | 0.001 |
| Weight decay | 1e-4 |
| Epochs | 10 |
| Embedding dim | 16 |
| Dropout | 0.4 |
| Negative ratio | 4 |

## Project Structure

    scripts/
    ├── main.py               # End-to-end training pipeline
    ├── pre_processing.py     # Loading, cleaning, features, negative sampling
    ├── data_preperation.py   # Encoding, splits, DataLoaders
    ├── converters.py         # CustomFFMConverter (feature/field indexing)
    ├── models.py             # FFM model (PyTorch)
    ├── training.py           # Training loop & evaluation
    ├── artifacts.py          # Saving compressed production artifacts
    ├── recommender.py        # Country/global popularity recommender
    ├── test_recommender.py   # Manual test script for the recommender
    ├── requirements.txt
    ├── Dockerfile
    └── docker-compose.yml
