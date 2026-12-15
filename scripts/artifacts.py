# artifacts.py

import os
import pickle
import torch
import zstandard as zstd

print("Artifacts module loaded.")

def _save_and_compress(data_object, file_path):
    """Helper function to pickle, compress, and save an object."""
    try:
        pickled_data = pickle.dumps(data_object)
        compressor = zstd.ZstdCompressor(level=3)
        compressed_data = compressor.compress(pickled_data)
        with open(file_path, "wb") as f:
            f.write(compressed_data)
        print(f"Successfully saved and compressed: {file_path}")
    except Exception as e:
        print(f"Error saving {file_path}: {e}")


def save_production_artifacts(
    model,
    converter,
    best_params,
    num_features,
    num_fields,
    df_with_features,
    df_positive,
    output_dir="resources"
):
    """
    Saves all necessary production artifacts to disk.

    Args:
        model (torch.nn.Module): The trained final model.
        converter (CustomFFMConverter): The fitted data converter.
        best_params (dict): The dictionary of best hyperparameters from Optuna.
        num_features (int): Total number of features from the converter.
        num_fields (int): Total number of fields from the converter.
        df_with_features (pd.DataFrame): The cleaned DataFrame with time features.
        df_positive (pd.DataFrame): The DataFrame containing only positive interactions.
        output_dir (str): The directory to save artifacts in.
    """
    print(f"\n---Starting to Create All Production Artifacts in '{output_dir}' ---")
    os.makedirs(output_dir, exist_ok=True)

    # The FFM Model Weights
    model_path = os.path.join(output_dir, 'best_ffm_model.pth')
    torch.save(model.state_dict(), model_path)
    print(f"Successfully saved model weights: {model_path}")

    # The Preprocessor/Converter
    converter_path = os.path.join(output_dir, 'ffm_converter.pkl.zstd')
    _save_and_compress(converter, converter_path)

    # The Model Metadata
    ffm_meta = {
        'num_features': num_features,
        'num_fields': num_fields,
        'embedding_dim': best_params['embedding_dim'],
        'dropout_prob': best_params.get('dropout_prob', 0.0)
    }
    meta_path = os.path.join(output_dir, 'ffm_meta.pkl.zstd')
    _save_and_compress(ffm_meta, meta_path)

    # The Positive Interactions DataFrame (For Fallbacks/Candidates)
    positive_path = os.path.join(output_dir, 'df_positive.pkl.zstd')
    _save_and_compress(df_positive, positive_path)

    # The Original Full DataFrame (For Cold-Start/Feature Fallbacks)
    original_data_path = os.path.join(output_dir, 'df_cleaned_with_features.pkl.zstd')
    _save_and_compress(df_with_features, original_data_path)

    print("\n--- All production artifacts have been created successfully! ---")
