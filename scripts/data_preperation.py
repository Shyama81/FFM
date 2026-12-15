# data_preparation.py

import torch
import pandas as pd
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

# --- Crucial Import ---
# Import your converter class from the file where it is defined.
from converters import CustomFFMConverter

print("Data preparation module loaded.")


def prepare_dataloaders(df, categorical_cols, batch_size=2048, device='cpu'):
    """
    Takes a clean DataFrame and orchestrates all steps to create PyTorch DataLoaders.
    It uses the CustomFFMConverter tool to handle the feature transformations.

    Args:
        df (pd.DataFrame): The input dataframe with features and a 'label' column.
        categorical_cols (list): A list of column names to be treated as categorical features.
        batch_size (int): The batch size for the DataLoaders.
        device (str or torch.device): The device to move tensors to ('cpu' or 'cuda').

    Returns:
        tuple: A tuple containing (train_loader, val_loader, test_loader, converter, num_features, num_fields).
    """
    print("--- Preparing Data for PyTorch ---")

    # Fit the converter on the ENTIRE dataset to learn all possible features
    converter = CustomFFMConverter().fit(df, feature_cols=categorical_cols)
    num_features = converter.num_features
    num_fields = converter.num_fields
    print(f"Converter fitted. Total Features: {num_features}, Total Fields: {num_fields}")

    # Split the raw DataFrame into train, validation, and test sets
    print("\nSplitting data...")
    train_val_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label'])
    train_df, val_df = train_test_split(train_val_df, test_size=0.2, random_state=42, stratify=train_val_df['label'])

    # Apply the single fitted transformation to each data split
    print("Applying consistent transformation to all data splits...")
    train_processed, f_cols, fi_cols = converter.transform(train_df)
    val_processed, _, _ = converter.transform(val_df)
    test_processed, _, _ = converter.transform(test_df)
    print("Transformation complete.")

    # Helper function to create TensorDatasets
    def create_dataset(dataframe):
        # Create tensors and move them to the specified device immediately
        feature_indices = torch.tensor(dataframe[f_cols].values, dtype=torch.long).to(device)
        field_indices = torch.tensor(dataframe[fi_cols].values, dtype=torch.long).to(device)
        labels = torch.tensor(dataframe['label'].values, dtype=torch.float32).unsqueeze(1).to(device)
        return TensorDataset(feature_indices, field_indices, labels)

    #  Create the DataLoaders
    print("Creating Tensors and DataLoaders...")
    # creating   and saving dataset object to variable 
    train_dataset = create_dataset(train_processed)
    val_dataset = create_dataset(val_processed)
    test_dataset = create_dataset(test_processed)

    train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(dataset=val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False)

    print("\n Data preparation complete. All DataLoaders are ready.")

    # Return everything needed for the training phase
    return train_loader, val_loader, test_loader, train_dataset, val_dataset, test_dataset, converter, num_features, num_fields
