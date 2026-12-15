# training.py

import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import roc_auc_score, log_loss, precision_recall_fscore_support
from torch.utils.data import DataLoader, ConcatDataset

# Import your model definition
from models import FFM

print("Training & evaluation module loaded.")


def train_final_model(
    model,
    train_loader,
    learning_rate,
    weight_decay,
    device,
    num_epochs=10
):
    """
    Trains a given model using the best hyperparameters found.

    Args:
        model (nn.Module): The model instance to be trained.
        train_loader (DataLoader): DataLoader for the training data.
        best_params (dict): Dictionary of the best hyperparameters from Optuna.
        device (torch.device): The device to run training on.
        num_epochs (int): The number of epochs for final training.

    Returns:
        nn.Module: The trained model.
    """
    print("--- Starting Final Model Training ---")

    #  Define Loss and Optimizer using best params
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay
    )

    # Training Loop
    for epoch in range(num_epochs):
        model.train()  # Set model to training mode
        total_loss = 0
        for feat_idx, field_idx, labels in train_loader:
            # Data is already on the correct device from the DataLoader
            optimizer.zero_grad()
            outputs = model(feat_idx, field_idx)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_train_loss = total_loss / len(train_loader)
        print(f"Epoch [{epoch+1}/{num_epochs}], Final Training Loss: {avg_train_loss:.4f}")

    print("\n----Final Model Training Complete! ---")
    return model


def evaluate_model(model, data_loader, device, description="Test Set"):
    """
    Evaluates the model on a given dataset and prints a performance report.

    Args:
        model (nn.Module): The trained model to evaluate.
        data_loader (DataLoader): DataLoader for the test/validation data.
        device (torch.device): The device the model is on.
        description (str): A description for the printout (e.g., "Validation Set").
    """
    print(f"\n--- Evaluating Model on the {description} ---")
    print(f"Type of data_loader's dataset: {type(data_loader.dataset)}")
    model.eval()  # Set the model to evaluation mode

    all_preds, all_labels = [], []
    with torch.no_grad():
        for feat_idx, field_idx, labels in data_loader:
            outputs = model(feat_idx, field_idx)
            preds = torch.sigmoid(outputs)
            all_preds.append(preds.cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    # Concatenate results from all batches
    all_preds = np.concatenate(all_preds).ravel()
    all_labels = np.concatenate(all_labels).ravel()

    # Calculate final metrics
    final_auc = roc_auc_score(all_labels, all_preds)
    final_log_loss = log_loss(all_labels, all_preds)

    print(f"\n--- Performance Report for {description} ---")
    print(f"  AUC:      {final_auc:.4f}")
    print(f"  Log Loss: {final_log_loss:.4f}")

    # Calculate metrics at a standard 0.5 threshold
    threshold = 0.5
    binary_preds = (all_preds >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, binary_preds, average='binary', zero_division=0
    )

    print(f"\n  Metrics at threshold {threshold}:")
    print(f"    Precision: {precision:.4f}")
    print(f"    Recall:    {recall:.4f}")
    print(f"    F1-Score:  {f1:.4f}")
