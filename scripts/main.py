# main.py

import torch
from torch.utils.data import DataLoader, ConcatDataset
import logging 
import os

# Import all your custom modules
from pre_processing import DataProcessor
from data_preparation import prepare_dataloaders
from models import FFM
# from tuning import run_hyperparameter_tuning # Keep commented if not using
from training import train_final_model, evaluate_model
from artifacts import save_production_artifacts

# --------------SETUP FORMAL LOGGING-------------------
LOGS_DIR = "logs"
os.makedirs(LOGS_DIR, exist_ok=True)
log_file_path = os.path.join(LOGS_DIR, "main_pipeline.log")

# Configure the logger to write to both a file and the console.
logging.basicConfig(
    level=logging.INFO, # Capture INFO level and above (INFO, WARNING, ERROR, CRITICAL)
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_file_path),
        logging.StreamHandler()
    ]
)


def main():
    """
    Main function to run the entire data processing and model training pipeline
    using a fixed set of hyperparameters, with formal logging.
    """
    # -----------------------Configuration --------------------
    logging.info("------ Configuring Project ---")
    DATA_FILE = 'resources/combined_data.csv'
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Define your fixed, baseline hyperparameters.
    BATCH_SIZE = 2048
    LEARNING_RATE = 0.001
    WEIGHT_DECAY = 1e-4 # You need to define this
    EPOCHS = 10
    EMBEDDING_DIM = 16
    DROPOUT_PROB = 0.4 # You need to define this

    logging.info(f"Using device: {DEVICE}")
    logging.info(f"Hyperparameters: Batch={BATCH_SIZE}, LR={LEARNING_RATE}, Epochs={EPOCHS}")

    # ----------------------- Data Preprocessing: Data ingestion and sampling ---------------------------
    logging.info("\n---Starting Raw Data Processing ---")
    processor = DataProcessor(file_path=DATA_FILE, neg_ratio=4)
    final_df, df_with_features, df_positive = processor.process()

    if final_df is None:
        logging.error("Data processing failed. Aborting pipeline.")
        return # Exit the function if data loading fails

    logging.info("Processed Data Overview:")
    logging.info(f"\n{final_df.head().to_string()}") # Use to_string() for clean logging
    logging.info("Label distribution:")
    logging.info(f"\n{final_df['label'].value_counts().to_string()}")

    # --------------------------------- Data Preparation for Model -------------------------------
    logging.info("\n------Preparing DataLoaders for PyTorch ---")
    categorical_cols = [col for col in final_df.columns if col != 'label']
    
    (train_loader, val_loader, test_loader, 
     train_dataset, val_dataset, test_dataset, 
     converter, num_features, num_fields) = prepare_dataloaders(
        df=final_df,
        categorical_cols=categorical_cols,
        batch_size=BATCH_SIZE,
        device=DEVICE
    )
    logging.info(f"DataLoaders are ready. Num Features: {num_features}, Num Fields: {num_fields}")


    # -------------------- Train Final Model with Fixed Hyperparameters ------------------------
    logging.info("\n---Training Final Model ---")
    final_model = FFM(
        num_features=num_features,
        num_fields=num_fields,
        embedding_dim=EMBEDDING_DIM,
        dropout_prob=DROPOUT_PROB
    ).to(DEVICE)
    
    final_train_dataset = ConcatDataset([train_dataset, val_dataset])
    final_train_loader = DataLoader(
        dataset=final_train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    trained_model = train_final_model(
        model=final_model,
        train_loader=final_train_loader,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        device=DEVICE,
        num_epochs=EPOCHS
    )

    # --------------------- Final Evaluation on the Held-Out Test Set ------------------------
    logging.info("\n---Evaluating Final Model ---")
    evaluate_model(
        model=trained_model,
        data_loader=test_loader,
        device=DEVICE,
        description="Held-Out Test Set"
    )

    # --- ----------Saving the artifacts ---------------------
    logging.info("\n-----Saving Production Artifacts ---")
    fixed_hyperparams = {
        'lr': LEARNING_RATE,
        'weight_decay': WEIGHT_DECAY,
        'embedding_dim': EMBEDDING_DIM,
        'dropout_prob': DROPOUT_PROB,
        'batch_size': BATCH_SIZE
    }
    
    save_production_artifacts(
        model=trained_model,
        converter=converter,
        best_params=fixed_hyperparams,
        num_features=num_features,
        num_fields=num_fields,
        df_with_features=df_with_features,
        df_positive=df_positive
    )
    logging.info("--- Full Pipeline Finished Successfully! ---")

if __name__ == "__main__":
    main()
