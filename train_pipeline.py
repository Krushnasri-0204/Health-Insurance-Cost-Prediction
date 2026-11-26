import sys
import os

# Add src to Python path
sys.path.append(
    os.path.join(os.path.dirname(__file__), "src")
)

from insurance.logger import logger
from insurance.data_ingestion import load_data, clean_data
#from insurance.data_eda import run_all_eda
from insurance.model_trainer import (
    prepare_features,
    train_and_evaluate,
    save_model
)


def run_pipeline():

    logger.info("========================================")
    logger.info("Insurance Cost Prediction Pipeline Started")
    logger.info("========================================")

    # ==========================================
    # 1. Load Data
    # ==========================================

    logger.info("Step 1: Loading dataset")

    data_path = "artifacts/data/raw/health_insurance_cost_raw.csv"

    df = load_data(data_path)

    # ==========================================
    # 2. Clean Data
    # ==========================================

    logger.info("Step 2: Cleaning dataset")

    df = clean_data(df)

    # ==========================================
    # 3. Define Target
    # ==========================================

    target = "Annual_Insurance_Cost"

    logger.info(
        f"Target variable: {target}"
    )

    # ==========================================
    # 4. Run EDA
    # ==========================================

    logger.info("Step 3: Running EDA")

    '''run_all_eda(
        df,
        target_col=target
    )'''

    # ==========================================
    # 5. Prepare Features
    # ==========================================

    logger.info("Step 4: Preparing features")

    X, y = prepare_features(
        df,
        target_col=target,
        drop_cols=["Customer_ID"]
    )

    print("\nFeatures shape:", X.shape)
    print("Target shape:", y.shape)

    # ==========================================
    # 6. Train and Evaluate Model
    # ==========================================

    logger.info("Step 5: Training and evaluating model")

    model, feature_names = train_and_evaluate(
        X,
        y
    )

    # ==========================================
    # 7. Save Model
    # ==========================================

    logger.info("Step 6: Saving model")

    save_model(
        model,
        feature_names
    )

    # ==========================================
    # Pipeline Completed
    # ==========================================

    logger.info("========================================")
    logger.info("Insurance Pipeline Completed Successfully")
    logger.info("========================================")


if __name__ == "__main__":
    run_pipeline()