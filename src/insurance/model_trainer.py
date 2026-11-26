import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error,
    r2_score
)

from insurance.logger import logger


def prepare_features(df, target_col, drop_cols=None):

    logger.info("Splitting features and target")

    if drop_cols is None:
        drop_cols = []

    # Drop target and unnecessary ID columns
    cols_to_drop = [target_col] + drop_cols

    cols_to_drop = [
        c for c in cols_to_drop
        if c in df.columns
    ]

    X = df.drop(
        columns=cols_to_drop
    )

    y = df[target_col]

    logger.info(
        "Encoding categorical variables"
    )

    X = pd.get_dummies(
        X,
        drop_first=True
    )

    return X, y


def train_and_evaluate(X, y):

    logger.info(
        "Train-test split"
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    print(
        "\nTrain shape:",
        X_train.shape
    )

    print(
        "Test shape:",
        X_test.shape
    )

    # -----------------------------------------
    # Train Random Forest Regression Model
    # -----------------------------------------

    logger.info(
        "Training Random Forest Regression model"
    )

    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )

    model.fit(
        X_train,
        y_train
    )

    # -----------------------------------------
    # Predictions
    # -----------------------------------------

    logger.info(
        "Making predictions and evaluating"
    )

    y_pred = model.predict(
        X_test
    )

    # -----------------------------------------
    # Evaluation Metrics
    # -----------------------------------------

    mae = mean_absolute_error(
        y_test,
        y_pred
    )

    mse = mean_squared_error(
        y_test,
        y_pred
    )

    rmse = mse ** 0.5

    mape = mean_absolute_percentage_error(
        y_test,
        y_pred
    ) * 100

    r2 = r2_score(
        y_test,
        y_pred
    )

    # -----------------------------------------
    # Print Results
    # -----------------------------------------

    print("\n==============================")
    print("REGRESSION MODEL EVALUATION")
    print("==============================")

    print(
        f"\nMAE  : {mae:.2f}"
    )

    print(
        f"MSE  : {mse:.2f}"
    )

    print(
        f"RMSE : {rmse:.2f}"
    )

    print(
        f"MAPE : {mape:.2f} %"
    )

    print(
        f"R2   : {r2:.4f}"
    )

    print(
        "\n=============================="
    )

    return model, X_train.columns.tolist()


def save_model(
    model,
    feature_names,
    path="artifacts/models/insurance_rf_model.joblib"
):

    logger.info(
        f"Saving model artifact to: {path}"
    )

    # Ensure model directory exists
    os.makedirs(
        os.path.dirname(path),
        exist_ok=True
    )

    # Save model and feature column order
    artifact = {
        "model": model,
        "features": feature_names
    }

    joblib.dump(
        artifact,
        path
    )

    print(
        f"\nModel saved successfully at: {path}"
    )