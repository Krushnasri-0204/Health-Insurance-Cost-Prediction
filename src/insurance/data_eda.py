import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import math
import os

from insurance.logger import logger


# -----------------------------------------
# Visuals directory
# -----------------------------------------

VISUAL_DIR = "artifacts/data/visuals"

os.makedirs(
    VISUAL_DIR,
    exist_ok=True
)


# -----------------------------------------
# Separate Numerical and Categorical Data
# -----------------------------------------

def separate_columns(df):

    logger.info(
        "Separating numerical and categorical columns"
    )

    df_num = df.select_dtypes(
        include=np.number
    )

    df_cat = df.select_dtypes(
        exclude=np.number
    )

    print("\nNumerical Columns:")
    print(df_num.columns.tolist())

    print("\nCategorical Columns:")
    print(df_cat.columns.tolist())

    return df_num, df_cat


# -----------------------------------------
# Univariate Analysis - Numerical
# -----------------------------------------

def numerical_univariate(df_num):

    logger.info(
        "Performing numerical univariate analysis"
    )

    n_features = len(df_num.columns)

    n_cols = 3

    n_rows = math.ceil(
        n_features / n_cols
    )

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(16, 5 * n_rows)
    )

    axes = np.array(axes).flatten()

    for i, col in enumerate(df_num.columns):

        sns.histplot(
            df_num[col],
            kde=True,
            ax=axes[i]
        )

        axes[i].set_title(
            f"Distribution of {col}"
        )

    # Remove unused plots
    for j in range(
        len(df_num.columns),
        len(axes)
    ):
        fig.delaxes(axes[j])

    plt.suptitle(
        "Univariate Analysis - Numerical Variables",
        fontsize=16,
        fontweight="bold"
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            VISUAL_DIR,
            "numerical_univariate.png"
        )
    )

    plt.close()


# -----------------------------------------
# Univariate Analysis - Categorical
# -----------------------------------------

def categorical_univariate(df_cat):

    logger.info(
        "Performing categorical univariate analysis"
    )

    categorical_columns = df_cat.columns.tolist()

    n_features = len(categorical_columns)

    n_cols = 2

    n_rows = math.ceil(
        n_features / n_cols
    )

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(16, 5 * n_rows)
    )

    axes = np.array(axes).flatten()

    for i, col in enumerate(
        categorical_columns
    ):

        df_cat[col].value_counts().plot(
            kind="bar",
            ax=axes[i]
        )

        axes[i].set_title(
            f"Distribution of {col}"
        )

        axes[i].tick_params(
            axis="x",
            rotation=45
        )

    # Remove unused plots
    for j in range(
        len(categorical_columns),
        len(axes)
    ):
        fig.delaxes(axes[j])

    plt.suptitle(
        "Univariate Analysis - Categorical Variables",
        fontsize=16,
        fontweight="bold"
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            VISUAL_DIR,
            "categorical_univariate.png"
        )
    )

    plt.close()


# -----------------------------------------
# Bivariate Analysis - Numerical
# -----------------------------------------

def numerical_bivariate(df_num):

    logger.info(
        "Performing numerical bivariate analysis"
    )

    target_col = "Annual_Insurance_Cost"

    numerical_columns = [
        col
        for col in df_num.columns
        if col != target_col
    ]

    n_features = len(
        numerical_columns
    )

    n_cols = 3

    n_rows = math.ceil(
        n_features / n_cols
    )

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(16, 5 * n_rows)
    )

    axes = np.array(axes).flatten()

    for i, col in enumerate(
        numerical_columns
    ):

        sns.scatterplot(
            data=df_num,
            x=col,
            y=target_col,
            ax=axes[i]
        )

        axes[i].set_title(
            f"{col} vs {target_col}"
        )

    # Remove unused plots
    for j in range(
        len(numerical_columns),
        len(axes)
    ):
        fig.delaxes(axes[j])

    plt.suptitle(
        "Bivariate Analysis - Numerical Variables",
        fontsize=16,
        fontweight="bold"
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            VISUAL_DIR,
            "numerical_bivariate.png"
        )
    )

    plt.close()


# -----------------------------------------
# Bivariate Analysis - Categorical
# -----------------------------------------

def categorical_bivariate(df):

    logger.info(
        "Performing categorical bivariate analysis"
    )

    target_col = "Annual_Insurance_Cost"

    categorical_columns = df.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    # Remove identifier columns
    categorical_columns = [
        col
        for col in categorical_columns
        if col not in [
            "Customer_ID",
            "Customer_Reference_Code"
        ]
    ]

    n_features = len(
        categorical_columns
    )

    n_cols = 2

    n_rows = math.ceil(
        n_features / n_cols
    )

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(16, 5 * n_rows)
    )

    axes = np.array(axes).flatten()

    for i, col in enumerate(
        categorical_columns
    ):

        sns.boxplot(
            data=df,
            x=col,
            y=target_col,
            ax=axes[i]
        )

        axes[i].set_title(
            f"{col} vs {target_col}"
        )

        axes[i].tick_params(
            axis="x",
            rotation=30
        )

    # Remove unused plots
    for j in range(
        len(categorical_columns),
        len(axes)
    ):
        fig.delaxes(axes[j])

    plt.suptitle(
        "Bivariate Analysis - Categorical Variables",
        fontsize=16,
        fontweight="bold"
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            VISUAL_DIR,
            "categorical_bivariate.png"
        )
    )

    plt.close()


# -----------------------------------------
# Correlation Heatmap
# -----------------------------------------

def correlation_analysis(df_num):

    logger.info(
        "Generating correlation heatmap"
    )

    plt.figure(
        figsize=(14, 10)
    )

    correlation = df_num.corr()

    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        fmt=".2f"
    )

    plt.title(
        "Correlation Heatmap"
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            VISUAL_DIR,
            "correlation_heatmap.png"
        )
    )

    plt.close()