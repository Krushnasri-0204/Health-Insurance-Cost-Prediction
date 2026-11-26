import streamlit as st
import pandas as pd
import joblib
import os


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Health Insurance Cost Prediction",
    page_icon="🏥",
    layout="wide"
)

st.title("🏥 Health Insurance Cost Prediction")
st.write(
    "Upload a CSV file containing customer information "
    "to predict health insurance costs in bulk."
)


# ============================================================
# LOAD MODEL
# ============================================================

MODEL_PATH = "artifacts/models/insurance_rf_model.joblib"

try:
    artifact = joblib.load(MODEL_PATH)

    if isinstance(artifact, dict):
        model = artifact["model"]
        model_features = artifact.get("features", None)
    else:
        model = artifact
        model_features = None

except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()


# ============================================================
# FILE UPLOAD
# ============================================================

st.subheader("📂 Upload Insurance Dataset")

uploaded_file = st.file_uploader(
    "Choose a CSV file",
    type=["csv"]
)


# ============================================================
# IF FILE IS UPLOADED
# ============================================================

if uploaded_file is not None:

    # Read CSV
    df = pd.read_csv(uploaded_file)

    st.success("CSV file uploaded successfully!")

    # Show uploaded data
    st.subheader("📋 Uploaded Data")

    st.write(
        f"Number of Rows: **{df.shape[0]}**"
    )

    st.write(
        f"Number of Columns: **{df.shape[1]}**"
    )

    st.dataframe(
        df.head(),
        use_container_width=True
    )


    # ========================================================
    # PREDICTION BUTTON
    # ========================================================

    if st.button(
        "🚀 Predict Insurance Cost",
        type="primary"
    ):

        prediction_df = df.copy()

        # ----------------------------------------------------
        # Remove target column if present
        # ----------------------------------------------------

        target_columns = [
            "charges",
            "Charges",
            "insurance_cost",
            "Insurance_Cost"
        ]

        features_df = df.drop(
            columns=[
                col
                for col in target_columns
                if col in df.columns
            ],
            errors="ignore"
        )


        # ----------------------------------------------------
        # Remove ID columns
        # ----------------------------------------------------

        id_columns = [
            "id",
            "ID",
            "Customer_ID",
            "customer_id"
        ]

        features_df = features_df.drop(
            columns=[
                col
                for col in id_columns
                if col in features_df.columns
            ],
            errors="ignore"
        )


        # ----------------------------------------------------
        # Handle missing values
        # ----------------------------------------------------

        for col in features_df.columns:

            if pd.api.types.is_numeric_dtype(
                features_df[col]
            ):

                features_df[col] = features_df[col].fillna(
                    features_df[col].median()
                )

            else:

                mode_value = features_df[col].mode()

                if not mode_value.empty:
                    features_df[col] = features_df[col].fillna(
                        mode_value.iloc[0]
                    )
                else:
                    features_df[col] = features_df[col].fillna(
                        "unknown"
                    )


        # ----------------------------------------------------
        # Convert categorical columns
        # ----------------------------------------------------

        encoded_df = pd.get_dummies(
            features_df
        )


        # ----------------------------------------------------
        # Match training features
        # ----------------------------------------------------

        if model_features is not None:

            encoded_df = encoded_df.reindex(
                columns=model_features,
                fill_value=0
            )


        # ----------------------------------------------------
        # PREDICTION
        # ----------------------------------------------------

        try:

            predictions = model.predict(
                encoded_df
            )

        except Exception as e:

            st.error(
                f"Prediction failed: {e}"
            )

            st.stop()


        # ----------------------------------------------------
        # ADD PREDICTIONS
        # ----------------------------------------------------

        prediction_df[
            "Predicted_Insurance_Cost"
        ] = predictions.round(2)


        # ----------------------------------------------------
        # SUCCESS
        # ----------------------------------------------------

        st.success(
            "✅ Insurance cost prediction completed!"
        )


        # ====================================================
        # SUMMARY
        # ====================================================

        st.subheader("📊 Prediction Summary")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Records",
            len(prediction_df)
        )

        col2.metric(
            "Average Predicted Cost",
            f"{predictions.mean():,.2f}"
        )

        col3.metric(
            "Maximum Predicted Cost",
            f"{predictions.max():,.2f}"
        )


        # ====================================================
        # RESULTS
        # ====================================================

        st.subheader(
            "💰 Insurance Cost Predictions"
        )

        st.dataframe(
            prediction_df,
            use_container_width=True
        )


        # ====================================================
        # DOWNLOAD
        # ====================================================

        csv_data = prediction_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="📥 Download Predictions CSV",
            data=csv_data,
            file_name="insurance_cost_predictions.csv",
            mime="text/csv",
            use_container_width=True
        )


# ============================================================
# NO FILE UPLOADED
# ============================================================

else:

    st.info(
        "👆 Please upload a CSV file to start prediction."
    )