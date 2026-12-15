
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import hashlib

from modules.a_data_loader import load_dataset
from modules.c_xgboost_model import train_xgboost
from modules.d_prediction import predict_new_data


st.set_page_config(
    page_title="MLab",
    page_icon="📊",
    layout="wide"
)

st.title("MLab - Machine Learning Platform")
st.write("Platform training, evaluation, dan prediction.")


# ==================================
# SESSION STATE
# ==================================
defaults = {
    "dataset": None,
    "dataset_name": None,
    "dataset_hash": None,
    "model_bundle": None,
    "training_results": None,

    # Pengaturan training
    "analysis_task": "Regression",
    "target_variable": None,
    "predictor_variables": [],
    "test_size": 0.2,
    "n_estimators": 200,
    "max_depth": 6,
    "learning_rate": 0.05,

    "new_prediction": None,
    "new_metrics": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ==================================
# SIDEBAR MENU
# ==================================

menu = st.sidebar.radio(
    "Menu",
    [
        "Upload & Training",
        "Evaluation",
        "Prediction"
    ]
)


# ==================================
# MENU 1: UPLOAD & TRAINING
# ==================================

if menu == "Upload & Training":

    st.header("Upload Dataset")

    uploaded_file = st.file_uploader(
        "Upload CSV",
        type=["csv"],
        key="dataset_upload"
    )

    # Hanya mengganti dataset jika ada upload baru
    if uploaded_file is not None:

        file_hash = hashlib.sha256(
            uploaded_file.getvalue()
        ).hexdigest()

        # Hanya memproses jika file benar-benar berbeda
        if file_hash != st.session_state.dataset_hash:
            try:
                uploaded_file.seek(0)
                df = load_dataset(uploaded_file)
                st.session_state.dataset = df
                st.session_state.dataset_name = uploaded_file.name
                st.session_state.dataset_hash = file_hash
                st.session_state.target_variable = df.columns[0]
                st.session_state.predictor_variables = []
                # Reset model hanya jika dataset diganti
                st.session_state.model_bundle = None
                st.session_state.training_results = None
            except Exception as e:
                st.error(str(e))


    # Mengambil dataset yang sudah tersimpan
    df = st.session_state.dataset

    if df is not None:

        st.success(
            f"Dataset tersedia: {st.session_state.dataset_name}"
        )

        st.subheader("Dataset Preview")
        st.dataframe(df.head(10), use_container_width=True)

        col1, col2 = st.columns(2)
        col1.metric("Observations", df.shape[0])
        col2.metric("Variables", df.shape[1])

        st.divider()

        st.subheader("Select Analysis")

        # Pilihan analisis tersimpan
        task = st.radio(
            "Pilih jenis Supervised Learning",
            ["Classification", "Regression"],
            key="analysis_task",
            horizontal=True
        )

        # Memastikan target yang tersimpan masih tersedia
        if st.session_state.target_variable not in df.columns:
            st.session_state.target_variable = df.columns[0]

        target = st.selectbox(
            "Select Target Variable",
            options=df.columns.tolist(),
            key="target_variable"
        )

        # Menghapus target dari pilihan prediktor
        feature_options = [
            c for c in df.columns if c != target
        ]

        # Mempertahankan prediktor yang masih valid
        current_features = [
            c for c in st.session_state.predictor_variables
            if c in feature_options
        ]

        st.session_state.predictor_variables = current_features

        features = st.multiselect(
            "Select Predictor Variables",
            options=feature_options,
            key="predictor_variables"
        )

        st.divider()

        st.subheader("XGBoost Parameters")

        test_size = st.slider(
            "Testing Data Proportion",
            min_value=0.1,
            max_value=0.4,
            value=st.session_state.test_size,
            key="test_size"
        )

        n_estimators = st.slider(
            "Number of Trees",
            min_value=50,
            max_value=500,
            value=st.session_state.n_estimators,
            key="n_estimators"
        )

        max_depth = st.slider(
            "Max Depth",
            min_value=2,
            max_value=10,
            value=st.session_state.max_depth,
            key="max_depth"
        )

        learning_rate = st.select_slider(
            "Learning Rate",
            options=[0.01, 0.03, 0.05, 0.1, 0.2],
            value=st.session_state.learning_rate,
            key="learning_rate"
        )

        if st.button("Train Model", type="primary"):

            if not features:
                st.error("Pilih minimal satu prediktor.")

            elif target in features:
                st.error("Target tidak boleh menjadi prediktor.")

            else:
                try:
                    with st.spinner("Training model..."):

                        bundle, results = train_xgboost(
                            df=df,
                            task=task,
                            target=target,
                            features=features,
                            test_size=test_size,
                            n_estimators=n_estimators,
                            max_depth=max_depth,
                            learning_rate=learning_rate
                        )

                        st.session_state.model_bundle = bundle
                        st.session_state.training_results = results

                    st.success("Training berhasil!")

                    st.info(
                        "Silakan buka menu Evaluation atau Prediction."
                    )

                except Exception as e:
                    st.error(f"Training gagal: {e}")


# ==================================
# MENU 2: EVALUATION
# ==================================

elif menu == "Evaluation":

    st.header("Model Evaluation")

    bundle = st.session_state.model_bundle
    results = st.session_state.training_results

    if bundle is None:

        st.warning(
            "Belum ada model. Silakan lakukan training terlebih dahulu."
        )

    else:

        st.write("Analysis:", bundle["task"])
        st.write("Target:", bundle["target"])

        metrics = bundle["metrics"]

        columns = st.columns(len(metrics))

        for col, (name, value) in zip(columns, metrics.items()):
            col.metric(name, f"{value:.4f}")

        st.divider()

        st.subheader("Evaluation Visualization")

        if bundle["task"] == "Regression":

            fig, ax = plt.subplots()

            ax.scatter(
                results["actual"],
                results["predicted"]
            )

            ax.set_xlabel("Actual")
            ax.set_ylabel("Predicted")
            ax.set_title("Actual vs Predicted")

            st.pyplot(fig)

        else:

            from sklearn.metrics import ConfusionMatrixDisplay

            fig, ax = plt.subplots()

            ConfusionMatrixDisplay(
                confusion_matrix=results["confusion_matrix"],
                display_labels=results["classes"]
            ).plot(
                ax=ax,
                cmap="Blues",
                colorbar=False
            )

            ax.set_title("Confusion Matrix")
            st.pyplot(fig)

        # Tabel hasil aktual dan prediksi
        evaluation_table = pd.DataFrame({
            "Actual": results["actual"],
            "Predicted": results["predicted"]
        })

        st.subheader("Prediction Results")
        st.dataframe(evaluation_table)

        st.download_button(
            "Download Evaluation Results",
            evaluation_table.to_csv(index=False).encode("utf-8"),
            "evaluation_results.csv",
            "text/csv"
        )

        st.divider()

        if st.button("Save Model"):

            joblib.dump(
                bundle,
                "xgboost_model.joblib"
            )

            st.success("Model berhasil disimpan.")

            with open("xgboost_model.joblib", "rb") as f:

                st.download_button(
                    "Download Model",
                    f,
                    "xgboost_model.joblib"
                )



# ==================================
# MENU PREDICTION
# ==================================

elif menu == "Prediction":

    st.header("Prediction")

    bundle = st.session_state.model_bundle

    if bundle is None:

        st.warning(
            "Belum ada model. Silakan training terlebih dahulu "
            "atau upload model tersimpan."
        )

        model_file = st.file_uploader(
            "Upload Saved Model",
            type=["joblib"],
            key="saved_model_upload"
        )

        if model_file is not None:
            try:
                bundle = joblib.load(model_file)
                st.session_state.model_bundle = bundle
                st.success("Model berhasil dimuat.")

            except Exception as e:
                st.error(f"Gagal memuat model: {e}")

    if bundle is not None:

        st.subheader("Model Information")

        col1, col2, col3 = st.columns(3)

        col1.metric("Analysis", bundle["task"])
        col2.metric("Algorithm", "XGBoost")
        col3.metric("Target", bundle["target"])

        st.write(
            "Required Predictors:",
            ", ".join(bundle["features"])
        )

        st.divider()

        st.subheader("Upload New Dataset")

        st.info(
            "Jika CSV memiliki kolom target aktual, "
            "aplikasi juga akan menghitung evaluasi pada data baru."
        )

        new_file = st.file_uploader(
            "Upload CSV for Prediction",
            type=["csv"],
            key="prediction_upload"
        )

        if new_file is not None:

            try:

                new_data = pd.read_csv(new_file)

                st.subheader("New Dataset Preview")
                st.dataframe(
                    new_data.head(),
                    use_container_width=True
                )

                if st.button(
                    "Predict",
                    type="primary"
                ):

                    result, new_metrics = predict_new_data(
                        bundle,
                        new_data
                    )

                    st.session_state.new_prediction = result
                    st.session_state.new_metrics = new_metrics

                    st.success("Prediction berhasil!")

            except Exception as e:
                st.error(f"Prediction gagal: {e}")

        # ==================================
        # PREDICTION OUTPUT
        # ==================================

        result = st.session_state.get(
            "new_prediction"
        )

        new_metrics = st.session_state.get(
            "new_metrics"
        )

        if result is not None:

            st.divider()
            st.subheader("Prediction Results")

            st.dataframe(
                result,
                use_container_width=True
            )

            st.download_button(
                "Download Prediction CSV",
                result.to_csv(index=False).encode("utf-8"),
                "prediction_results.csv",
                "text/csv"
            )

            st.divider()

            # ==================================
            # EVALUATION NEW DATA
            # ==================================

            st.subheader("Evaluation on New Data")

            if new_metrics is None:

                st.warning(
                    "Kolom target aktual tidak ditemukan. "
                    "Hasil prediksi tersedia, tetapi evaluasi "
                    "belum dapat dihitung."
                )

            elif bundle["task"] == "Regression":

                st.caption(
                    "Evaluasi berdasarkan perbandingan target aktual "
                    "dan prediksi pada dataset baru."
                )

                cols = st.columns(3)

                cols[0].metric(
                    "MAE",
                    f"{new_metrics['MAE']:.4f}"
                )

                cols[1].metric(
                    "RMSE",
                    f"{new_metrics['RMSE']:.4f}"
                )

                cols[2].metric(
                    "R²",
                    (
                        f"{new_metrics['R2']:.4f}"
                        if new_metrics["R2"] is not None
                        else "Tidak tersedia"
                    )
                )

                # Actual vs Predicted
                fig, ax = plt.subplots()

                ax.scatter(
                    result[bundle["target"]],
                    result["Prediction"]
                )

                ax.set_xlabel("Actual")
                ax.set_ylabel("Predicted")
                ax.set_title("New Data: Actual vs Predicted")

                st.pyplot(fig)

            else:

                st.caption(
                    "Evaluasi klasifikasi berdasarkan label aktual "
                    "dan hasil prediksi pada dataset baru."
                )

                cols = st.columns(4)

                cols[0].metric(
                    "Accuracy",
                    f"{new_metrics['Accuracy']:.4f}"
                )

                cols[1].metric(
                    "Precision",
                    f"{new_metrics['Precision']:.4f}"
                )

                cols[2].metric(
                    "Recall",
                    f"{new_metrics['Recall']:.4f}"
                )

                cols[3].metric(
                    "F1-Score",
                    f"{new_metrics['F1-Score']:.4f}"
                )

                from sklearn.metrics import ConfusionMatrixDisplay

                fig, ax = plt.subplots()

                ConfusionMatrixDisplay(
                    confusion_matrix=new_metrics[
                        "Confusion Matrix"
                    ],
                    display_labels=bundle[
                        "label_encoder"
                    ].classes_
                ).plot(
                    ax=ax,
                    cmap="Blues",
                    colorbar=False
                )
                ax.set_title("New Data Confusion Matrix")
                st.pyplot(fig)