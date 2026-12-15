
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

def predict_new_data(bundle, new_data):

    features = bundle["features"]
    target = bundle["target"]
    task = bundle["task"]

    # Validasi fitur wajib
    missing = set(features) - set(new_data.columns)

    if missing:
        raise ValueError(
            f"Kolom prediktor tidak ditemukan: {list(missing)}"
        )

    X_new = new_data[features].copy()

    # Prediksi model
    raw_prediction = bundle["model"].predict(X_new)

    # Mengembalikan label asli untuk klasifikasi
    if task == "Classification":

        predictions = bundle["label_encoder"].inverse_transform(
            np.asarray(raw_prediction, dtype=int)
        )

    else:
        predictions = raw_prediction

    result = new_data.copy()
    result["Prediction"] = predictions

    # Informasi evaluasi
    evaluation = None

    # Evaluasi hanya jika target aktual tersedia
    if target in new_data.columns:

        actual = new_data[target]

        if task == "Classification":

            # Menggunakan encoder dari data training
            actual_encoded = bundle["label_encoder"].transform(
                actual.astype(str)
            )

            predicted_encoded = bundle["label_encoder"].transform(
                pd.Series(predictions).astype(str)
            )

            evaluation = {
                "Accuracy": accuracy_score(
                    actual_encoded, predicted_encoded
                ),
                "Precision": precision_score(
                    actual_encoded,
                    predicted_encoded,
                    average="weighted",
                    zero_division=0
                ),
                "Recall": recall_score(
                    actual_encoded,
                    predicted_encoded,
                    average="weighted",
                    zero_division=0
                ),
                "F1-Score": f1_score(
                    actual_encoded,
                    predicted_encoded,
                    average="weighted",
                    zero_division=0
                ),
                "Confusion Matrix": confusion_matrix(
                    actual_encoded,
                    predicted_encoded,
                    labels=np.arange(
                        len(bundle["label_encoder"].classes_)
                    )
                )
            }

        else:

            actual = pd.to_numeric(
                actual, errors="coerce"
            )

            valid = actual.notna() & np.isfinite(actual)

            if valid.sum() == 0:
                raise ValueError(
                    "Tidak ada nilai target aktual yang valid."
                )

            y_actual = actual.loc[valid].to_numpy()
            y_pred = np.asarray(predictions)[valid.to_numpy()]

            evaluation = {
                "MAE": mean_absolute_error(y_actual, y_pred),
                "RMSE": np.sqrt(
                    mean_squared_error(y_actual, y_pred)
                ),
                "R2": (
                    r2_score(y_actual, y_pred)
                    if len(y_actual) >= 2
                    and len(np.unique(y_actual)) > 1
                    else None
                )
            }

    return result, evaluation