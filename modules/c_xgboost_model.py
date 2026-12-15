import numpy as np
import pandas as pd
from xgboost import XGBClassifier, XGBRegressor
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    confusion_matrix
)
from modules.b_preprocessing import build_preprocessor


def train_xgboost(
    df,
    task,
    target,
    features,
    test_size=0.2,
    n_estimators=200,
    max_depth=6,
    learning_rate=0.05
):

    if not features:
        raise ValueError("Pilih minimal satu prediktor.")

    if target in features:
        raise ValueError("Target tidak boleh menjadi prediktor.")

    # Memisahkan fitur dan target
    data = df[features + [target]].copy()
    data = data.dropna(subset=[target])

    X = data[features]
    y = data[target]

    label_encoder = None

    # Menyiapkan target sesuai jenis analisis
    if task == "Regression":

        y = pd.to_numeric(y, errors="coerce")

        valid = y.notna() & np.isfinite(y)
        X = X.loc[valid]
        y = y.loc[valid]

        if y.nunique() < 2:
            raise ValueError(
                "Target regresi harus memiliki variasi nilai."
            )

    elif task == "Classification":

        if y.nunique() < 2:
            raise ValueError(
                "Target klasifikasi harus memiliki minimal 2 kelas."
            )

        label_encoder = LabelEncoder()
        y = label_encoder.fit_transform(y.astype(str))

        class_counts = pd.Series(y).value_counts()

        if class_counts.min() < 2:
            raise ValueError(
                "Setiap kelas membutuhkan minimal 2 observasi "
                "untuk pembagian training dan testing."
            )

    else:
        raise ValueError("Jenis analisis tidak valid.")

    if len(X) < 20:
        raise ValueError("Observasi valid minimal 20.")

    # Split data
    stratify_value = y if task == "Classification" else None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=42,
        stratify=stratify_value
    )

    # Preprocessing
    preprocessor = build_preprocessor(X_train)

    # Memilih algoritma
    if task == "Classification":

        model_algorithm = XGBClassifier(
            objective="binary:logistic" if len(np.unique(y)) == 2
                      else "multi:softprob",
            eval_metric="logloss" if len(np.unique(y)) == 2
                        else "mlogloss",
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            n_jobs=2,
            random_state=42
        )

    else:

        model_algorithm = XGBRegressor(
            objective="reg:squarederror",
            eval_metric="rmse",
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            n_jobs=2,
            random_state=42
        )

    # Pipeline preprocessing + model
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("xgb", model_algorithm)
    ])

    # Training
    model.fit(X_train, y_train)

    # Prediction
    predictions = model.predict(X_test)

    # Evaluasi
    if task == "Classification":

        metrics = {
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(
                y_test, predictions,
                average="weighted",
                zero_division=0
            ),
            "Recall": recall_score(
                y_test, predictions,
                average="weighted",
                zero_division=0
            ),
            "F1-Score": f1_score(
                y_test, predictions,
                average="weighted",
                zero_division=0
            )
        }

        actual_display = label_encoder.inverse_transform(
            np.asarray(y_test, dtype=int)
        )

        predicted_display = label_encoder.inverse_transform(
            np.asarray(predictions, dtype=int)
        )

        results = {
            "actual": actual_display,
            "predicted": predicted_display,
            "confusion_matrix": confusion_matrix(
                y_test, predictions
            ),
            "classes": label_encoder.classes_.tolist()
        }

    else:

        metrics = {
            "MAE": mean_absolute_error(y_test, predictions),
            "RMSE": np.sqrt(
                mean_squared_error(y_test, predictions)
            ),
            "R2": r2_score(y_test, predictions)
        }

        results = {
            "actual": np.asarray(y_test),
            "predicted": predictions
        }

    # Model bundle
    bundle = {
        "model": model,
        "task": task,
        "target": target,
        "features": features,
        "label_encoder": label_encoder,
        "metrics": metrics,
        # Menyimpan hasil evaluasi untuk ditampilkan kembali
        "evaluation_results": results,

        "parameters": {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "learning_rate": learning_rate
        }
    }
    return bundle, results