
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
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


def run_random_forest(
    df,
    target,
    features,
    task="Klasifikasi",
    test_size=0.2,
    n_estimators=100,
    max_depth=None,
    random_state=42
):

    # Validasi data
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Data harus berupa DataFrame.")

    if target not in df.columns:
        raise ValueError("Variabel target tidak ditemukan.")

    if not features:
        raise ValueError("Pilih minimal satu variabel prediktor.")

    if target in features:
        raise ValueError("Target tidak boleh menjadi prediktor.")

    if not all(col in df.columns for col in features):
        raise ValueError("Ada variabel prediktor yang tidak ditemukan.")

    if not 0 < test_size < 1:
        raise ValueError("test_size harus di antara 0 dan 1.")

    if n_estimators < 1:
        raise ValueError("n_estimators minimal 1.")

    # Mengambil data dan menghapus target kosong
    data = df[features + [target]].copy()
    data = data.dropna(subset=[target])

    X = data[features]
    y = data[target]

    # Menyiapkan target
    if task == "Regresi":
        y = pd.to_numeric(y, errors="raise")
    elif task != "Klasifikasi":
        raise ValueError("Task harus Klasifikasi atau Regresi.")

    if len(data) < 2:
        raise ValueError("Data terlalu sedikit untuk dibagi.")

    # Identifikasi tipe prediktor
    numeric_features = X.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_features = [
        col for col in features
        if col not in numeric_features
    ]

    # Preprocessing variabel numerik
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ])

    # Preprocessing variabel kategorik
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    transformers = []

    if numeric_features:
        transformers.append(
            ("num", numeric_transformer, numeric_features)
        )

    if categorical_features:
        transformers.append(
            ("cat", categorical_transformer, categorical_features)
        )

    preprocessor = ColumnTransformer(
        transformers=transformers
    )

    # Pembagian data training dan testing
    stratify = None

    if task == "Klasifikasi":
        counts = y.value_counts()
        n_test = int(np.ceil(len(y) * test_size))
        n_train = len(y) - n_test

        if (
            len(counts) > 1
            and counts.min() >= 2
            and n_test >= len(counts)
            and n_train >= len(counts)
        ):
            stratify = y

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify
    )

    # Menentukan algoritma Random Forest
    if task == "Klasifikasi":
        estimator = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state
        )
    else:
        estimator = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state
        )

    # Membuat pipeline
    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", estimator)
    ])

    # Training dan prediksi
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # Menghitung evaluasi
    if task == "Klasifikasi":
        metrics = {
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(
                y_test, y_pred, average="macro", zero_division=0
            ),
            "Recall": recall_score(
                y_test, y_pred, average="macro", zero_division=0
            ),
            "F1-Score": f1_score(
                y_test, y_pred, average="macro", zero_division=0
            )
        }

        labels = model.named_steps["model"].classes_

        cm = confusion_matrix(
            y_test,
            y_pred,
            labels=labels
        )

    else:
        metrics = {
            "MAE": mean_absolute_error(y_test, y_pred),
            "RMSE": np.sqrt(mean_squared_error(y_test, y_pred)),
            "R2": r2_score(y_test, y_pred)
        }

        cm = None
        labels = None

    # Mengambil feature importance
    importance = model.named_steps["model"].feature_importances_

    feature_names = model.named_steps[
        "preprocessor"
    ].get_feature_names_out()

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importance
    }).sort_values(
        by="Importance",
        ascending=False
    ).reset_index(drop=True)

    # Membuat tabel hasil prediksi
    predictions = pd.DataFrame({
        "Actual": np.array(y_test),
        "Predicted": np.array(y_pred)
    }, index=y_test.index)

    return {
        "model": model,
        "metrics": metrics,
        "predictions": predictions,
        "importance": importance_df,
        "confusion_matrix": cm,
        "confusion_labels": labels,
        "task": task,
        "features": features,
        "target": target,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "n_obs": len(data)
    }
