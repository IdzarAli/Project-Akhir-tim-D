"""Modul XGBoost terpadu (gabungan a_data_loader, b_preprocessing,
c_xgboost_model, dan d_prediction dari Project-Akhir-tim-D).

Isi:
- load_dataset(file)        : validasi & baca CSV unggahan
- build_preprocessor(X)     : imputasi + one-hot encoding
- train_xgboost(...)        : latih XGBoost klasifikasi/regresi
- predict_new_data(...)     : prediksi data baru + evaluasi opsional
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from xgboost import XGBClassifier, XGBRegressor

MAX_SIZE = 5 * 1024 * 1024
MAX_ROWS = 5000
MAX_COLS = 30


# ---------------------------------------------------------------------------
# a_data_loader
# ---------------------------------------------------------------------------
def load_dataset(file):
    """Baca file CSV unggahan dan terapkan batas ukuran/baris/kolom."""
    size = getattr(file, "size", None)
    if size is not None and size > MAX_SIZE:
        raise ValueError("Ukuran file maksimal 5 MB.")
    if hasattr(file, "seek"):
        file.seek(0)
    df = pd.read_csv(file)
    if df.empty:
        raise ValueError("Dataset kosong.")
    if len(df) > MAX_ROWS:
        raise ValueError("Maksimal 5.000 observasi.")
    if df.shape[1] > MAX_COLS:
        raise ValueError("Maksimal 30 variabel.")
    if df.columns.duplicated().any():
        raise ValueError("Nama kolom tidak boleh duplikat.")
    if df.columns.isna().any():
        raise ValueError("Nama kolom tidak boleh kosong.")
    return df


# ---------------------------------------------------------------------------
# b_preprocessing
# ---------------------------------------------------------------------------
def build_preprocessor(X):
    """Imputasi median untuk numerik, modus + one-hot untuk kategorik."""
    numeric_features = X.select_dtypes(include=np.number).columns.tolist()
    categorical_features = [c for c in X.columns if c not in numeric_features]
    parts = []
    if numeric_features:
        parts.append((
            "numeric",
            Pipeline([("imputer", SimpleImputer(strategy="median"))]),
            numeric_features,
        ))
    if categorical_features:
        parts.append((
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]),
            categorical_features,
        ))
    return ColumnTransformer(parts)


# ---------------------------------------------------------------------------
# c_xgboost_model
# ---------------------------------------------------------------------------
def _normalize_task(task):
    if task in ("Classification", "Klasifikasi"):
        return "Classification"
    if task in ("Regression", "Regresi"):
        return "Regression"
    raise ValueError("Jenis analisis tidak valid.")


def train_xgboost(df, task, target, features, test_size=0.2,
                  n_estimators=200, max_depth=6, learning_rate=0.05):
    """Latih XGBoost (klasifikasi/regresi) dan kembalikan (bundle, results)."""
    task = _normalize_task(task)
    if not features:
        raise ValueError("Pilih minimal satu prediktor.")
    if target in features:
        raise ValueError("Target tidak boleh menjadi prediktor.")

    data = df[list(features) + [target]].copy()
    data = data.dropna(subset=[target])
    X, y = data[list(features)], data[target]
    label_encoder = None

    if task == "Regression":
        y = pd.to_numeric(y, errors="coerce")
        valid = y.notna() & np.isfinite(y)
        X, y = X.loc[valid], y.loc[valid]
        if y.nunique() < 2:
            raise ValueError("Target regresi harus memiliki variasi nilai.")
    else:
        if y.nunique() < 2:
            raise ValueError("Target klasifikasi harus memiliki minimal 2 kelas.")
        label_encoder = LabelEncoder()
        y = label_encoder.fit_transform(y.astype(str))
        if pd.Series(y).value_counts().min() < 2:
            raise ValueError(
                "Setiap kelas membutuhkan minimal 2 observasi "
                "untuk pembagian training dan testing.")

    if len(X) < 20:
        raise ValueError("Observasi valid minimal 20.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42,
        stratify=y if task == "Classification" else None)

    preprocessor = build_preprocessor(X_train)
    if task == "Classification":
        model_algorithm = XGBClassifier(
            objective="binary:logistic" if len(np.unique(y)) == 2 else "multi:softprob",
            eval_metric="logloss" if len(np.unique(y)) == 2 else "mlogloss",
            n_estimators=n_estimators, max_depth=max_depth,
            learning_rate=learning_rate, subsample=0.8, colsample_bytree=0.8,
            tree_method="hist", n_jobs=2, random_state=42)
    else:
        model_algorithm = XGBRegressor(
            objective="reg:squarederror", eval_metric="rmse",
            n_estimators=n_estimators, max_depth=max_depth,
            learning_rate=learning_rate, subsample=0.8, colsample_bytree=0.8,
            tree_method="hist", n_jobs=2, random_state=42)

    model = Pipeline([("preprocessor", preprocessor), ("xgb", model_algorithm)])
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    if task == "Classification":
        metrics = {
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(y_test, predictions, average="weighted", zero_division=0),
            "Recall": recall_score(y_test, predictions, average="weighted", zero_division=0),
            "F1-Score": f1_score(y_test, predictions, average="weighted", zero_division=0),
        }
        actual_display = label_encoder.inverse_transform(np.asarray(y_test, dtype=int))
        predicted_display = label_encoder.inverse_transform(np.asarray(predictions, dtype=int))
        results = {
            "actual": actual_display,
            "predicted": predicted_display,
            "confusion_matrix": confusion_matrix(
                y_test, predictions, labels=np.arange(len(label_encoder.classes_))),
            "classes": label_encoder.classes_.tolist(),
        }
    else:
        metrics = {
            "MAE": mean_absolute_error(y_test, predictions),
            "RMSE": float(np.sqrt(mean_squared_error(y_test, predictions))),
            "R2": r2_score(y_test, predictions),
        }
        results = {"actual": np.asarray(y_test), "predicted": np.asarray(predictions)}

    try:
        names = [n.split("__", 1)[-1] for n in model.named_steps["preprocessor"].get_feature_names_out()]
    except Exception:
        names = list(features)

    bundle = {
        "model": model,
        "task": task,
        "target": target,
        "features": list(features),
        "feature_names": names,
        "label_encoder": label_encoder,
        "metrics": metrics,
        "evaluation_results": results,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "parameters": {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "learning_rate": learning_rate,
        },
    }
    return bundle, results


# ---------------------------------------------------------------------------
# d_prediction
# ---------------------------------------------------------------------------
def predict_new_data(bundle, new_data):
    """Prediksi data baru dan hitung evaluasi bila kolom target tersedia."""
    features = bundle["features"]
    target = bundle["target"]
    task = _normalize_task(bundle["task"])

    missing = set(features) - set(new_data.columns)
    if missing:
        raise ValueError(f"Kolom prediktor tidak ditemukan: {list(missing)}")

    X_new = new_data[features].copy()
    raw_prediction = bundle["model"].predict(X_new)
    if task == "Classification":
        predictions = bundle["label_encoder"].inverse_transform(
            np.asarray(raw_prediction, dtype=int))
    else:
        predictions = raw_prediction

    result = new_data.copy()
    result["Prediction"] = predictions
    evaluation = None

    if target in new_data.columns:
        actual = new_data[target]
        if task == "Classification":
            le = bundle["label_encoder"]
            actual_encoded = le.transform(actual.astype(str))
            predicted_encoded = le.transform(pd.Series(predictions).astype(str))
            evaluation = {
                "Accuracy": accuracy_score(actual_encoded, predicted_encoded),
                "Precision": precision_score(actual_encoded, predicted_encoded,
                                             average="weighted", zero_division=0),
                "Recall": recall_score(actual_encoded, predicted_encoded,
                                       average="weighted", zero_division=0),
                "F1-Score": f1_score(actual_encoded, predicted_encoded,
                                     average="weighted", zero_division=0),
                "Confusion Matrix": confusion_matrix(
                    actual_encoded, predicted_encoded,
                    labels=np.arange(len(le.classes_))),
            }
        else:
            actual = pd.to_numeric(actual, errors="coerce")
            valid = actual.notna() & np.isfinite(actual)
            if valid.sum() == 0:
                raise ValueError("Tidak ada nilai target aktual yang valid.")
            y_actual = actual.loc[valid].to_numpy()
            y_pred = np.asarray(predictions)[valid.to_numpy()]
            evaluation = {
                "MAE": mean_absolute_error(y_actual, y_pred),
                "RMSE": float(np.sqrt(mean_squared_error(y_actual, y_pred))),
                "R2": (r2_score(y_actual, y_pred)
                       if len(y_actual) >= 2 and len(np.unique(y_actual)) > 1 else None),
            }
    return result, evaluation
