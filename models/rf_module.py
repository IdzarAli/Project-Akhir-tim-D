"""Modul Random Forest (klasifikasi & regresi).

Dipakai dengan dua cara:
1) Logika model saja   -> train_random_forest(...)  (tanpa UI, mengembalikan dict hasil)
2) Logika + tampilan   -> render_random_forest(df)  (langsung dipanggil dari halaman Streamlit)

Cara integrasi ke aplikasi utama:
    from rf_module import render_random_forest
    render_random_forest(df)          # df = DataFrame hasil upload
"""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score,
    mean_absolute_error, mean_squared_error, precision_score, r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

MAX_CARDINALITY = 20  # kolom teks dengan nilai unik > ini tidak dipilih otomatis


# ----------------------------------------------------------------------------
# LOGIKA MODEL (tanpa UI)
# ----------------------------------------------------------------------------
def detect_task(y: pd.Series) -> str:
    """Tebak jenis kasus dari variabel target."""
    if pd.api.types.is_numeric_dtype(y) and y.nunique() > 15:
        return "Regresi"
    return "Klasifikasi"


def default_features(df: pd.DataFrame, target: str) -> list:
    """Fitur default: semua numerik + kategorik dengan kardinalitas rendah."""
    feats = []
    for c in df.columns:
        if c == target:
            continue
        if pd.api.types.is_numeric_dtype(df[c]) or df[c].nunique() <= MAX_CARDINALITY:
            feats.append(c)
    return feats


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Imputasi + One-Hot. Random Forest berbasis pohon sehingga TIDAK butuh scaling."""
    num = X.select_dtypes(include="number").columns.tolist()
    cat = [c for c in X.columns if c not in num]
    parts = []
    if num:
        parts.append(("num", SimpleImputer(strategy="median"), num))
    if cat:
        parts.append(("cat", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), cat))
    return ColumnTransformer(parts)


def train_random_forest(df, target, features, task, n_estimators=100,
                        max_depth=None, min_samples_split=2, test_size=0.2,
                        random_state=42) -> dict:
    """Latih Random Forest dan kembalikan semua hasil dalam satu dict."""
    if not features:
        raise ValueError("Pilih minimal satu fitur.")
    data = df[list(features) + [target]].dropna(subset=[target])
    n_dropped = len(df) - len(data)
    X, y = data[list(features)], data[target]

    if task == "Klasifikasi":
        y = y.astype(str)
        if y.nunique() < 2:
            raise ValueError("Target klasifikasi harus punya minimal 2 kelas.")
    elif not pd.api.types.is_numeric_dtype(y):
        raise ValueError("Target non-numerik tidak bisa dipakai untuk regresi.")

    strat = y if (task == "Klasifikasi" and y.value_counts().min() >= 2) else None
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=strat)

    kw = dict(n_estimators=n_estimators, max_depth=max_depth,
              min_samples_split=min_samples_split,
              random_state=random_state, n_jobs=-1)
    model = (RandomForestClassifier(**kw) if task == "Klasifikasi"
             else RandomForestRegressor(**kw))
    pipe = Pipeline([("prep", build_preprocessor(X)), ("model", model)])
    pipe.fit(Xtr, ytr)
    pred = pipe.predict(Xte)

    if task == "Klasifikasi":
        metrics = {
            "Accuracy": accuracy_score(yte, pred),
            "Precision (weighted)": precision_score(yte, pred, average="weighted", zero_division=0),
            "Recall (weighted)": recall_score(yte, pred, average="weighted", zero_division=0),
            "F1-Score (weighted)": f1_score(yte, pred, average="weighted", zero_division=0),
        }
        report = pd.DataFrame(classification_report(
            yte, pred, output_dict=True, zero_division=0)).T.round(4)
        labels = sorted(y.unique().tolist())
    else:
        metrics = {
            "MAE": mean_absolute_error(yte, pred),
            "RMSE": float(np.sqrt(mean_squared_error(yte, pred))),
            "R²": r2_score(yte, pred),
        }
        report, labels = None, None

    names = [n.split("__", 1)[-1] for n in pipe.named_steps["prep"].get_feature_names_out()]
    importance = (pd.DataFrame({"Fitur": names,
                                "Importance": model.feature_importances_})
                  .sort_values("Importance", ascending=False)
                  .reset_index(drop=True))

    result_df = Xte.copy()
    result_df.insert(0, "Prediksi", pred)
    result_df.insert(0, "Aktual", yte.values)

    return dict(task=task, metrics=metrics, report=report, labels=labels,
                importance=importance, result_df=result_df, pipeline=pipe,
                n_train=len(Xtr), n_test=len(Xte), n_dropped=n_dropped,
                n_features=len(names))


# ----------------------------------------------------------------------------
# TAMPILAN (Streamlit)
# ----------------------------------------------------------------------------
def render_random_forest(df: pd.DataFrame, key_prefix: str = "rf"):
    """Tampilkan seluruh antarmuka analisis Random Forest untuk DataFrame df."""
    k = lambda name: f"{key_prefix}_{name}"

    st.header("Analisis Random Forest")

    # 1. Pemilihan variabel ---------------------------------------------------
    st.subheader("1. Pemilihan Variabel")
    c1, c2 = st.columns(2)
    target = c1.selectbox("Variabel Target (y)", df.columns, key=k("target"))
    auto = detect_task(df[target])
    task = c2.radio("Jenis Kasus", ["Klasifikasi", "Regresi"],
                    index=["Klasifikasi", "Regresi"].index(auto),
                    horizontal=True, key=k(f"task_{target}"),
                    help=f"Terdeteksi otomatis: {auto}")
    options = [c for c in df.columns if c != target]
    feats = st.multiselect("Variabel Fitur (X)", options,
                           default=default_features(df, target),
                           key=k(f"features_{target}"))
    risky = [c for c in feats
             if not pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() > MAX_CARDINALITY]
    if risky:
        st.warning(f"Kolom {risky} bertipe teks dengan banyak nilai unik "
                   "(mis. judul/tanggal). One-Hot Encoding akan membuat ratusan "
                   "kolom dan model rawan overfitting. Disarankan tidak dipakai.")

    # 2. Parameter ------------------------------------------------------------
    st.subheader("2. Pengaturan Parameter Random Forest")
    a, b, c = st.columns(3)
    n_estimators = a.slider("n_estimators (jumlah pohon)", 10, 500, 100, 10, key=k("n_est"))
    md = b.slider("max_depth (0 = tanpa batas)", 0, 30, 0, key=k("depth"))
    min_split = c.slider("min_samples_split", 2, 20, 2, key=k("split"))
    d, e = st.columns(2)
    test_size = d.slider("Proporsi Data Testing", 0.1, 0.5, 0.2, 0.05, key=k("test"))
    seed = e.number_input("Random State", 0, 9999, 42, key=k("seed"))

    if st.button("Jalankan Random Forest", type="primary", key=k("run")):
        try:
            with st.spinner("Melatih model..."):
                st.session_state[k("result")] = train_random_forest(
                    df, target, feats, task, n_estimators,
                    None if md == 0 else md, min_split, test_size, int(seed))
        except Exception as ex:
            st.session_state.pop(k("result"), None)
            st.error(f"Gagal menjalankan model: {ex}")

    res = st.session_state.get(k("result"))
    if res is None:
        st.info("Atur variabel dan parameter, lalu klik **Jalankan Random Forest**.")
        return

    # 3. Ringkasan & metrik ---------------------------------------------------
    st.subheader("3. Ringkasan & Metrik Evaluasi")
    if res["n_dropped"]:
        st.warning(f"{res['n_dropped']} baris dengan target kosong dibuang.")
    cols = st.columns(len(res["metrics"]))
    for col, (name, val) in zip(cols, res["metrics"].items()):
        col.metric(name, f"{val:.4f}")
    st.caption(f"Jenis kasus: {res['task']} | Data train/test: "
               f"{res['n_train']}/{res['n_test']} | Jumlah fitur setelah encoding: "
               f"{res['n_features']}")
    if res["report"] is not None:
        with st.expander("Classification report per kelas"):
            st.dataframe(res["report"], width="stretch")

    # 4. Visualisasi ----------------------------------------------------------
    st.subheader("4. Visualisasi Hasil")
    tab1, tab2 = st.tabs(["Evaluasi Model", "Feature Importance"])
    rdf = res["result_df"]
    with tab1:
        if res["task"] == "Klasifikasi":
            labs = res["labels"]
            cm = confusion_matrix(rdf["Aktual"], rdf["Prediksi"], labels=labs)
            fig = px.imshow(cm, x=labs, y=labs, text_auto=True,
                            color_continuous_scale="Blues",
                            labels=dict(x="Prediksi", y="Aktual", color="Jumlah"),
                            title="Confusion Matrix (data testing)")
        else:
            fig = px.scatter(rdf, x="Aktual", y="Prediksi", opacity=0.7,
                             title="Aktual vs Prediksi (data testing)")
            lo = float(min(rdf["Aktual"].min(), rdf["Prediksi"].min()))
            hi = float(max(rdf["Aktual"].max(), rdf["Prediksi"].max()))
            fig.add_shape(type="line", x0=lo, y0=lo, x1=hi, y1=hi,
                          line=dict(dash="dash", color="red"))
        st.plotly_chart(fig, width="stretch")
    with tab2:
        imp = res["importance"].head(15).sort_values("Importance")
        st.plotly_chart(px.bar(imp, x="Importance", y="Fitur", orientation="h",
                               title="Feature Importance (15 teratas)"),
                        width="stretch")

    st.subheader("Hasil Prediksi (Data Testing)")
    st.dataframe(rdf, width="stretch")
    st.download_button("Download Hasil Prediksi (CSV)",
                       rdf.to_csv(index=False).encode("utf-8"),
                       "hasil_random_forest.csv", "text/csv", key=k("dl"))
