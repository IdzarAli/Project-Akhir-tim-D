"""Modul algoritma ST-DBSCAN (integrasi Project-Akhir-tim-D)."""
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.metrics import davies_bouldin_score, silhouette_score


def detect_time_columns(df):
    """Kembalikan daftar kolom yang bisa diparse sebagai tanggal/waktu."""
    time_candidates = []
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            time_candidates.append(col)
        elif not pd.api.types.is_numeric_dtype(df[col]):
            try:
                sample = df[col].dropna().iloc[:15]
                if len(sample) > 0:
                    pd.to_datetime(sample, format='mixed')
                    time_candidates.append(col)
            except Exception:
                pass
    return time_candidates


def suggest_stdbscan_params(df, lat_col, lon_col, time_col):
    """Nilai awal eps1 (spasial) dan eps2 (jam) dari sebaran data."""
    work = df[[lat_col, lon_col, time_col]].dropna().copy()
    if len(work) < 2:
        return 0.5, 24.0
    work['__t'] = pd.to_datetime(work[time_col], format='mixed', errors='coerce')
    work = work.dropna(subset=['__t'])
    if len(work) < 2:
        return 0.5, 24.0
    coords = work[[lat_col, lon_col]].values.astype(float)
    times = (work['__t'].astype('int64') // 10**9).values.astype(float)
    eps1 = float(max(np.percentile(np.abs(np.diff(coords, axis=0)), 15), 0.001))
    eps2_hours = float(max(np.percentile(np.abs(np.diff(np.sort(times))), 20) / 3600.0, 1.0))
    return round(eps1, 4), round(eps2_hours, 2)


def train_stdbscan(df, lat_col, lon_col, time_col, eps1, eps2_hours, min_pts=5):
    """Latih ST-DBSCAN dan kembalikan hasil analisis tanpa UI."""
    if lat_col == lon_col:
        raise ValueError('Kolom Latitude dan Longitude tidak boleh sama.')
    work_df = df.dropna(subset=[lat_col, lon_col, time_col]).copy()
    work_df['__parsed_time'] = pd.to_datetime(
        work_df[time_col], format='mixed', errors='coerce'
    )
    work_df = work_df.dropna(subset=['__parsed_time'])
    if len(work_df) < 5:
        raise ValueError('Data valid setelah pembersihan tanggal terlalu sedikit (< 5 baris).')

    work_df['__timestamp_sec'] = work_df['__parsed_time'].astype('int64') // 10**9
    coords = work_df[[lat_col, lon_col]].values.astype(float)
    times = work_df['__timestamp_sec'].values.astype(float)
    eps2_sec = float(eps2_hours) * 3600.0
    if float(eps1) <= 0 or eps2_sec <= 0:
        raise ValueError('Nilai epsilon harus lebih besar dari 0.')

    scaled_space = coords / float(eps1)
    scaled_time = (times / eps2_sec).reshape(-1, 1)
    st_features = np.hstack([scaled_space, scaled_time])

    model = DBSCAN(eps=1.0, min_samples=int(min_pts), metric='chebyshev')
    labels = model.fit_predict(st_features)

    work_df['Cluster'] = labels.astype(str)
    work_df['Cluster_Label'] = np.where(
        labels == -1, 'Noise (-1)', 'Cluster ' + work_df['Cluster']
    )

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = int(list(labels).count(-1))
    noise_pct = (n_noise / len(labels)) * 100

    metrics = {}
    valid_mask = labels != -1
    if n_clusters >= 2 and np.sum(valid_mask) > n_clusters:
        metrics['Silhouette Score'] = float(
            silhouette_score(st_features[valid_mask], labels[valid_mask]))
        metrics['Davies-Bouldin'] = float(
            davies_bouldin_score(st_features[valid_mask], labels[valid_mask]))

    parsed_time = work_df['__parsed_time'].copy()
    out_df = work_df.drop(columns=['__parsed_time', '__timestamp_sec']).copy()
    return dict(
        out_df=out_df, parsed_time=parsed_time, coords=coords,
        metrics=metrics, n_obs=len(out_df), n_clusters=int(n_clusters),
        n_noise=n_noise, noise_pct=noise_pct,
        lat_col=lat_col, lon_col=lon_col, time_col=time_col,
    )
