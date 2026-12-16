import numpy as np
import pandas as pd
import plotly.express as px
from sklearn.cluster import DBSCAN
from sklearn.metrics import davies_bouldin_score, silhouette_score
import streamlit as st

st.set_page_config(page_title='ST-DBSCAN Tester', layout='wide')


def render_modul_stdbscan(df):
    st.subheader('Analisis Spatio-Temporal Clustering (ST-DBSCAN)')

    # 1. Validasi Awal Kelayakan Dataset
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(num_cols) < 2:
        st.warning(
            'Dataset ini memiliki kurang dari 2 variabel numerik. '
            'ST-DBSCAN membutuhkan minimal 2 koordinat spasial dan 1 variabel waktu. '
            'Silakan gunakan algoritma clustering lain.'
        )
        return None

    # Deteksi otomatis kandidat kolom waktu
    time_candidates = []
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            time_candidates.append(col)
        elif df[col].dtype == object:
            try:
                # Cek apakah mayoritas sampel bisa diubah ke format tanggal/waktu
                sample = df[col].dropna().iloc[:15]
                if len(sample) > 0:
                    pd.to_datetime(sample, format='mixed')
                    time_candidates.append(col)
            except Exception:
                pass

    if not time_candidates:
        st.warning(
            'Tidak ditemukan kolom tanggal/waktu (temporal) yang valid pada dataset ini. '
            'ST-DBSCAN dilewati — silakan pilih algoritma clustering non-temporal.'
        )
        return None

    # 2. Pemilihan Fitur oleh Pengguna
    st.markdown('**1. Pemilihan Fitur Spatio-Temporal**')
    col1, col2, col3 = st.columns(3)

    default_lat = next(
        (c for c in num_cols if any(k in c.lower() for k in ['lat', 'lintang'])),
        num_cols[0],
    )
    default_lon = next(
        (
            c
            for c in num_cols
            if any(k in c.lower() for k in ['lon', 'lng', 'bujur'])
        ),
        num_cols[1],
    )

    with col1:
        lat_col = st.selectbox(
            'Koordinat Y (Latitude)',
            num_cols,
            index=num_cols.index(default_lat),
        )
    with col2:
        lon_col = st.selectbox(
            'Koordinat X (Longitude)',
            num_cols,
            index=num_cols.index(default_lon),
        )
    with col3:
        time_col = st.selectbox('Variabel Waktu (Temporal)', time_candidates)

    if lat_col == lon_col:
        st.error('Kolom Latitude dan Longitude tidak boleh sama.')
        return None

    # Preprocessing: Hapus missing value pada fitur terpilih & konversi waktu ke detik
    work_df = df.dropna(subset=[lat_col, lon_col, time_col]).copy()
    work_df['__parsed_time'] = pd.to_datetime(
        work_df[time_col], format='mixed', errors='coerce'
    )
    work_df = work_df.dropna(subset=['__parsed_time'])

    if len(work_df) < 5:
        st.warning(
            'Data valid setelah pembersihan tanggal terlalu sedikit (< 5 baris).'
        )
        return None

    work_df['__timestamp_sec'] = (
        work_df['__parsed_time'].astype('int64') // 10**9
    )

    # 3. Pengaturan Parameter Dasar
    st.markdown('**2. Pengaturan Parameter ST-DBSCAN**')
    coords = work_df[[lat_col, lon_col]].values
    times = work_df['__timestamp_sec'].values

    default_eps1 = float(
        max(np.percentile(np.abs(np.diff(coords, axis=0)), 15), 0.001)
    )
    default_eps2_hours = float(
        max(np.percentile(np.abs(np.diff(np.sort(times))), 20) / 3600.0, 1.0)
    )

    p1, p2, p3 = st.columns(3)
    with p1:
        eps1 = st.number_input(
            'Spatial Epsilon (ε1 - Radius Jarak)',
            min_value=0.0001,
            value=round(default_eps1, 4),
            format='%.4f',
        )
    with p2:
        eps2_hours = st.number_input(
            'Temporal Epsilon (ε2 - Dalam Jam)',
            min_value=0.01,
            value=round(default_eps2_hours, 2),
        )
    with p3:
        min_pts = st.slider(
            'MinPts (Minimum Titik Inti)', min_value=2, max_value=50, value=5
        )

    # 4. Eksekusi ST-DBSCAN
    if st.button('Jalankan ST-DBSCAN', type='primary'):
        eps2_sec = eps2_hours * 3600.0
        scaled_space = coords / eps1
        scaled_time = (times / eps2_sec).reshape(-1, 1)
        st_features = np.hstack([scaled_space, scaled_time])

        model = DBSCAN(eps=1.0, min_samples=min_pts, metric='chebyshev')
        labels = model.fit_predict(st_features)

        work_df['Cluster'] = labels.astype(str)
        work_df['Cluster_Label'] = np.where(
            labels == -1, 'Noise (-1)', 'Cluster ' + work_df['Cluster']
        )

        # 5. Metrik Evaluasi
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = list(labels).count(-1)
        noise_pct = (n_noise / len(labels)) * 100

        st.markdown('**3. Ringkasan & Metrik Evaluasi**')
        m1, m2, m3, m4 = st.columns(4)
        m1.metric('Jumlah Klaster', n_clusters)
        m2.metric('Titik Noise', f'{n_noise} ({noise_pct:.1f}%)')

        valid_mask = labels != -1
        if n_clusters >= 2 and np.sum(valid_mask) > n_clusters:
            sil = silhouette_score(st_features[valid_mask], labels[valid_mask])
            dbi = davies_bouldin_score(
                st_features[valid_mask], labels[valid_mask]
            )
            m3.metric('Silhouette Score', f'{sil:.3f}')
            m4.metric('Davies-Bouldin Index', f'{dbi:.3f}')
        else:
            m3.metric('Silhouette Score', 'N/A')
            m4.metric('Davies-Bouldin Index', 'N/A')
            st.info(
                'Metrik validasi internal membutuhkan minimal 2 klaster non-noise.'
            )

        # 6. Visualisasi Hasil Clustering
        st.markdown('**4. Visualisasi Spatio-Temporal**')
        tab_map, tab_time = st.tabs(
            ['Sebaran Spasial (Koordinat)', 'Distribusi Temporal (Waktu)']
        )

        with tab_map:
            fig_space = px.scatter(
                work_df,
                x=lon_col,
                y=lat_col,
                color='Cluster_Label',
                hover_data=[time_col],
                title='Peta Sebaran Klaster Spasial',
            )
            st.plotly_chart(fig_space, use_container_width=True)

        with tab_time:
            fig_time = px.scatter(
                work_df,
                x='__parsed_time',
                y='Cluster_Label',
                color='Cluster_Label',
                labels={'__parsed_time': time_col},
                title='Kemunculan Klaster Berdasarkan Waktu',
            )
            st.plotly_chart(fig_time, use_container_width=True)

        # 7. Tabel Keanggotaan & Export CSV
        result_df = work_df.drop(
            columns=['__parsed_time', '__timestamp_sec', 'Cluster_Label']
        )
        st.dataframe(result_df.head(20), use_container_width=True)

        csv_bytes = result_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label='Download Hasil Clustering (CSV)',
            data=csv_bytes,
            file_name='hasil_stdbscan.csv',
            mime='text/csv',
        )
        return result_df


# --- KERANGKA UTAMA UPLOAD & EKSEKUSI ---
st.title('Uji Coba Modul ST-DBSCAN')
uploaded_file = st.file_uploader(
    'Upload Dataset (CSV, maksimal 5 MB)', type=['csv']
)

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.write(f'Dataset dimuat: **{df.shape[0]} baris** × **{df.shape[1]} kolom**')
    st.dataframe(df.head(5), use_container_width=True)
    st.divider()
    render_modul_stdbscan(df)