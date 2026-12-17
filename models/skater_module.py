"""Modul algoritma SKATER (integrasi Project-Akhir-tim-D)."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree
from scipy.spatial import cKDTree
from sklearn.metrics import (calinski_harabasz_score, davies_bouldin_score,
                             silhouette_score)
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


def build_knn_edges(coords, k, geographic):
    """Langkah 1: graf tetangga. Tiap titik dihubungkan ke k tetangga terdekat."""
    n = len(coords)
    k = max(1, min(k, n - 1))
    if geographic:  # koordinat [lat, lon] derajat -> jarak haversine
        pts = np.radians(coords)
        nn = NearestNeighbors(n_neighbors=min(k + 1, n), metric="haversine").fit(pts)
        _, idx = nn.kneighbors(pts)
    else:
        nn = NearestNeighbors(n_neighbors=min(k + 1, n)).fit(coords)
        _, idx = nn.kneighbors(coords)
    edges = set()
    for i in range(n):
        for j in [int(j) for j in idx[i] if int(j) != i][:k]:
            edges.add((min(i, j), max(i, j)))
    return edges


def connect_components(edges, coords):
    """Jika graf terpecah jadi beberapa 'pulau', sambungkan lewat pasangan titik terdekat."""
    n, added = len(coords), 0
    while True:
        e = np.array(list(edges))
        g = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
        n_comp, lab = connected_components(g, directed=False)
        if n_comp == 1:
            return edges, added
        main = lab == lab[0]
        a_idx, b_idx = np.where(main)[0], np.where(~main)[0]
        d, j = cKDTree(coords[b_idx]).query(coords[a_idx])
        best = int(np.argmin(d))
        a, b = int(a_idx[best]), int(b_idx[j[best]])
        edges.add((min(a, b), max(a, b)))
        added += 1


def _traverse(start, adj):
    order, parent, stack = [], {start: -1}, [start]
    while stack:
        v = stack.pop()
        order.append(v)
        for u in adj[v]:
            if u != parent[v]:
                parent[u] = v
                stack.append(u)
    return order, parent


def _best_split(order, parent, X, min_size, criterion="ssd"):
    """Cari tepi yang jika dipotong paling menurunkan biaya heterogenitas."""
    m = len(order)
    if m < 2 * min_size or m < 2:
        return None
    nodes = np.array(order)
    Xn = X[nodes]
    pos = {v: i for i, v in enumerate(order)}
    par = np.array([pos[parent[v]] if parent[v] >= 0 else -1 for v in order])
    cnt, s, ss = np.ones(m), Xn.copy(), (Xn ** 2).sum(axis=1)
    for i in range(m - 1, 0, -1):
        p = par[i]
        cnt[p] += cnt[i]
        s[p] += s[i]
        ss[p] += ss[i]
    N, S, SS = cnt[0], s[0], ss[0]
    n_c = N - cnt[1:]
    valid = (cnt[1:] >= min_size) & (n_c >= min_size)
    if not valid.any():
        return None
    if criterion == "dist":
        def dsum(P):
            return np.linalg.norm(P - P.mean(axis=0), axis=1).sum()
        total = dsum(Xn)
        gain = np.full(m - 1, -np.inf)
        for i in np.where(valid)[0] + 1:
            sz = int(cnt[i])
            gain[i - 1] = total - dsum(Xn[i:i + sz]) - dsum(np.concatenate((Xn[:i], Xn[i + sz:])))
    else:
        total = SS - S @ S / N
        sub = ss[1:] - (s[1:] ** 2).sum(axis=1) / cnt[1:]
        comp = (SS - ss[1:]) - ((S - s[1:]) ** 2).sum(axis=1) / n_c
        gain = total - sub - comp
    j = int(np.argmax(np.where(valid, gain, -np.inf)))
    v = int(nodes[j + 1])
    return float(gain[j]), v, int(parent[v])


def skater(X, coords, n_clusters, k_neighbors=5, min_size=1, geographic=True,
           criterion="ssd", edges=None):
    """Return labels, history (label untuk k=1..n_clusters), n_bridge, mst_edges."""
    n = len(X)
    edges = build_knn_edges(coords, k_neighbors, geographic) if edges is None else set(edges)
    edges, n_bridge = connect_components(edges, coords)
    ea = np.array(list(edges))
    w = np.linalg.norm(X[ea[:, 0]] - X[ea[:, 1]], axis=1) + 1e-9
    g = coo_matrix((w, (ea[:, 0], ea[:, 1])), shape=(n, n)).tocsr()
    mst = minimum_spanning_tree(g).tocoo()
    mst_edges = np.column_stack([mst.row, mst.col])
    adj = [set() for _ in range(n)]
    for a, b in mst_edges:
        adj[int(a)].add(int(b))
        adj[int(b)].add(int(a))

    labels = np.zeros(n, dtype=int)
    history = [labels.copy()]
    order, parent = _traverse(0, adj)
    cands = {0: _best_split(order, parent, X, min_size, criterion)}
    next_id = 1
    for _ in range(n_clusters - 1):
        valid = {t: c for t, c in cands.items() if c is not None}
        if not valid:
            break
        t = max(valid, key=lambda key: valid[key][0])
        _, v, p = valid[t]
        adj[v].discard(p)
        adj[p].discard(v)
        o1, p1 = _traverse(p, adj)
        o2, p2 = _traverse(v, adj)
        labels[o2] = next_id
        cands[t] = _best_split(o1, p1, X, min_size, criterion)
        cands[next_id] = _best_split(o2, p2, X, min_size, criterion)
        next_id += 1
        history.append(labels.copy())
    return labels, history, n_bridge, mst_edges


def cluster_metrics(X, labels):
    if len(set(labels)) < 2:
        return None
    sample = 2000 if len(X) > 2000 else None
    return {
        "Silhouette Score": silhouette_score(X, labels, sample_size=sample, random_state=42),
        "Davies-Bouldin Index": davies_bouldin_score(X, labels),
        "Calinski-Harabasz": calinski_harabasz_score(X, labels),
    }


def _looks_like_id(series, name):
    c = name.lower().replace("_", "")
    is_int_unique = pd.api.types.is_integer_dtype(series) and series.is_unique
    return (c in ("id", "no", "kode", "code", "polyid", "fid", "index")
            or c.endswith("id") or is_int_unique)


def default_skater_attributes(df, lat, lon):
    """Atribut numerik awal (tanpa koordinat dan kolom ID)."""
    opts = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])
            and c not in (lat, lon)]
    return [c for c in opts if not _looks_like_id(df[c], c)][:3]


def train_skater(df, lat, lon, feats, k=4, knn=5, min_size=1,
                 geographic=True, criterion="ssd", id_col=None, nb_col=None):
    """Latih SKATER dan kembalikan hasil analisis tanpa UI."""
    feats = list(feats or [])
    if not feats:
        raise ValueError("Pilih minimal satu atribut.")
    if lat == lon:
        raise ValueError("Latitude dan longitude harus kolom yang berbeda.")
    sub = df[[lat, lon] + feats].dropna()
    if len(sub) < 10:
        raise ValueError("Data terlalu sedikit setelah menghapus missing value (minimal 10 baris).")
    if geographic and not (sub[lat].between(-90, 90).all()
                           and sub[lon].between(-180, 180).all()):
        raise ValueError("Nilai koordinat di luar rentang derajat. Matikan opsi haversine jika bukan lat/lon.")

    X = StandardScaler().fit_transform(sub[feats].values.astype(float))
    coords = sub[[lat, lon]].values.astype(float)

    edges = None
    if id_col is not None and nb_col is not None:
        pos = {str(v).strip(): i for i, v in enumerate(df.loc[sub.index, id_col])}
        edges = set()
        for i, cell in enumerate(df.loc[sub.index, nb_col]):
            if pd.isna(cell):
                continue
            for tok in str(cell).replace(",", ";").split(";"):
                tok = tok.strip()
                if tok.endswith(".0"):
                    tok = tok[:-2]
                j = pos.get(tok)
                if j is not None and j != i:
                    edges.add((min(i, j), max(i, j)))
        if not edges:
            raise ValueError("Tidak ada hubungan tetangga yang terbaca. Cek kolom ID dan kolom daftar tetangga.")

    labels, history, n_bridge, mst_edges = skater(
        X, coords, int(k), int(knn), int(min_size), bool(geographic),
        criterion, edges)
    sil_rows = []
    for i, lb in enumerate(history, start=1):
        if i >= 2 and len(set(lb)) >= 2:
            sample = 2000 if len(lb) > 2000 else None
            sil_rows.append((i, silhouette_score(X, lb, sample_size=sample, random_state=42)))
    out = sub.copy()
    out["Cluster"] = labels
    prof = out.groupby("Cluster")[feats].mean().round(3)
    prof.insert(0, "Jumlah", out.groupby("Cluster").size())
    return dict(
        out=out, X=X, coords=coords, mst_edges=mst_edges, lat=lat, lon=lon,
        feats=feats, metrics=cluster_metrics(X, labels), n_bridge=n_bridge,
        dropped=len(df) - len(sub), k_req=int(k), min_size=int(min_size),
        geographic=bool(geographic), profile=prof,
        sil_k=(pd.DataFrame(sil_rows, columns=["k", "Silhouette"]).set_index("k")
               if sil_rows else None),
    )


def _mst_trace(coords, mst_edges):
    xs, ys = [], []
    for a, b in mst_edges:
        xs += [coords[a, 1], coords[b, 1], None]
        ys += [coords[a, 0], coords[b, 0], None]
    return go.Scattergl(x=xs, y=ys, mode="lines",
                        line=dict(width=0.6, color="rgba(120,120,120,0.5)"),
                        name="Tepi MST", hoverinfo="skip")


def _mst_map_trace(coords, mst_edges):
    lats, lons = [], []
    for a, b in mst_edges:
        lats += [coords[a, 0], coords[b, 0], None]
        lons += [coords[a, 1], coords[b, 1], None]
    return go.Scattermap(lat=lats, lon=lons, mode="lines",
                         line=dict(width=1, color="rgba(60,60,60,0.6)"),
                         name="Tepi MST", hoverinfo="skip")


def _basemap_figure(res, out, base_style, point_size, show_mst):
    lat, lon = res["lat"], res["lon"]
    span = max(out[lat].max() - out[lat].min(),
               (out[lon].max() - out[lon].min()) * np.cos(np.radians(out[lat].mean())), 1e-3)
    zoom = float(np.clip(np.log2(492 / span) - 0.3, 1, 15))
    fig = px.scatter_map(
        out, lat=lat, lon=lon, color=out["Cluster"].astype(str).rename("Cluster"),
        hover_data={f: True for f in res["feats"]}, zoom=zoom, map_style=base_style,
        center=dict(lat=float(out[lat].mean()), lon=float(out[lon].mean())),
        title="Peta Sebaran Klaster Spasial",
        category_orders={"Cluster": sorted(out["Cluster"].astype(str).unique())},
    )
    fig.update_traces(marker=dict(size=point_size, opacity=0.85))
    if show_mst:
        fig.add_trace(_mst_map_trace(res["coords"], res["mst_edges"]))
    fig.update_layout(margin=dict(l=0, r=0, t=40, b=0), height=560,
                      legend_title_text="Cluster")
    return fig


def skater_map_figure(res, style_name="OpenStreetMap", point_size=9, show_mst=False):
    """Plot peta sebaran klaster SKATER (atau scatter X-Y untuk non-geografis)."""
    out, lat, lon = res["out"], res["lat"], res["lon"]
    can_map = (res["geographic"] and out[lat].between(-90, 90).all()
               and out[lon].between(-180, 180).all())
    if can_map:
        base_style = {"OpenStreetMap": "open-street-map", "Terang (Carto)": "carto-positron",
                      "Gelap (Carto)": "carto-darkmatter"}.get(style_name, "open-street-map")
        return _basemap_figure(res, out, base_style, point_size, show_mst)
    fig = px.scatter(out, x=lon, y=lat, color=out["Cluster"].astype(str),
                     labels={"color": "Cluster"}, title="Sebaran Klaster Spasial")
    if show_mst:
        fig.add_trace(_mst_trace(res["coords"], res["mst_edges"]))
    return fig
