"""Logika K-Means untuk pengelompokan provinsi (tanpa kode Streamlit)."""
import re

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

KATEGORI = {0: "Tinggi", 1: "Tersendiri", 2: "Rendah"}
URUTAN_KATEGORI = ["Tinggi", "Rendah", "Tersendiri"]
WARNA = ["#f59a3b", "#5ab4d6", "#8b7be0", "#5fbf8a", "#e06c9f"]
NAMA_DIABAIKAN = {"indonesia", "total", "jumlah", "keterangan"}


def _angka(v):
    """Ubah sel menjadi angka. '-' dianggap 0, nilai non-angka -> None."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, (int, float, np.integer, np.floating)):
        return float(v)
    if isinstance(v, str):
        t = v.strip()
        if re.fullmatch(r"[-–—]", t):
            return 0.0
        if re.fullmatch(r"\d+(\.\d+)?", t):
            return float(t)
    return None


def baca_data(raw: pd.DataFrame):
    """raw: DataFrame tanpa header (header=None). Baris pertama = header,
    kolom pertama = provinsi. Return (DataFrame, daftar fitur)."""
    header = list(raw.iloc[0])
    last = len(header) - 1
    while last > 0 and (pd.isna(header[last]) or header[last] == ""):
        last -= 1
    if last < 2:
        raise ValueError(
            "Kolom tidak cukup. Baris pertama harus header: Provinsi lalu minimal 2 kolom angka."
        )
    fitur = [str(x).split(" - ")[-1].strip() for x in header[1:last + 1]]
    nama, baris = [], []
    for _, r in raw.iloc[1:].iterrows():
        n = r.iloc[0]
        if not isinstance(n, str) or not n.strip() or n.strip().lower() in NAMA_DIABAIKAN:
            continue
        v = [_angka(r.iloc[j]) for j in range(1, last + 1)]
        if any(x is None for x in v):
            continue
        nama.append(n.strip())
        baris.append(v)
    if len(baris) < 6:
        raise ValueError(
            f"Data terlalu sedikit ({len(baris)} baris valid). Minimal 6 provinsi dibutuhkan untuk clustering."
        )
    df = pd.DataFrame(baris, columns=fitur)
    df.insert(0, "Provinsi", nama)
    return df, fitur


def _fit_kmeans(X, k, n_init):
    return KMeans(n_clusters=k, init="k-means++", n_init=n_init,
                  random_state=42, max_iter=300).fit(X)


class Model:
    def __init__(self, df: pd.DataFrame, fitur: list):
        self.df = df
        self.fitur = fitur
        self.M = df[fitur].to_numpy(float)
        self.scaler = StandardScaler().fit(self.M)
        self.X = self.scaler.transform(self.M)
        self.D = len(fitur)

        # --- Kategori utama (K=3) ---
        km = _fit_kmeans(self.X, 3, 10)
        C, lab = km.cluster_centers_, km.labels_
        ukuran = np.bincount(lab, minlength=3)
        ters = int(np.argmin(ukuran))
        sisa = [c for c in range(3) if c != ters]
        rata = lambda c: C[c].mean()
        tinggi = sisa[0] if rata(sisa[0]) > rata(sisa[1]) else sisa[1]
        rendah = next(c for c in sisa if c != tinggi)
        self.nomor = {tinggi: 0, ters: 1, rendah: 2}
        self.km3 = km
        self.cluster = np.array([self.nomor[l] for l in lab])
        self.hasil = df.copy()
        self.hasil["Cluster"] = self.cluster
        self.hasil["Kategori"] = [KATEGORI[c] for c in self.cluster]

        # --- Clustering K=2..5 (100 restart) ---
        self.fits = {}
        for k in range(2, 6):
            m = _fit_kmeans(self.X, k, 100)
            self.fits[k] = {
                "km": m,
                "sil": float(silhouette_score(self.X, m.labels_)),
                "inertia": float(m.inertia_),
                "nit": int(m.n_iter_),
            }

        # --- PCA untuk visualisasi ---
        pca = PCA(n_components=2).fit(self.X)
        skor = pca.transform(self.X)
        self.pcv = pca.explained_variance_ratio_
        for q in range(2):
            kolom = skor[:, q]
            if kolom[np.argmax(np.abs(kolom))] < 0:
                skor[:, q] = -kolom
        self.pcs = skor

    def prediksi(self, nilai):
        v = self.scaler.transform(np.array(nilai, float).reshape(1, -1))
        c = int(self.km3.predict(v)[0])
        return self.nomor[c]

    def median(self, j):
        return int(np.trunc(np.median(self.M[:, j])))

    def urutan(self, k):
        """Peta label sklearn -> nomor tampil (C1, C2, ...)."""
        f = self.fits[k]["km"]
        if k == 3:
            inv = {v: key for key, v in self.nomor.items()}  # nomor -> label
            tinggi, ters = inv[0], inv[1]
            rendah = inv[2]
            return {tinggi: 0, rendah: 1, ters: 2}
        cm = f.cluster_centers_.mean(axis=1)
        o = np.argsort(-cm)
        return {int(c): i for i, c in enumerate(o)}

    def label_k(self, k):
        o = self.urutan(k)
        return np.array([o[l] for l in self.fits[k]["km"].labels_])
