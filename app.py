import io

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from klaster import KATEGORI, URUTAN_KATEGORI, WARNA, Model, baca_data

st.set_page_config(page_title="Klaster Provinsi - Sarana Kesehatan Desa", layout="wide")

st.title("Pengelompokan Provinsi di Indonesia Berdasarkan Ketersediaan Sarana Kesehatan Desa Menggunakan Algoritma K-Means")
st.caption(
    "Aplikasi ini mengelompokkan provinsi berdasarkan jumlah desa/kelurahan yang memiliki "
    "sarana kesehatan menggunakan K-Means Clustering."
)
st.divider()


def fmt(v, d):
    """Format angka gaya Indonesia (koma desimal)."""
    return f"{v:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


@st.cache_data(show_spinner="Memproses data...")
def muat_model(isi: bytes, nama: str):
    if nama.lower().endswith(".csv"):
        raw = pd.read_csv(io.BytesIO(isi), header=None)
    else:
        raw = pd.read_excel(io.BytesIO(isi), header=None)
    df, fitur = baca_data(raw)
    return Model(df, fitur)


# ---------------------------------------------------------------- 1. Upload
st.header("1. Upload Dataset")
file = st.file_uploader(
    "Upload file Excel hasil penelitian",
    type=["xlsx", "xls", "csv"],
    help="Baris pertama = header, kolom pertama = provinsi, kolom lainnya = angka.",
)
pakai_contoh = st.checkbox("Gunakan data contoh (data_contoh.csv)")

isi, nama = None, None
if file is not None:
    isi, nama = file.getvalue(), file.name
elif pakai_contoh:
    with open("data_contoh.csv", "rb") as f:
        isi, nama = f.read(), "data_contoh.csv"

if isi is None:
    st.info("Upload file dataset (.xlsx, .xls, .csv) atau centang data contoh untuk memulai.")
    st.stop()

try:
    model = muat_model(isi, nama)
except Exception as e:  # noqa: BLE001
    st.error(f"Gagal memproses data: {e}")
    st.stop()

df, fitur, N, D = model.df, model.fitur, len(model.df), model.D

# ---------------------------------------------------------------- Data
st.subheader("Data yang diupload")
st.caption(
    f"Data: jumlah desa/kelurahan yang memiliki sarana kesehatan. {N} provinsi dan {D} indikator."
)
st.dataframe(df, use_container_width=True, height=340)

# ---------------------------------------------------------------- 2. Hasil
st.header("2. Hasil pengelompokan provinsi")
pilih = st.multiselect("Filter kategori", URUTAN_KATEGORI, default=URUTAN_KATEGORI)
tampil = model.hasil[model.hasil["Kategori"].isin(pilih)]
st.dataframe(tampil, use_container_width=True)

# ---------------------------------------------------------------- 3. Jumlah per kategori
st.header("3. Jumlah provinsi per kategori")
jumlah = model.hasil["Kategori"].value_counts().reindex(URUTAN_KATEGORI, fill_value=0)
fig, ax = plt.subplots(figsize=(6, 3))
bars = ax.bar(jumlah.index, jumlah.values, color=WARNA[:3])
ax.bar_label(bars)
ax.spines[["top", "right"]].set_visible(False)
ax.set_ylabel("Jumlah provinsi")
st.pyplot(fig)
plt.close(fig)

# ---------------------------------------------------------------- 4. Prediksi
st.header("4. Prediksi kategori data baru")
with st.form("form_prediksi"):
    kolom = st.columns(3)
    nilai = []
    for j, f in enumerate(fitur):
        with kolom[j % 3]:
            nilai.append(
                st.number_input(f, min_value=0, step=1, value=model.median(j), key=f"f{j}")
            )
    kirim = st.form_submit_button("Prediksi")
if kirim:
    c = model.prediksi(nilai)
    st.success(f"Termasuk Cluster {c} (kategori {KATEGORI[c]})")

# ---------------------------------------------------------------- 5. Hasil clustering
st.header("5. Hasil clustering")
k = st.selectbox("Jumlah cluster (K)", [2, 3, 4, 5], index=1)
st.caption("StandardScaler · k-means++ · 100 kali restart")
fk = model.fits[k]
lab = model.label_k(k)
cnt = np.bincount(lab, minlength=k)
m1, m2, m3, m4 = st.columns(4)
m1.metric("Silhouette Score", fmt(fk["sil"], 3))
m2.metric("Inertia", fmt(fk["inertia"], 3))
m3.metric("Iterasi", fk["nit"])
m4.metric("Anggota cluster", " / ".join(str(int(c)) for c in cnt))

# ---------------------------------------------------------------- 6. Visualisasi
st.header("6. Visualisasi")
kiri, kanan = st.columns(2)

with kiri:
    st.caption("Provinsi per cluster")
    fig, ax = plt.subplots(figsize=(5.2, 3))
    bars = ax.bar([f"C{i + 1}" for i in range(k)], cnt, color=WARNA[:k])
    ax.bar_label(bars)
    ax.spines[["top", "right"]].set_visible(False)
    st.pyplot(fig)
    plt.close(fig)

with kanan:
    st.caption("Silhouette per K (terpilih disorot)")
    ks = [2, 3, 4, 5]
    sils = [model.fits[kk]["sil"] for kk in ks]
    fig, ax = plt.subplots(figsize=(5.2, 3))
    bars = ax.bar(
        [f"K={kk}" for kk in ks], sils,
        color=["#2f80ed" if kk == k else "#b9c4d6" for kk in ks],
    )
    ax.bar_label(bars, labels=[fmt(s, 3) for s in sils])
    ax.set_ylim(0, 1)
    ax.spines[["top", "right"]].set_visible(False)
    st.pyplot(fig)
    plt.close(fig)

st.caption("Sebaran provinsi pada dua komponen utama (PCA, hanya untuk visualisasi)")
fig, ax = plt.subplots(figsize=(9, 5))
xs, ys = model.pcs[:, 0], model.pcs[:, 1]
for c in range(k):
    idx = lab == c
    ax.scatter(xs[idx], ys[idx], s=60, color=WARNA[c], alpha=0.9, label=f"C{c + 1}")
    if cnt[c] <= 3:
        for i in np.where(idx)[0]:
            ax.annotate(df["Provinsi"].iloc[i], (xs[i], ys[i]),
                        xytext=(6, 4), textcoords="offset points", fontsize=8)
ax.set_xlabel(f"PC1 ({fmt(model.pcv[0] * 100, 1)}% varians)")
ax.set_ylabel(f"PC2 ({fmt(model.pcv[1] * 100, 1)}%)")
ax.spines[["top", "right"]].set_visible(False)
ax.legend()
st.pyplot(fig)
plt.close(fig)
