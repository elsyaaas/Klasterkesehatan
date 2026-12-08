# Klaster Provinsi Berdasarkan Sarana Kesehatan Desa (K-Means)

Aplikasi Streamlit untuk mengelompokkan provinsi di Indonesia berdasarkan jumlah
desa/kelurahan yang memiliki sarana kesehatan.

## Menjalankan lokal
```
pip install -r requirements.txt
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud
1. Upload semua file di folder ini ke repository GitHub (`app.py`, `klaster.py`,
   `requirements.txt`, `data_contoh.csv`, `README.md`).
2. Buka https://share.streamlit.io, pilih repository tersebut.
3. Isi **Main file path** dengan `app.py`, lalu Deploy.

## Format dataset
Baris pertama = header, kolom pertama = nama provinsi, kolom berikutnya = angka
(tanda `-` dianggap 0). Minimal 6 provinsi dan 2 kolom angka. Contoh: `data_contoh.csv`.
