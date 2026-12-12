# Peramalan Harga Cabai Merah (ARIMA p, d, q)

Jalankan:

    pip install -r requirements.txt
    streamlit run app.py

Data bawaan: data/cabai_merah_jatim.xlsx. Bisa juga unggah file sendiri lewat sidebar
(kolom tanggal dan harga, contoh: Tanggal, Harga_Rp_per_kg).

Default: ARIMA(1,1,1), ramalan 7 hari, 30 hari terakhir sebagai data uji (sama dengan workbook Excel).
Tab: 1 Stasioneritas (d) | 2 ACF & PACF | 3 Estimasi | 4 Diagnostik | 5 Evaluasi | 6 Peramalan | Istilah.
