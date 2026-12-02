# Klasifikasi Tingkat Keganasan Massa Mamografi (Jinak vs Ganas) Menggunakan Logistic Regression dan Decision Tree

Proyek mata kuliah **Pengantar Sains Data** [Universitas Jenderal Soedirman, Program Studi  Statistika].

## Deskripsi Singkat

Proyek ini membangun dan membandingkan **dua model klasifikasi biner**, yaitu **Logistic Regression** dan **Decision Tree**, untuk memprediksi apakah suatu massa pada mamogram bersifat **jinak (benign)** atau **ganas (malignant)** berdasarkan usia pasien dan atribut massa (bentuk, tepi, dan kepadatan). Seluruh alur kerja sains data dikerjakan dengan Python: perumusan masalah, eksplorasi data, validasi dan pembersihan, seleksi dan transformasi fitur, pemodelan, hingga evaluasi dan interpretasi.

- **Target:** `Severity` (0 = jinak, 1 = ganas). Kelas positif: **ganas**.
- **Fitur:** `Age`, `Shape`, `Margin`, `Density`.
- **Fitur dikeluarkan:** `BI-RADS` (penilaian dokter, berpotensi *data leakage*).

## Anggota Kelompok

| No | Nama | NIM | Bagian Pekerjaan | Akun GitHub |
|----|------|-----|------------------|-------------|
| 1 | Hasnah Putri Aryanti | K1D025067 | Data Understanding (Tahap 2), BAB I, README | hasnahasnul |
| 2 | Fajar Kurniawan | K1D025060 | Validasi dan Pembersihan Data (Tahap 3-4), BAB III, Daftar Pustaka | FajarK12345 |
| 3 | Findy Aulia | K1D025071 | Feature Selection, Transformasi, Label (Tahap 5-7), kompilasi slide, Lampiran 2-3 | findy-droid |
| 4 | Winny Anindita Natasya | K1D025045 | Pemodelan (Tahap 8), BAB II (landasan teori dan perhitungan manual) | winnyanindita |
| 5 | Zaneta Widhie Maheswari | K1D025061 | Evaluasi (Tahap 9), BAB IV bagian evaluasi, BAB V | Maheswari1510 |

Bukti kontribusi masing-masing anggota dapat ditelusuri melalui riwayat commit repositori ini dan dirinci pada Lampiran 3 laporan.

## Dataset

- **Nama:** Mammographic Mass Data
- **Sumber:** UCI Machine Learning Repository (id 161), https://archive.ics.uci.edu/dataset/161/mammographic+mass
- **Pemilik data:** Prof. Dr. Rüdiger Schulz-Wendtland, Institute of Radiology, University Erlangen-Nuremberg; didonasikan oleh Matthias Elter (Fraunhofer IIS), 2007.
- **Referensi:** Elter, M., Schulz-Wendtland, R., & Wittenberg, T. (2007). The prediction of breast cancer biopsy outcomes using two CAD approaches that both emphasize an intelligible decision process. *Medical Physics*, 34(11), 4164-4172.
- **Ukuran:** 961 observasi, 6 variabel (4 fitur, 1 variabel non-prediktif, 1 target). Setelah penghapusan duplikat: 608 observasi (337 jinak, 271 ganas).

| Variabel | Tipe | Keterangan |
|----------|------|------------|
| BI-RADS | Ordinal (1-5) | Penilaian dokter (tidak dipakai sebagai fitur) |
| Age | Numerik | Usia pasien (tahun) |
| Shape | Nominal | 1 = round, 2 = oval, 3 = lobular, 4 = irregular |
| Margin | Nominal | 1 = circumscribed, 2 = microlobulated, 3 = obscured, 4 = ill-defined, 5 = spiculated |
| Density | Ordinal | 1 = high, 2 = iso, 3 = low, 4 = fat-containing |
| Severity | Biner (target) | 0 = benign, 1 = malignant |

## Struktur Repositori

```
.
├── README.md
├── data/
│   ├── mammographic_masses.data      # dataset asli dari UCI
│   ├── mammographic_masses.names     # deskripsi variabel dari UCI
│   └── mammographic_masses.csv       # versi csv
├── notebook/
│   └── project_psd.ipynb             # kode, output, visualisasi, evaluasi
├── laporan/
│   └── Laporan_Proyek_PSD.pdf        # laporan akhir
└── slide/
    └── Slide_Presentasi.pdf          # slide presentasi 
```

## Cara Menjalankan Notebook

**Opsi 1: Google Colab (disarankan)**
1. Buka `notebook/project_psd.ipynb` di Google Colab (unggah file atau buka langsung dari GitHub).
2. Jalankan seluruh sel: **Runtime -> Run all**.
3. Sel pertama otomatis memasang library yang dibutuhkan, dan dataset diambil langsung dari UCI (membutuhkan koneksi internet).

**Opsi 2: Lokal**
```bash
git clone [ISI: URL repositori]
cd [ISI: nama folder repositori]
pip install pandas numpy matplotlib seaborn scipy scikit-learn xgboost shap ucimlrepo
jupyter notebook notebook/project_psd.ipynb
```
Kemudian pilih **Kernel -> Restart & Run All**.

**Library utama:** pandas, numpy, matplotlib, seaborn, scipy, scikit-learn, xgboost, shap, ucimlrepo. Python 3.10 atau lebih baru. Semua proses acak memakai `random_state=42` sehingga hasil dapat direproduksi.

## Ringkasan Metodologi

1. **Perumusan tujuan dan pengumpulan data:** dataset UCI, target biner jinak/ganas.
2. **Data understanding:** statistik deskriptif, distribusi kelas, visualisasi, dan korelasi eksplorasi.
3. **Validasi dan pembersihan data:** nilai tidak valid (BI-RADS di luar 1-5) diubah menjadi missing, 353 duplikat dihapus.
4. **Pembagian data:** 80:20 (`random_state=42`, `stratify`), dilakukan sebelum imputasi, encoding, dan scaling.
5. **Seleksi fitur:** `BI-RADS` dikeluarkan (potensi leakage); korelasi antar fitur dihitung pada data latih; seleksi lanjutan memakai SHAP score (ambang 0,10).
6. **Transformasi:** imputasi (median/modus), One-Hot Encoding, dan StandardScaler melalui `Pipeline`, hanya di-*fit* pada data latih.
7. **Pemodelan:** Logistic Regression dan Decision Tree (`criterion="entropy"`), tanpa tuning.
8. **Evaluasi:** accuracy, precision, recall, dan F1-score pada data latih dan uji, confusion matrix, serta analisis overfitting.

## Hasil Utama

| Model | Data | Accuracy | Precision | Recall | F1-Score |
|-------|------|----------|-----------|--------|----------|
| Logistic Regression | Latih | 72,63% | 68,92% | 70,51% | 69,70% |
| Logistic Regression | Uji | 73,77% | 68,97% | 74,07% | 71,43% |
| Decision Tree | Latih | 88,27% | 97,62% | 75,58% | 85,19% |
| Decision Tree | Uji | 58,20% | 52,94% | 50,00% | 51,43% |

**Kesimpulan singkat:** Berdasarkan hasil pengujian, model Logistic Regression memiliki kinerja lebih baik daripada Decission Tree pada seluruh metrik evaluasi, dengan Accuracy sebesar 73,77% dan F1-Score sebesar 71,43%. Sementara itu, Decission Tree menunjukkan perbedaan kinerja yang besar antara data latih dan data uji, sehingga mengindikasikan kemungkinan _overfitting_. Dengan demikian, Logistic Regression lebih sesuai digunakan pada dataset ini, meskipun hasil klasifikasinya masih perlu ditingkatkan.

## Penggunaan AI

Penggunaan AI didokumentasikan pada **Lampiran 2** laporan (aplikasi, tujuan, prompt, tautan percakapan, status dan bentuk modifikasi, serta halaman penerapan). Seluruh kode dan hasil telah diperiksa dan dipahami oleh anggota kelompok.

## Catatan

- Dataset berasal dari sumber publik UCI untuk keperluan akademik. Hasil model **bukan alat diagnosis medis**.
- Tautan repositori ini dicantumkan pada Lampiran 1 laporan.
