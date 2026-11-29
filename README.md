# Kasus A: Deteksi Penipuan Pembukaan Rekening (BAF Base)

Setiap pengajuan buka rekening diberi skor kemungkinan penipuan. Target: tangkap penipu sebanyak mungkin dengan nasabah jujur yang ikut tertandai paling banyak 5% (**TPR pada FPR 5%**).

## Metode dan alasan
- **Model utama: LightGBM** (gradient boosting pohon). Datanya tabular, campuran numerik dan kategorikal, dengan hubungan non-linear dan interaksi antarfitur. LightGBM juga menangani nilai kosong langsung, dan itu penting di sini karena kekosongan (misalnya `prev_address_months_count`) sendiri sudah jadi sinyal: rasio penipu pada pengajuan yang kolomnya kosong jauh lebih tinggi daripada yang terisi.
- **Pembanding: regresi logistik** (imputasi median + indikator kosong, standardisasi), untuk memastikan model yang lebih rumit memang memberi tambahan.
- **Praproses:** kode kosong (-1 atau nilai negatif sesuai datasheet BAF) diubah jadi NaN, lima kolom kategorikal di-one-hot, kolom `month` tidak dipakai sebagai fitur. Semuanya ada di dalam satu pipeline.
- **Ketidakseimbangan kelas:** penipu hanya sekitar 1%. Tidak dipakai resampling atau bobot kelas besar, karena metrik hanya bergantung pada urutan skor.

## Pembagian data
Baris `month` 0-3 (547.975 pengajuan) dibagi **berdasarkan waktu**:
- **Latih:** bulan 0, 1, 2 (397.039 baris, 3.896 penipu). **Validasi:** bulan 3 (150.936 baris, 1.392 penipu).
- Alasannya, di bank model dilatih dari pengajuan lama lalu dipakai untuk pengajuan baru, dan pola penipuan bergeser antarbulan. Split acak akan memberi angka yang terlalu optimis.
- Bulan 3 tidak dipakai untuk memilih apa pun. Pemilihan konfigurasi (3 kandidat), jumlah pohon (early stopping), dan titik operasi dilakukan di dalam data latih: fit di bulan 0-1, uji di bulan 2. Setelah itu model dilatih ulang di bulan 0-2 dan dinilai satu kali di bulan 3.

## Skor di data validasi (bulan 3)

| Model | TPR @ FPR 5% | AUC |
|---|---|---|
| Regresi logistik (baseline) | 0,5388 | 0,9039 |
| **LightGBM** | **0,5711** | **0,9133** |

Dengan LightGBM, sekitar 57% penipu tertangkap saat nasabah jujur yang tertandai dibatasi 5%. Titik operasi yang ditentukan hanya dari data latih (tandai 5,42% pengajuan teratas) memberi TPR 0,5675 dan FPR 0,0494 di bulan 3, jadi batas 5% tetap terpenuhi tanpa melihat data validasi. Detail ada di `models/metadata.json`.

## Cara menjalankan
```bash
pip install -r requirements.txt
# taruh Base.csv di data/Base.csv (atau biarkan notebook mengunduh lewat kagglehub)
jupyter nbconvert --to notebook --execute kasus_a_baf_fraud.ipynb
```
Memuat model tersimpan (folder harus berisi `baf_utils.py`):
```python
import joblib
model = joblib.load("models/baf_lgbm_pipeline.joblib")
skor = model.predict_proba(df_baru)[:, 1]   # df_baru: DataFrame mentah berkolom BAF
```

## Isi repo
`kasus_a_baf_fraud.ipynb` (notebook), `baf_utils.py` (fungsi bantu), `models/` (model, metadata, kurva ROC), `requirements.txt`.

## Cara Menjalankan API (FastAPI)

1. Install dependensi:
   ```bash
   pip install -r requirements.txt
   ```
2. Jalankan server:
   ```bash
   uvicorn main:app --reload
   ```
3. Buka dokumentasi Swagger UI di `[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)` (spesifikasi OpenAPI tersedia di `openapi.json`).

### Autentikasi & Endpoint
- **Endpoint:** `POST /predict`
- **Header Wajib:** `x-api-key: rahasia-baf-2026`
- **Parameter:** 24 fitur *mandatory* dan 6 fitur *optional* (fitur dengan kode data kosong `-1` di datasheet BAF).

### Bukti Pengujian (Swagger UI)

**1. Tampilan Awal Swagger UI (`/docs`)**
![Swagger UI](screenshots/BAF_Fraud_API.png)

**2. Request dengan `x-api-key` valid (`200 OK`)**
![Swagger 200 OK](screenshots/swagger_200_ok.png)

**3. Request tanpa `x-api-key` (`401 Unauthorized`)**
![Swagger 401 Unauthorized](screenshots/swagger_401_unauthorized.png)