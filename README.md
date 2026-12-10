# TomatoCare — Streamlit + YOLO11

Aplikasi untuk mengunggah foto daun tomat, menjalankan deteksi menggunakan model YOLO hasil training, menampilkan bounding box dan confidence, serta mengunduh gambar hasil dan tabel deteksi.

## Struktur folder

```text
tomato_streamlit_app/
├── app.py
├── requirements.txt
├── README.md
└── model/
    └── best.pt
```

Salin `best.pt` hasil training ke folder `model/` sehingga lokasinya menjadi `model/best.pt`.

## Menjalankan di Windows

1. Pastikan Python sudah terpasang.
2. Ekstrak folder proyek.
3. Buka Terminal / Command Prompt di folder `tomato_streamlit_app`.
4. (Disarankan) Buat virtual environment:

   ```powershell
   python -m venv .venv
   .venv\Scripts\activate
   ```

5. Install dependensi:

   ```powershell
   pip install -r requirements.txt
   ```

6. Jalankan aplikasi:

   ```powershell
   streamlit run app.py
   ```

7. Buka alamat lokal yang ditampilkan Streamlit, biasanya `http://localhost:8501`.

## Catatan

- Aplikasi ini menggunakan bobot YOLO11 Object Detection dari hasil training, bukan bobot pretrained awal.
- Aplikasi membutuhkan file `model/best.pt`. File model tidak disertakan di paket ini karena harus diambil dari hasil training pengguna.
- Opsional: salin `summary_metrics.csv` hasil evaluasi ke `model/summary_metrics.csv` agar metrik test tampil di sidebar.
- Untuk memilih file model dari lokasi lain, atur environment variable `YOLO_MODEL_PATH` sebelum menjalankan aplikasi.
