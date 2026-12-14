# Aplikasi Perbandingan Deteksi YOLO (Streamlit + ONNX)

Halaman untuk membandingkan beberapa model YOLO sekaligus. Semua model mendeteksi
gambar yang sama dengan threshold yang sama. Hasilnya ditampilkan berdampingan
bersama waktu inferensi, jumlah objek per kelas, dan confidence.

## Struktur folder

```
yolo-compare-app/
├── app.py            # halaman Streamlit
├── detector.py       # pembungkus model YOLO ONNX (preprocess, inferensi, NMS, gambar kotak)
├── requirements.txt
└── models/           # taruh file .onnx di sini
    ├── yolov5s.onnx
    ├── yolov8s.onnx
    ├── yolo11s.onnx
    └── classes.txt   # opsional, satu nama kelas per baris
```

Nama file `.onnx` dipakai sebagai nama model di aplikasi, jadi beri nama yang jelas.

## Menjalankan

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Nama kelas

Urutan pencarian nama kelas:
1. `models/<nama_model>.txt`, misalnya `yolov8s.txt` untuk `yolov8s.onnx`
2. `models/classes.txt`, dipakai semua model
3. Metadata di dalam file ONNX (otomatis ada jika di-export dengan ultralytics)

## Format model yang didukung

Format dikenali otomatis. Jika hasil terlihat salah, pilih manual di sidebar → *Lanjutan*.

| Format | Model | Bentuk output |
|---|---|---|
| YOLOv8 / v9 / 11 / v12 | export ultralytics standar | `(1, 4+nc, N)` |
| YOLOv5 / v7 | export standar tanpa NMS | `(1, N, 5+nc)` |
| End-to-end | YOLOv10 / YOLO26 dengan `nms=False`, atau export dengan `nms=True` | `(1, K, 6)` |

Hanya untuk model deteksi (bukan segmentasi, pose, atau klasifikasi).

## Catatan pengukuran waktu

- Setiap model dijalankan 1 kali warm-up (tidak dihitung), lalu diulang sesuai slider
  *Pengulangan inferensi*. Yang ditampilkan adalah rata-rata ± simpangan baku.
- Waktu diukur di perangkat yang menjalankan aplikasi, jadi bisa berbeda dari FPS saat
  validasi di GPU. Gunakan execution provider yang sama untuk semua model.
