# Pengenalan Objek (Metode Klasik & YOLO) — Gestur RPS dan Kartu Remi

Aplikasi Tugas 4 IF4073 Pemrosesan Citra Digital untuk pengenalan gestur batu-gunting-kertas (*rock-paper-scissors*, 3 kelas) dan kartu remi (*playing cards*, 52 kelas utuh) menggunakan **metode klasik** dan **YOLO** dalam satu GUI terpadu.

Proyek ini memakai arsip **dataset resmi IF4073** di `IF4073-Tugas4-Dataset` (split `train`/`valid`/`test` bawaan tanpa dibagi ulang; `test` hanya dipakai untuk evaluasi akhir).

## Dependensi & Environment (`uv`)

- **Python**: `>= 3.10` (teruji pada CPython 3.12)
- **Library utama**: `opencv-python`, `numpy`, `scikit-image`, `scikit-learn`, `joblib`, `pyyaml`, `matplotlib`, `pillow`, `ultralytics`
- **Model**:
  - Metode klasik RPS: Viola-Jones (supresi wajah) + segmentasi kulit + multi-scale HOG & LBP + SVM (`models/classic_rps.joblib`)
  - Metode klasik kartu remi: deteksi kontur & warp perspektif + HOG (sudut & kartu penuh) + fitur warna tinta + template matching sudut (NCC) + SVM (`models/classic_cards.joblib`)
  - Deep learning: pretrained `yolo11n.pt` di-fine-tune menjadi `model/rps/best.pt` dan `model/cards/best.pt`

Instalasi dependensi menggunakan `uv` (`pyproject.toml` dan `uv.lock`):

```bash
uv sync
```

## Metode Klasik (Training & Evaluasi)

Latih model klasik hanya pada `train` set (pemilihan hyperparameter memakai `valid` set):

```bash
uv run python classic_rps.py train --data IF4073-Tugas4-Dataset/rock-paper-scissors/data.yaml --out models/classic_rps.joblib
uv run python classic_cards.py train --data IF4073-Tugas4-Dataset/playing-cards/data.yaml --out models/classic_cards.joblib
```

Evaluasi pada `test` set resmi (menghasilkan `metrics.json`, `predictions.csv`, `confusion_matrix.png`, dan sampel visualisasi benar/salah di `eval_results/`):

```bash
uv run python evaluate_classic.py --problem rps --model models/classic_rps.joblib --data IF4073-Tugas4-Dataset/rock-paper-scissors/data.yaml --split test
uv run python evaluate_classic.py --problem cards --model models/classic_cards.joblib --data IF4073-Tugas4-Dataset/playing-cards/data.yaml --split test
```

Inferensi tunggal via CLI (opsional):

```bash
uv run python classic_rps.py predict --model models/classic_rps.joblib --image path/to/image.jpg --save-vis rps_vis.jpg
uv run python classic_cards.py predict --model models/classic_cards.joblib --image path/to/image.jpg --save-vis card_vis.jpg
```

## Metode YOLO (Training, Webcam, & Evaluasi)

```bash
uv run python train.py --data IF4073-Tugas4-Dataset/rock-paper-scissors/data.yaml --name rps --model yolo11n.pt --epochs 80 --imgsz 640 --batch 8 --device 0
uv run python train.py --data IF4073-Tugas4-Dataset/playing-cards/data.yaml --name cards --model yolo11n.pt --epochs 100 --imgsz 640 --batch 8 --device 0
```

Skrip webcam real-time mandiri (YOLO):

```bash
uv run python detect_webcam.py --weights model/rps/best.pt --camera 0 --conf 0.25
uv run python detect_webcam.py --weights model/cards/best.pt --camera 0 --conf 0.25
```

Evaluasi lengkap YOLO pada `test` set resmi (accuracy, macro F1, confusion matrix, waktu pemrosesan, serta mAP50 & mAP50–95):

```bash
uv run python evaluate_yolo.py --problem rps --weights model/rps/best.pt --data IF4073-Tugas4-Dataset/rock-paper-scissors/data.yaml --split test --conf 0.25 --device cpu
uv run python evaluate_yolo.py --problem cards --weights model/cards/best.pt --data IF4073-Tugas4-Dataset/playing-cards/data.yaml --split test --conf 0.25 --device cpu
```

## Menjalankan GUI Terpadu

```bash
uv run python gui.py
```

GUI menyediakan pemilihan metode (`Klasik` atau `YOLO`), pemilihan masalah (`Gestur RPS` atau `Kartu remi`), pemilihan file model, inferensi citra tunggal (termasuk tampilan pemrosesan antara untuk metode klasik dan bounding box/confidence untuk YOLO), waktu pemrosesan, serta webcam real-time untuk mode YOLO.
