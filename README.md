# YOLO: gestur RPS dan kartu remi

Skrip ini melatih dua model secara terpisah dari bobot YOLO pretrained umum, lalu menyediakan inferensi webcam untuk keduanya. Jalankan dari folder proyek.

## Setup dengan uv

```powershell
uv sync
```

Untuk training dengan GPU NVIDIA, pastikan PyTorch di environment memiliki dukungan CUDA. Jika perlu, install build PyTorch CUDA yang cocok dengan driver/perangkat sebelum training.

## Dataset

Ekstrak arsip resmi tanpa mengubah split. Contoh struktur (nama folder bisa disesuaikan):

```text
dataset/
  rock-paper-scissors/data.yaml
  playing-cards/data.yaml
```

Pastikan masing-masing `data.yaml` menunjuk ke train dan valid yang tersedia. Skrip memakai train untuk update bobot dan valid untuk evaluasi/pemilihan checkpoint; test tidak dipakai saat training.

## Training

```powershell
uv run python train.py --data dataset/rock-paper-scissors/data.yaml --name rps --epochs 80 --batch 8
uv run python train.py --data dataset/playing-cards/data.yaml --name cards --epochs 100 --batch 8
```

Model terbaik ada di `runs/detect/rps/weights/best.pt` dan `runs/detect/cards/weights/best.pt`. Sesuaikan `--device cpu` bila tidak memakai GPU, atau `--device 0` untuk GPU pertama.

## Bonus: webcam realtime

```powershell
uv run python detect_webcam.py --weights runs/detect/rps/weights/best.pt --camera 0 --conf 0.25
uv run python detect_webcam.py --weights runs/detect/cards/weights/best.pt --camera 0 --conf 0.25
```

Tampilan menunjukkan bounding box, kelas, confidence, dan FPS inferensi. Tekan `q` atau `Esc` untuk keluar. FPS hanya mencakup inferensi YOLO per frame, bukan klaim benchmark end-to-end.

## Catatan evaluasi tugas

## GUI utama

Jalankan `uv run python gui.py`. GUI memungkinkan memilih RPS atau kartu, memilih bobot, mengatur confidence threshold, membuka citra tunggal dengan hasil dan waktu proses, serta memulai/menghentikan webcam. Bobot default dicari di `runs/detect/rps/weights/best.pt` dan `runs/detect/cards/weights/best.pt`; tombol **Pilih…** dapat digunakan jika file berada di lokasi lain.

Untuk laporan, evaluasi **test set resmi** setelah model final dipilih. Gunakan `yolo val model=runs/detect/rps/weights/best.pt data=... split=test` (ulangi untuk kartu) guna memperoleh mAP50 dan mAP50–95. Accuracy/macro F1 kelas per citra perlu dihitung terpisah: ambil deteksi ber-confidence tertinggi per citra dan hitung deteksi kosong sebagai salah. Jangan gunakan nama file atau anotasi test sebagai masukan prediksi.
