# YOLO: gestur RPS dan kartu remi

Proyek ini memakai arsip **dataset resmi IF4073** yang sudah tersedia di `IF4073-Tugas4-Dataset`. Dataset mempunyai split train/valid/test; training hanya memakai train dan valid. Test disimpan untuk evaluasi akhir.

## Environment

Pakai venv GPU yang sudah disiapkan. Dari folder proyek di PowerShell:

```powershell
..\.venvs\yolo-gpu\Scripts\python.exe -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA tidak tersedia')"
```

## Training GPU

Jalankan satu per satu dari folder `yolo-image-detection`:

```powershell
..\.venvs\yolo-gpu\Scripts\python.exe train.py --data IF4073-Tugas4-Dataset/rock-paper-scissors/data.yaml --name rps --model yolo11n.pt --epochs 80 --imgsz 640 --batch 8 --device 0
..\.venvs\yolo-gpu\Scripts\python.exe train.py --data IF4073-Tugas4-Dataset/playing-cards/data.yaml --name cards --model yolo11n.pt --epochs 100 --imgsz 640 --batch 8 --device 0
```

Best weights tersimpan di `runs/detect/rps/weights/best.pt` dan `runs/detect/cards/weights/best.pt`. Kurangi batch jika GPU kehabisan memori. Periksa log Ultralytics untuk memastikan perangkat yang dipilih adalah GPU.

## GUI dan webcam realtime

```powershell
..\.venvs\yolo-gpu\Scripts\python.exe gui.py
```

GUI menyediakan pemilihan RPS/kartu, bobot, confidence threshold, inferensi gambar tunggal dengan bounding box/label/confidence/waktu proses, serta webcam. Bobot default menunjuk ke model resmi hasil training di atas. Bila Tcl/Tk belum ditemukan pada instalasi Python, set `TCL_LIBRARY` dan `TK_LIBRARY` sesuai instruksi yang sudah dibahas, atau jalankan skrip webcam mandiri:

```powershell
..\.venvs\yolo-gpu\Scripts\python.exe detect_webcam.py --weights runs/detect/rps/weights/best.pt --camera 0 --conf 0.25
..\.venvs\yolo-gpu\Scripts\python.exe detect_webcam.py --weights runs/detect/cards/weights/best.pt --camera 0 --conf 0.25
```

## Evaluasi

Evaluasi mAP pada test set resmi setelah checkpoint dipilih dari validasi:

```powershell
..\.venvs\yolo-gpu\Scripts\yolo.exe val model=runs/detect/rps/weights/best.pt data=IF4073-Tugas4-Dataset/rock-paper-scissors/data.yaml split=test device=0
..\.venvs\yolo-gpu\Scripts\yolo.exe val model=runs/detect/cards/weights/best.pt data=IF4073-Tugas4-Dataset/playing-cards/data.yaml split=test device=0
```

Untuk accuracy/macro F1 per citra, gunakan satu deteksi ber-confidence tertinggi; deteksi kosong dihitung salah. Jangan memakai nama file atau anotasi test untuk membentuk prediksi.

