"""GUI YOLO untuk citra tunggal dan deteksi webcam RPS/kartu remi."""
import argparse
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk
from ultralytics import YOLO


DEFAULT_WEIGHTS = {
    "Gestur RPS": "runs/detect/rps/weights/best.pt",
    "Kartu remi": "runs/detect/cards/weights/best.pt",
}


class DetectorApp:
    def __init__(self, root):
        self.root = root
        root.title("Pengenalan Objek YOLO — RPS & Kartu Remi")
        root.geometry("1100x760")
        self.problem = tk.StringVar(value="Gestur RPS")
        self.weights = tk.StringVar(value=DEFAULT_WEIGHTS[self.problem.get()])
        self.conf = tk.DoubleVar(value=0.25)
        self.status = tk.StringVar(value="Pilih bobot hasil training, lalu buka gambar atau mulai webcam.")
        self.model = None
        self.model_path = None
        self.camera = None
        self.webcam_running = False
        self.photo = None
        self._build()

    def _build(self):
        bar = ttk.Frame(self.root, padding=10)
        bar.pack(fill="x")
        ttk.Label(bar, text="Masalah:").pack(side="left")
        selector = ttk.Combobox(bar, textvariable=self.problem, values=list(DEFAULT_WEIGHTS),
                                state="readonly", width=15)
        selector.pack(side="left", padx=(5, 12))
        selector.bind("<<ComboboxSelected>>", self._problem_changed)
        ttk.Label(bar, text="Bobot:").pack(side="left")
        ttk.Entry(bar, textvariable=self.weights, width=48).pack(side="left", padx=5)
        ttk.Button(bar, text="Pilih…", command=self._pick_weights).pack(side="left")
        ttk.Label(bar, text="Confidence:").pack(side="left", padx=(14, 3))
        ttk.Spinbox(bar, from_=0.01, to=0.99, increment=0.05, textvariable=self.conf,
                    width=5).pack(side="left")

        actions = ttk.Frame(self.root, padding=(10, 0, 10, 8))
        actions.pack(fill="x")
        ttk.Button(actions, text="Buka gambar", command=self.open_image).pack(side="left")
        ttk.Button(actions, text="Mulai webcam", command=self.start_webcam).pack(side="left", padx=8)
        ttk.Button(actions, text="Hentikan webcam", command=self.stop_webcam).pack(side="left")
        ttk.Label(actions, text="Tekan Q/Esc di jendela webcam untuk berhenti.").pack(side="right")

        self.canvas = ttk.Label(self.root, anchor="center", text="Hasil deteksi akan tampil di sini")
        self.canvas.pack(fill="both", expand=True, padx=10, pady=4)
        ttk.Label(self.root, textvariable=self.status, relief="sunken", anchor="w",
                  padding=6).pack(fill="x", side="bottom")

    def _problem_changed(self, _event=None):
        self.weights.set(DEFAULT_WEIGHTS[self.problem.get()])
        self.model = None

    def _pick_weights(self):
        path = filedialog.askopenfilename(title="Pilih YOLO weights", filetypes=[("YOLO weights", "*.pt"), ("Semua file", "*.*")])
        if path:
            self.weights.set(path)
            self.model = None

    def _get_model(self):
        path = str(Path(self.weights.get()).expanduser())
        if not Path(path).is_file():
            raise FileNotFoundError(f"Bobot tidak ditemukan: {path}\nLatih model dulu atau pilih file .pt.")
        if self.model is None or self.model_path != path:
            self.status.set("Memuat model…")
            self.root.update_idletasks()
            self.model = YOLO(path)
            self.model_path = path
        return self.model

    def open_image(self):
        path = filedialog.askopenfilename(title="Pilih citra", filetypes=[("Citra", "*.jpg *.jpeg *.png *.bmp"), ("Semua file", "*.*")])
        if not path:
            return
        try:
            model = self._get_model()
            frame = cv2.imread(path)
            if frame is None:
                raise ValueError("Berkas tidak dapat dibaca sebagai citra.")
            start = time.perf_counter()
            result = model.predict(frame, conf=float(self.conf.get()), verbose=False)[0]
            elapsed = time.perf_counter() - start
            self._show_frame(result.plot())
            detections = []
            for box in result.boxes:
                cls = int(box.cls[0])
                detections.append(f"{model.names[cls]} ({float(box.conf[0]):.2f})")
            summary = ", ".join(detections) if detections else "Tidak ada objek terdeteksi"
            self.status.set(f"{self.problem.get()} | {summary} | Waktu proses: {elapsed * 1000:.1f} ms")
        except Exception as exc:
            messagebox.showerror("Deteksi gagal", str(exc))

    def _show_frame(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        image.thumbnail((1050, 620))
        self.photo = ImageTk.PhotoImage(image)
        self.canvas.configure(image=self.photo, text="")

    def start_webcam(self):
        if self.webcam_running:
            return
        try:
            self._get_model()
            self.camera = cv2.VideoCapture(0)
            if not self.camera.isOpened():
                self.camera.release()
                self.camera = None
                raise RuntimeError("Webcam indeks 0 tidak dapat dibuka.")
            self.webcam_running = True
            self.status.set(f"Webcam aktif | {self.problem.get()} | tutup dengan Q/Esc atau tombol berhenti")
            threading.Thread(target=self._webcam_loop, daemon=True).start()
        except Exception as exc:
            messagebox.showerror("Webcam gagal", str(exc))

    def _webcam_loop(self):
        while self.webcam_running and self.camera is not None:
            ok, frame = self.camera.read()
            if not ok:
                break
            start = time.perf_counter()
            result = self.model.predict(frame, conf=float(self.conf.get()), verbose=False)[0]
            elapsed = time.perf_counter() - start
            rendered = result.plot()
            cv2.putText(rendered, f"{elapsed * 1000:.0f} ms | {1 / max(elapsed, 1e-9):.1f} FPS",
                        (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2, cv2.LINE_AA)
            self.root.after(0, self._show_frame, rendered)
            self.root.after(0, self.status.set,
                            f"Webcam | {self.problem.get()} | inferensi {elapsed * 1000:.1f} ms")
        self.root.after(0, self.stop_webcam)

    def stop_webcam(self):
        self.webcam_running = False
        if self.camera is not None:
            self.camera.release()
            self.camera = None
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem", choices=("rps", "cards"), default="rps")
    args = parser.parse_args()
    root = tk.Tk()
    app = DetectorApp(root)
    if args.problem == "cards":
        app.problem.set("Kartu remi")
        app.weights.set(DEFAULT_WEIGHTS["Kartu remi"])
    root.protocol("WM_DELETE_WINDOW", lambda: (app.stop_webcam(), root.destroy()))
    root.mainloop()


if __name__ == "__main__":
    main()
