"""GUI terpadu pengenalan objek (metode klasik & YOLO) untuk gestur RPS dan kartu remi."""
import argparse
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import joblib
from PIL import Image, ImageTk

import classic_cards
import classic_rps

DEFAULT_MODELS = {
    ("Klasik", "Gestur RPS"): "models/classic_rps.joblib",
    ("Klasik", "Kartu remi"): "models/classic_cards.joblib",
    ("YOLO", "Gestur RPS"): "model/rps/best.pt",
    ("YOLO", "Kartu remi"): "model/cards/best.pt",
}
CLASSIC_PREDICTORS = {
    "Gestur RPS": classic_rps.predict,
    "Kartu remi": classic_cards.predict,
}


class DetectorApp:
    def __init__(self, root):
        self.root = root
        root.title("Pengenalan Objek — Metode Klasik & YOLO (RPS & Kartu Remi)")
        root.geometry("1160x760")
        self.method = tk.StringVar(value="Klasik")
        self.problem = tk.StringVar(value="Gestur RPS")
        self.weights = tk.StringVar(value=DEFAULT_MODELS[(self.method.get(), self.problem.get())])
        self.conf = tk.DoubleVar(value=0.25)
        self.status = tk.StringVar(value="Pilih metode dan model, lalu buka gambar.")
        self.model = None
        self.model_key = None
        self.camera = None
        self.webcam_running = False
        self.photo = None
        self._build()
        self._sync_controls()

    def _build(self):
        bar = ttk.Frame(self.root, padding=10)
        bar.pack(fill="x")
        ttk.Label(bar, text="Metode:").pack(side="left")
        m_box = ttk.Combobox(bar, textvariable=self.method, values=["Klasik", "YOLO"], state="readonly", width=9)
        m_box.pack(side="left", padx=(4, 10))
        m_box.bind("<<ComboboxSelected>>", self._selection_changed)

        ttk.Label(bar, text="Masalah:").pack(side="left")
        p_box = ttk.Combobox(bar, textvariable=self.problem, values=["Gestur RPS", "Kartu remi"], state="readonly", width=13)
        p_box.pack(side="left", padx=(4, 10))
        p_box.bind("<<ComboboxSelected>>", self._selection_changed)

        ttk.Label(bar, text="Model:").pack(side="left")
        ttk.Entry(bar, textvariable=self.weights, width=42).pack(side="left", padx=5)
        ttk.Button(bar, text="Pilih…", command=self._pick_weights).pack(side="left")

        ttk.Label(bar, text="Confidence:").pack(side="left", padx=(12, 3))
        self.conf_spin = ttk.Spinbox(bar, from_=0.01, to=0.99, increment=0.05, textvariable=self.conf, width=5)
        self.conf_spin.pack(side="left")

        actions = ttk.Frame(self.root, padding=(10, 0, 10, 8))
        actions.pack(fill="x")
        ttk.Button(actions, text="Buka gambar", command=self.open_image).pack(side="left")
        self.btn_start_cam = ttk.Button(actions, text="Mulai webcam", command=self.start_webcam)
        self.btn_start_cam.pack(side="left", padx=8)
        self.btn_stop_cam = ttk.Button(actions, text="Hentikan webcam", command=self.stop_webcam)
        self.btn_stop_cam.pack(side="left")
        self.cam_hint = ttk.Label(actions, text="Mode klasik menampilkan citra masukan & pemrosesan antara.")
        self.cam_hint.pack(side="right")

        self.canvas = ttk.Label(self.root, anchor="center", text="Hasil pengenalan akan tampil di sini")
        self.canvas.pack(fill="both", expand=True, padx=10, pady=4)
        ttk.Label(self.root, textvariable=self.status, relief="sunken", anchor="w", padding=6).pack(fill="x", side="bottom")

    def _sync_controls(self):
        is_yolo = self.method.get() == "YOLO"
        state = "normal" if is_yolo else "disabled"
        self.conf_spin.configure(state=state)
        self.btn_start_cam.configure(state=state)
        self.btn_stop_cam.configure(state=state)
        self.cam_hint.configure(
            text="Webcam aktif khusus mode YOLO." if is_yolo else "Mode klasik menampilkan citra masukan & pemrosesan antara."
        )

    def _selection_changed(self, _event=None):
        self.stop_webcam()
        self.weights.set(DEFAULT_MODELS[(self.method.get(), self.problem.get())])
        self.model = None
        self.model_key = None
        self._sync_controls()

    def _pick_weights(self):
        ftypes = [("Model Klasik", "*.joblib"), ("Semua file", "*.*")] if self.method.get() == "Klasik" else [("YOLO weights", "*.pt"), ("Semua file", "*.*")]
        path = filedialog.askopenfilename(title="Pilih file model", filetypes=ftypes)
        if path:
            self.weights.set(path)
            self.model = None
            self.model_key = None

    def _get_model(self):
        method = self.method.get()
        path = str(Path(self.weights.get()).expanduser())
        if not Path(path).is_file():
            raise FileNotFoundError(f"Model tidak ditemukan: {path}\nLatih model dulu atau pilih file model yang sesuai.")
        key = (method, path)
        if self.model is None or self.model_key != key:
            self.status.set("Memuat model…")
            self.root.update_idletasks()
            if method == "Klasik":
                self.model = joblib.load(path)
            else:
                from ultralytics import YOLO
                self.model = YOLO(path)
            self.model_key = key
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
            if self.method.get() == "Klasik":
                predict_fn = CLASSIC_PREDICTORS[self.problem.get()]
                start = time.perf_counter()
                res = predict_fn(frame, model, return_vis=True)
                elapsed = time.perf_counter() - start
                self._show_frame(res["vis"] if res["vis"] is not None else frame)
                self.status.set(
                    f"{self.problem.get()} (Klasik) | Prediksi: {res['label']} ({res['confidence']:.2f}) | Waktu proses: {elapsed * 1000:.1f} ms"
                )
            else:
                start = time.perf_counter()
                result = model.predict(frame, conf=float(self.conf.get()), verbose=False)[0]
                elapsed = time.perf_counter() - start
                self._show_frame(result.plot())
                detections = [f"{model.names[int(b.cls[0])]} ({float(b.conf[0]):.2f})" for b in result.boxes]
                summary = ", ".join(detections) if detections else "Tidak ada objek terdeteksi"
                self.status.set(f"{self.problem.get()} (YOLO) | {summary} | Waktu proses: {elapsed * 1000:.1f} ms")
        except Exception as exc:
            messagebox.showerror("Pengenalan gagal", str(exc))

    def _show_frame(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        image.thumbnail((1120, 620))
        self.photo = ImageTk.PhotoImage(image)
        self.canvas.configure(image=self.photo, text="")

    def start_webcam(self):
        if self.webcam_running or self.method.get() != "YOLO":
            return
        try:
            self._get_model()
            self.camera = cv2.VideoCapture(0)
            if not self.camera.isOpened():
                self.camera.release()
                self.camera = None
                raise RuntimeError("Webcam indeks 0 tidak dapat dibuka.")
            self.webcam_running = True
            self.status.set(f"Webcam aktif | {self.problem.get()} | tekan tombol Hentikan webcam untuk berhenti")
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
    parser.add_argument("--method", choices=("classic", "yolo"), default="classic")
    parser.add_argument("--problem", choices=("rps", "cards"), default="rps")
    args = parser.parse_args()
    root = tk.Tk()
    app = DetectorApp(root)
    app.method.set("YOLO" if args.method == "yolo" else "Klasik")
    app.problem.set("Kartu remi" if args.problem == "cards" else "Gestur RPS")
    app._selection_changed()
    root.protocol("WM_DELETE_WINDOW", lambda: (app.stop_webcam(), root.destroy()))
    root.mainloop()


if __name__ == "__main__":
    main()
