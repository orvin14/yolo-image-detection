"""Evaluasi YOLO pada split test/valid untuk perbandingan adil dengan metode klasik.

Menghitung accuracy, macro F1-score (1 deteksi confidence tertinggi per citra;
gagal deteksi dihitung salah), confusion matrix, waktu pemrosesan (tanpa load model),
serta mAP50 dan mAP50-95 menggunakan evaluasi object detection standar Ultralytics.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from ultralytics import YOLO

from classic_common import iter_split, parse_yolo_label
from evaluate_classic import save_confusion_matrix


def evaluate(problem, weights, data_yaml, split="test", conf=0.25, device="cpu", out_dir=None, n_samples=5):
    model = YOLO(weights)
    items, classes = iter_split(data_yaml, split)
    n_cls = len(classes)

    y_true, y_pred, times_ms, rows = [], [], [], []
    correct_paths, wrong_paths = [], []
    failed = 0

    for img_path, lbl_path in items:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        gt_cls, _ = parse_yolo_label(lbl_path, bgr.shape[1], bgr.shape[0])
        if gt_cls is None:
            continue

        start = time.perf_counter()
        res = model.predict(bgr, conf=conf, device=device, verbose=False)[0]
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        if len(res.boxes) > 0:
            best_i = int(res.boxes.conf.argmax())
            pred_cls = int(res.boxes.cls[best_i])
            pred_label = classes[pred_cls] if 0 <= pred_cls < n_cls else str(pred_cls)
            pred_conf = float(res.boxes.conf[best_i])
        else:
            pred_cls, pred_label, pred_conf = -1, "FAILED", 0.0
            failed += 1

        ok = pred_cls == gt_cls
        y_true.append(gt_cls)
        y_pred.append(pred_cls)
        times_ms.append(elapsed_ms)
        rows.append({
            "image": img_path.name,
            "true_label": classes[gt_cls],
            "pred_label": pred_label,
            "confidence": round(pred_conf, 4),
            "correct": ok,
            "time_ms": round(elapsed_ms, 2),
        })
        if ok and len(correct_paths) < n_samples:
            correct_paths.append((img_path, classes[gt_cls], pred_label))
        elif not ok and len(wrong_paths) < n_samples:
            wrong_paths.append((img_path, classes[gt_cls], pred_label))

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=list(range(n_cls)), average="macro", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_cls)))
    t_arr = np.asarray(times_ms, dtype=np.float64)

    val_res = model.val(data=str(Path(data_yaml).expanduser().resolve()), split=split, device=device, plots=False, verbose=False)
    map50 = float(val_res.box.map50)
    map50_95 = float(val_res.box.map)

    out = Path(out_dir or f"eval_results/yolo_{problem}_{split}")
    out.mkdir(parents=True, exist_ok=True)
    metrics = {
        "problem": problem,
        "method": "yolo",
        "weights": str(weights),
        "split": split,
        "conf": conf,
        "device": device,
        "total_images": len(y_true),
        "failed_count": failed,
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "mAP50": round(map50, 4),
        "mAP50_95": round(map50_95, 4),
        "time_ms": {
            "mean": round(float(t_arr.mean()), 2),
            "median": round(float(np.median(t_arr)), 2),
            "std": round(float(t_arr.std()), 2),
            "min": round(float(t_arr.min()), 2),
            "max": round(float(t_arr.max()), 2),
        },
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    if rows:
        with (out / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    save_confusion_matrix(cm, classes, out / "confusion_matrix.png",
                          f"Confusion Matrix YOLO — {problem.upper()} ({split})")

    samples_dir = out / "samples"
    samples_dir.mkdir(exist_ok=True)
    for tag, group in (("benar", correct_paths), ("salah", wrong_paths)):
        for i, (img_path, gt_lbl, pred_lbl) in enumerate(group, 1):
            bgr = cv2.imread(str(img_path))
            vis = model.predict(bgr, conf=conf, device=device, verbose=False)[0].plot()
            cv2.imwrite(str(samples_dir / f"{tag}_{i}_gt-{gt_lbl}_pred-{pred_lbl}.jpg"), vis)

    print(f"[Eval YOLO {problem.upper()} | {split}] N={len(y_true)}, gagal={failed}")
    print(f"  Accuracy : {acc:.4f} | Macro F1 : {macro_f1:.4f}")
    print(f"  mAP50    : {map50:.4f} | mAP50-95 : {map50_95:.4f}")
    print(f"  Waktu    : {t_arr.mean():.2f} ms/citra (median {np.median(t_arr):.2f} ms)")
    print(f"  Hasil    : {out}")
    return metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--problem", required=True, choices=("rps", "cards"))
    p.add_argument("--weights", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--split", default="test", choices=("test", "valid", "val"))
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out")
    p.add_argument("--samples", type=int, default=5)
    args = p.parse_args()
    evaluate(args.problem, args.weights, args.data, args.split, args.conf, args.device, args.out, args.samples)


if __name__ == "__main__":
    main()
