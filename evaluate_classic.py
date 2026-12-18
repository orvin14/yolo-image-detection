"""Evaluasi metode klasik (RPS / kartu remi) pada split test atau valid.

Menghitung accuracy, macro F1-score, confusion matrix, dan waktu pemrosesan
(preprocessing + inferensi, tanpa pemuatan model), serta menyimpan sampel benar/salah.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import joblib
import matplotlib
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import classic_cards
import classic_rps
from classic_common import iter_split, parse_yolo_label

PREDICTORS = {"rps": classic_rps.predict, "cards": classic_cards.predict}


def save_confusion_matrix(cm, classes, out_path, title):
    n = len(classes)
    fig_sz = (6, 5) if n <= 10 else (18, 16)
    fig, ax = plt.subplots(figsize=fig_sz)
    im = ax.imshow(cm, cmap="Blues", interpolation="nearest")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = np.arange(n)
    font_sz = 10 if n <= 10 else 6
    ax.set_xticks(ticks, labels=classes, rotation=90 if n > 10 else 0, fontsize=font_sz)
    ax.set_yticks(ticks, labels=classes, fontsize=font_sz)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Ground Truth")
    ax.set_title(title)

    thresh = cm.max() * 0.5 if cm.size else 0
    for i in range(n):
        for j in range(n):
            val = cm[i, j]
            if n > 10 and val == 0:
                continue
            color = "white" if val > thresh else "black"
            ax.text(j, i, str(val), ha="center", va="center", color=color, fontsize=font_sz)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def evaluate(problem, model_path, data_yaml, split="test", out_dir=None, n_samples=5):
    artifact = joblib.load(model_path)
    predict_fn = PREDICTORS[problem]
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
        try:
            res = predict_fn(bgr, artifact, return_vis=False)
            pred_cls = res["class_idx"] if res is not None else -1
            pred_label = res["label"] if res is not None else "FAILED"
            conf = float(res["confidence"]) if res is not None else 0.0
        except Exception:
            pred_cls, pred_label, conf = -1, "FAILED", 0.0
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        if pred_cls < 0 or pred_cls >= n_cls:
            failed += 1
        ok = pred_cls == gt_cls
        y_true.append(gt_cls)
        y_pred.append(pred_cls)
        times_ms.append(elapsed_ms)
        rows.append({
            "image": img_path.name,
            "true_label": classes[gt_cls],
            "pred_label": pred_label,
            "confidence": round(conf, 4),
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

    out = Path(out_dir or f"eval_results/classic_{problem}_{split}")
    out.mkdir(parents=True, exist_ok=True)
    metrics = {
        "problem": problem,
        "method": "classic",
        "split": split,
        "total_images": len(y_true),
        "failed_count": failed,
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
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
                          f"Confusion Matrix Klasik — {problem.upper()} ({split})")

    samples_dir = out / "samples"
    samples_dir.mkdir(exist_ok=True)
    for tag, group in (("benar", correct_paths), ("salah", wrong_paths)):
        for i, (img_path, gt_lbl, pred_lbl) in enumerate(group, 1):
            bgr = cv2.imread(str(img_path))
            vis = predict_fn(bgr, artifact, return_vis=True)["vis"]
            if vis is not None:
                cv2.imwrite(str(samples_dir / f"{tag}_{i}_gt-{gt_lbl}_pred-{pred_lbl}.jpg"), vis)

    print(f"[Eval Klasik {problem.upper()} | {split}] N={len(y_true)}, gagal={failed}")
    print(f"  Accuracy : {acc:.4f}")
    print(f"  Macro F1 : {macro_f1:.4f}")
    print(f"  Waktu    : {t_arr.mean():.2f} ms/citra (median {np.median(t_arr):.2f} ms)")
    print(f"  Hasil    : {out}")
    return metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--problem", required=True, choices=("rps", "cards"))
    p.add_argument("--model", required=True, help="Path ke model klasik .joblib")
    p.add_argument("--data", required=True, help="Path ke data.yaml dataset")
    p.add_argument("--split", default="test", choices=("test", "valid", "val"))
    p.add_argument("--out", help="Folder output hasil evaluasi")
    p.add_argument("--samples", type=int, default=5, help="Jumlah sampel benar & salah disimpan")
    args = p.parse_args()
    evaluate(args.problem, args.model, args.data, args.split, args.out, args.samples)


if __name__ == "__main__":
    main()
