"""Pengenalan gestur batu-gunting-kertas (RPS) dengan metode klasik:
Viola-Jones (supresi wajah), segmentasi kulit, multi-scale HOG + LBP, dan SVM.
"""
import argparse
from pathlib import Path

import cv2
import joblib
import numpy as np
from skimage.feature import local_binary_pattern
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import SVC

from classic_common import (
    box_iou,
    hog_features,
    hog_preview,
    hstack_vis,
    iter_split,
    l2_norm,
    pad_box,
    parse_yolo_label,
    softmax,
)

_FACE_CASCADE = False


def face_cascade():
    global _FACE_CASCADE
    if _FACE_CASCADE is False:
        _FACE_CASCADE = None
        if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
            xml = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
            if xml.is_file():
                _FACE_CASCADE = cv2.CascadeClassifier(str(xml))
    return _FACE_CASCADE


def lbp_hist(gray, p=8, r=1):
    lbp = local_binary_pattern(gray, p, r, method="uniform")
    hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, p + 3), range=(0, p + 2))
    hist = hist.astype(np.float32)
    return hist / (hist.sum() + 1e-6)


def detector_features(patch_bgr):
    gray = cv2.cvtColor(cv2.resize(patch_bgr, (64, 64)), cv2.COLOR_BGR2GRAY)
    return l2_norm(hog_features(gray, pixels_per_cell=(16, 16)))


def classifier_features(patch_bgr):
    gray = cv2.cvtColor(cv2.resize(patch_bgr, (64, 64)), cv2.COLOR_BGR2GRAY)
    hog_vec = l2_norm(hog_features(gray, pixels_per_cell=(8, 8)))
    lbp_vec = 0.5 * l2_norm(np.concatenate([lbp_hist(gray, 8, 1), lbp_hist(gray, 16, 2)]))
    return np.concatenate([hog_vec, lbp_vec])


def detect_faces(gray):
    cascade = face_cascade()
    if cascade is None:
        return []
    h, w = gray.shape[:2]
    min_sz = max(24, int(min(h, w) * 0.10))
    rects = cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(min_sz, min_sz))
    return [(int(x), int(y), int(x + fw), int(y + fh)) for (x, y, fw, fh) in rects]


def skin_mask(bgr, faces):
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m1 = cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127))
    m2 = cv2.inRange(hsv, (0, 25, 50), (35, 230, 255))
    mask = cv2.bitwise_and(m1, m2)
    h, w = mask.shape
    for box in faces:
        x1, y1, x2, y2 = pad_box(box, w, h, 0.15)
        mask[y1:y2, x1:x2] = 0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)


def propose_candidates(bgr):
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    faces = detect_faces(gray)
    mask = skin_mask(bgr, faces)

    boxes = []
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = 0.015 * h * w
    for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:4]:
        if cv2.contourArea(cnt) < min_area:
            break
        x, y, bw, bh = cv2.boundingRect(cnt)
        boxes.append(pad_box((x, y, x + bw, y + bh), w, h, 0.18))

    side = min(h, w)
    for scale, ratios in ((0.35, (1.0, 1.35, 0.75)), (0.55, (1.0, 1.35, 0.75)), (0.78, (1.0,))):
        for ratio in ratios:
            bw = min(w, max(32, int(side * scale * (ratio ** 0.5))))
            bh = min(h, max(32, int(side * scale / (ratio ** 0.5))))
            sx, sy = max(24, int(bw * 0.35)), max(24, int(bh * 0.35))
            xs = sorted(set(list(range(0, max(1, w - bw + 1), sx)) + [max(0, w - bw)]))
            ys = sorted(set(list(range(0, max(1, h - bh + 1), sy)) + [max(0, h - bh)]))
            for y in ys:
                for x in xs:
                    cand = (x, y, x + bw, y + bh)
                    if not any(box_iou(cand, f) > 0.55 for f in faces):
                        boxes.append(cand)

    boxes.append((0, 0, w, h))
    return boxes, mask, faces


def sample_negatives(bgr, gt_box, faces, rng, count=2):
    h, w = bgr.shape[:2]
    negs = [bgr[y1:y2, x1:x2] for (x1, y1, x2, y2) in faces if box_iou((x1, y1, x2, y2), gt_box) < 0.2]
    for _ in range(count * 12):
        if len(negs) >= count + len(faces):
            break
        win = int(min(h, w) * rng.uniform(0.28, 0.65))
        if win < 24 or w <= win or h <= win:
            continue
        x1 = int(rng.integers(0, w - win))
        y1 = int(rng.integers(0, h - win))
        cand = (x1, y1, x1 + win, y1 + win)
        if box_iou(cand, gt_box) < 0.2:
            negs.append(bgr[y1:y1 + win, x1:x1 + win])
    return negs[: count + 1]


def predict(bgr, artifact, return_vis=False):
    classes = artifact["classes"]
    boxes, mask, faces = propose_candidates(bgr)
    det_feats = np.asarray([detector_features(bgr[y1:y2, x1:x2]) for (x1, y1, x2, y2) in boxes])
    hand_scores = artifact["detector"].decision_function(det_feats)

    best_box = boxes[int(np.argmax(hand_scores))]
    x1, y1, x2, y2 = best_box
    roi = bgr[y1:y2, x1:x2]

    cls_scores = artifact["classifier"].decision_function([classifier_features(roi)])[0]
    probs = softmax(cls_scores)
    pred_idx = int(np.argmax(probs))
    conf = float(probs[pred_idx])
    label = classes[pred_idx]

    vis = None
    if return_vis:
        overlay = bgr.copy()
        for (fx1, fy1, fx2, fy2) in faces:
            cv2.rectangle(overlay, (fx1, fy1), (fx2, fy2), (255, 140, 0), 2)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 220, 0), 2)
        cv2.putText(overlay, f"{label} ({conf:.2f})", (x1, max(22, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 0), 2, cv2.LINE_AA)
        roi_gray = cv2.cvtColor(cv2.resize(roi, (128, 128)), cv2.COLOR_BGR2GRAY)
        vis = hstack_vis([
            ("Input + ROI", overlay),
            ("Segmentasi Kulit", mask),
            ("Fitur HOG (ROI)", hog_preview(roi_gray)),
        ])

    return {"label": label, "class_idx": pred_idx, "confidence": conf, "box": best_box, "vis": vis}


def train(data_yaml, out_path="models/classic_rps.joblib", seed=42):
    train_items, classes = iter_split(data_yaml, "train")
    valid_items, _ = iter_split(data_yaml, "valid")
    n_cls = len(classes)
    rng = np.random.default_rng(seed)

    x_det, y_det, x_cls, y_cls = [], [], [], []
    for img_path, lbl_path in train_items:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        cls, box = parse_yolo_label(lbl_path, w, h)
        if cls is None:
            continue
        for pad in (0.10, 0.22):
            x1, y1, x2, y2 = pad_box(box, w, h, pad)
            roi = bgr[y1:y2, x1:x2]
            for aug in (roi, cv2.flip(roi, 1)):
                x_det.append(detector_features(aug))
                y_det.append(1)
                x_cls.append(classifier_features(aug))
                y_cls.append(cls)
        faces = detect_faces(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
        for neg in sample_negatives(bgr, box, faces, rng, count=2):
            x_det.append(detector_features(neg))
            y_det.append(0)

    x_det, y_det = np.asarray(x_det), np.asarray(y_det)
    x_cls, y_cls = np.asarray(x_cls), np.asarray(y_cls)
    print(f"[RPS] Train samples: {len(x_cls)} positif, {int((y_det == 0).sum())} negatif")

    best_key, best_artifact = (-1.0, -1.0), None
    for c_val in (2.0, 8.0, 16.0):
        detector = SVC(C=c_val, kernel="rbf", class_weight="balanced", random_state=seed)
        classifier = SVC(C=c_val, kernel="rbf", decision_function_shape="ovr", class_weight="balanced", random_state=seed)
        detector.fit(x_det, y_det)
        classifier.fit(x_cls, y_cls)
        artifact = {"problem": "rps", "classes": classes, "detector": detector, "classifier": classifier, "C": c_val}

        y_true, y_pred = [], []
        for img_path, lbl_path in valid_items:
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                continue
            cls, _ = parse_yolo_label(lbl_path, bgr.shape[1], bgr.shape[0])
            if cls is None:
                continue
            y_true.append(cls)
            y_pred.append(predict(bgr, artifact)["class_idx"])
        val_f1 = f1_score(y_true, y_pred, labels=list(range(n_cls)), average="macro", zero_division=0)
        val_acc = accuracy_score(y_true, y_pred)
        print(f"[RPS] Valid C={c_val}: acc={val_acc:.4f}, macro_f1={val_f1:.4f}")
        if (val_f1, val_acc) > best_key:
            best_key, best_artifact = (val_f1, val_acc), artifact

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_artifact, out, compress=3)
    print(f"[RPS] Model tersimpan di {out} (C={best_artifact['C']}, valid macro_f1={best_key[0]:.4f})")
    return best_artifact


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--data", required=True, help="Path ke data.yaml RPS")
    tr.add_argument("--out", default="models/classic_rps.joblib")
    pr = sub.add_parser("predict")
    pr.add_argument("--model", default="models/classic_rps.joblib")
    pr.add_argument("--image", required=True)
    pr.add_argument("--save-vis", help="Simpan visualisasi pemrosesan antara")
    args = p.parse_args()

    if args.cmd == "train":
        train(args.data, args.out)
    else:
        artifact = joblib.load(args.model)
        bgr = cv2.imread(args.image)
        if bgr is None:
            raise FileNotFoundError(f"Citra tidak dapat dibaca: {args.image}")
        res = predict(bgr, artifact, return_vis=bool(args.save_vis))
        print(f"Prediksi: {res['label']} (confidence={res['confidence']:.3f})")
        if args.save_vis and res["vis"] is not None:
            cv2.imwrite(args.save_vis, res["vis"])


if __name__ == "__main__":
    main()
