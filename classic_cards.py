"""Pengenalan kartu remi (52 kelas utuh) dengan metode klasik:
deteksi kontur + koreksi perspektif, HOG (sudut & kartu penuh), fitur warna tinta,
template matching sudut (NCC), dan SVM.
"""
import argparse
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import SVC

from classic_common import (
    hog_features,
    hog_preview,
    hstack_vis,
    iter_split,
    l2_norm,
    pad_box,
    parse_yolo_label,
    softmax,
)

CARD_W, CARD_H = 200, 300
CORNER_SIZE = (40, 64)


def order_corners(pts):
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)


def warp_card(bgr, quad):
    pts = order_corners(quad)
    w_est = 0.5 * (np.linalg.norm(pts[1] - pts[0]) + np.linalg.norm(pts[2] - pts[3]))
    h_est = 0.5 * (np.linalg.norm(pts[3] - pts[0]) + np.linalg.norm(pts[2] - pts[1]))
    if w_est > h_est:
        pts = np.roll(pts, -1, axis=0)
    dst = np.array([[0, 0], [CARD_W - 1, 0], [CARD_W - 1, CARD_H - 1], [0, CARD_H - 1]], dtype=np.float32)
    mat = cv2.getPerspectiveTransform(pts, dst)
    return cv2.warpPerspective(bgr, mat, (CARD_W, CARD_H))


def _quad_from_contour(cnt):
    peri = cv2.arcLength(cnt, True)
    for eps in (0.02, 0.03, 0.04, 0.05):
        approx = cv2.approxPolyDP(cnt, eps * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return approx.reshape(4, 2).astype(np.float32)
    return cv2.boxPoints(cv2.minAreaRect(cnt)).astype(np.float32)


def locate_card(bgr):
    h, w = bgr.shape[:2]
    img_area = float(h * w)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    v_thresh = max(135, int(np.percentile(hsv[:, :, 2], 65)))
    m_white = cv2.inRange(hsv, (0, 0, v_thresh), (180, 95, 255))
    _, m_otsu = cv2.threshold(lab[:, :, 0], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)

    k5 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    k9 = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    maps = [
        cv2.morphologyEx(cv2.morphologyEx(m_white, cv2.MORPH_CLOSE, k9), cv2.MORPH_OPEN, k5),
        cv2.morphologyEx(cv2.morphologyEx(m_otsu, cv2.MORPH_CLOSE, k9), cv2.MORPH_OPEN, k5),
        cv2.morphologyEx(cv2.dilate(edges, k5), cv2.MORPH_CLOSE, k9),
    ]

    best_score, best_quad = -1.0, None
    for bmap in maps:
        contours, _ = cv2.findContours(bmap, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:8]:
            area = cv2.contourArea(cnt)
            if area < 0.025 * img_area or area > 0.94 * img_area:
                continue
            quad = order_corners(_quad_from_contour(cnt))
            q_area = cv2.contourArea(quad)
            if q_area < 0.025 * img_area:
                continue
            rect_fill = min(1.0, area / max(q_area, 1.0))
            if rect_fill < 0.72:
                continue
            e1 = np.linalg.norm(quad[1] - quad[0])
            e2 = np.linalg.norm(quad[3] - quad[0])
            aspect = min(e1, e2) / max(e1, e2, 1e-6)
            if aspect < 0.45 or aspect > 0.92:
                continue

            cmask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillConvexPoly(cmask, quad.astype(np.int32), 255)
            mean_v = cv2.mean(hsv[:, :, 2], mask=cmask)[0] / 255.0
            mean_s = cv2.mean(hsv[:, :, 1], mask=cmask)[0] / 255.0
            whiteness = max(0.0, mean_v - 0.5 * mean_s)
            aspect_score = max(0.0, 1.0 - abs(aspect - 0.71) / 0.35)
            score = 0.35 * aspect_score + 0.30 * rect_fill + 0.35 * whiteness
            if score > best_score:
                best_score, best_quad = score, quad

    if best_quad is None:
        return cv2.resize(bgr, (CARD_W, CARD_H)), None
    return warp_card(bgr, best_quad), best_quad


def extract_corner(card_bgr):
    roi = card_bgr[4:100, 4:62]
    gray = cv2.cvtColor(cv2.resize(roi, CORNER_SIZE), cv2.COLOR_BGR2GRAY)
    return roi, gray


def normalize_template(gray):
    vec = gray.astype(np.float32).ravel()
    vec -= vec.mean()
    return vec / (np.linalg.norm(vec) + 1e-6)


def ink_color_features(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    ink = gray < 180
    ink_ratio = float(ink.mean())
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    b, g, r = cv2.split(bgr.astype(np.float32))
    redness = r - np.maximum(g, b)
    sel = ink if ink.sum() >= 10 else np.ones_like(ink, dtype=bool)
    red_ratio = float((redness[sel] > 35).mean())
    a_vals, b_vals = lab[:, :, 1][sel] / 255.0, lab[:, :, 2][sel] / 255.0
    return np.array([ink_ratio, red_ratio, a_vals.mean(), a_vals.std(), b_vals.mean()], dtype=np.float32)


def extract_features(card_bgr):
    card_rot = cv2.rotate(card_bgr, cv2.ROTATE_180)
    c1_bgr, c1_gray = extract_corner(card_bgr)
    c2_bgr, c2_gray = extract_corner(card_rot)

    corner_hog = l2_norm(0.5 * (hog_features(c1_gray, (8, 8)) + hog_features(c2_gray, (8, 8))))
    g1 = cv2.cvtColor(cv2.resize(card_bgr, (64, 96)), cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(cv2.resize(card_rot, (64, 96)), cv2.COLOR_BGR2GRAY)
    full_hog = 0.7 * l2_norm(0.5 * (hog_features(g1, (16, 16)) + hog_features(g2, (16, 16))))

    color_corner = 0.5 * (ink_color_features(c1_bgr) + ink_color_features(c2_bgr))
    color_full = ink_color_features(card_bgr)
    color_vec = 0.5 * l2_norm(np.concatenate([color_corner, color_full]))
    feat = np.concatenate([corner_hog, full_hog, color_vec])
    corner_vecs = (normalize_template(c1_gray), normalize_template(c2_gray))
    return feat, corner_vecs, c1_gray


def _score_card(feat, corner_vecs, artifact):
    scores = artifact["classifier"].decision_function([feat])[0]
    if np.ndim(scores) == 0:
        scores = np.array([-scores, scores])
    svm_p = softmax(scores)

    templates = artifact["templates"]
    ncc = 0.5 * (templates @ corner_vecs[0] + templates @ corner_vecs[1])
    tpl_p = softmax(ncc * 8.0)

    alpha = artifact["alpha"]
    return (1.0 - alpha) * svm_p + alpha * tpl_p


def predict(bgr, artifact, return_vis=False):
    classes = artifact["classes"]
    warped, quad = locate_card(bgr)
    feat, corner_vecs, corner_gray = extract_features(warped)
    probs = _score_card(feat, corner_vecs, artifact)
    pred_idx = int(np.argmax(probs))
    conf = float(probs[pred_idx])
    label = classes[pred_idx]

    vis = None
    if return_vis:
        overlay = bgr.copy()
        if quad is not None:
            pts = quad.astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(overlay, [pts], True, (0, 220, 0), 3)
            tx, ty = int(quad[:, 0].min()), max(24, int(quad[:, 1].min()) - 8)
        else:
            tx, ty = 12, 30
        cv2.putText(overlay, f"{label} ({conf:.2f})", (tx, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 220, 0), 2, cv2.LINE_AA)

        warped_ann = warped.copy()
        cv2.rectangle(warped_ann, (4, 4), (62, 100), (0, 210, 255), 2)
        tpl = artifact["template_imgs"][pred_idx]
        corner_pair = np.hstack([cv2.resize(corner_gray, (80, 128)), cv2.resize(tpl, (80, 128))])
        vis = hstack_vis([
            ("Input + Kontur", overlay),
            ("Warp Perspektif", warped_ann),
            ("Corner | Template", corner_pair),
            ("HOG Corner", hog_preview(cv2.resize(corner_gray, (80, 128)))),
        ])

    return {"label": label, "class_idx": pred_idx, "confidence": conf, "quad": quad, "vis": vis}


def _extract_train_card(bgr, gt_box):
    h, w = bgr.shape[:2]
    x1, y1, x2, y2 = pad_box(gt_box, w, h, 0.15)
    crop = bgr[y1:y2, x1:x2]
    warped, quad = locate_card(crop)
    if quad is not None:
        return warped
    gx1, gy1, gx2, gy2 = gt_box
    return cv2.resize(bgr[gy1:gy2, gx1:gx2], (CARD_W, CARD_H))


def train(data_yaml, out_path="models/classic_cards.joblib", seed=42):
    train_items, classes = iter_split(data_yaml, "train")
    valid_items, _ = iter_split(data_yaml, "valid")
    n_cls = len(classes)

    x_train, y_train = [], []
    tpl_sum = np.zeros((n_cls, CORNER_SIZE[1], CORNER_SIZE[0]), dtype=np.float64)
    tpl_cnt = np.zeros(n_cls, dtype=np.int32)

    for img_path, lbl_path in train_items:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        cls, box = parse_yolo_label(lbl_path, bgr.shape[1], bgr.shape[0])
        if cls is None:
            continue
        card = _extract_train_card(bgr, box)
        feat, _, c1_gray = extract_features(card)
        _, c2_gray = extract_corner(cv2.rotate(card, cv2.ROTATE_180))
        x_train.append(feat)
        y_train.append(cls)
        tpl_sum[cls] += 0.5 * (c1_gray.astype(np.float64) + c2_gray.astype(np.float64))
        tpl_cnt[cls] += 1

    x_train, y_train = np.asarray(x_train), np.asarray(y_train)
    template_imgs = np.clip(tpl_sum / np.maximum(tpl_cnt[:, None, None], 1), 0, 255).astype(np.uint8)
    templates = np.asarray([normalize_template(img) for img in template_imgs], dtype=np.float32)
    print(f"[Cards] Train samples: {len(x_train)} ({n_cls} kelas)")

    # Ekstrak fitur validasi sekali (tetap hanya dari citra, tanpa label saat inferensi)
    val_feats, val_corners, val_true = [], [], []
    for img_path, lbl_path in valid_items:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        cls, _ = parse_yolo_label(lbl_path, bgr.shape[1], bgr.shape[0])
        if cls is None:
            continue
        warped, _ = locate_card(bgr)
        feat, cvecs, _ = extract_features(warped)
        val_feats.append(feat)
        val_corners.append(cvecs)
        val_true.append(cls)

    val_x = np.asarray(val_feats)
    val_ncc = np.asarray([0.5 * (templates @ c0 + templates @ c1) for c0, c1 in val_corners])
    val_tpl_p = np.asarray([softmax(row * 8.0) for row in val_ncc])

    best_key, best_artifact = (-1.0, -1.0), None
    for c_val in (1.0, 4.0, 16.0):
        clf = SVC(C=c_val, kernel="rbf", decision_function_shape="ovr", random_state=seed)
        clf.fit(x_train, y_train)
        raw_scores = clf.decision_function(val_x)
        if raw_scores.ndim == 1:
            raw_scores = np.column_stack([-raw_scores, raw_scores])
        val_svm_p = np.asarray([softmax(row) for row in raw_scores])

        for alpha in (0.0, 0.2, 0.4):
            probs = (1.0 - alpha) * val_svm_p + alpha * val_tpl_p
            val_pred = np.argmax(probs, axis=1)
            val_f1 = f1_score(val_true, val_pred, labels=list(range(n_cls)), average="macro", zero_division=0)
            val_acc = accuracy_score(val_true, val_pred)
            print(f"[Cards] Valid C={c_val}, alpha={alpha}: acc={val_acc:.4f}, macro_f1={val_f1:.4f}")
            if (val_f1, val_acc) > best_key:
                best_key = (val_f1, val_acc)
                best_artifact = {
                    "problem": "cards",
                    "classes": classes,
                    "classifier": clf,
                    "templates": templates,
                    "template_imgs": template_imgs,
                    "C": c_val,
                    "alpha": alpha,
                }

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_artifact, out, compress=3)
    print(f"[Cards] Model tersimpan di {out} (C={best_artifact['C']}, alpha={best_artifact['alpha']}, valid macro_f1={best_key[0]:.4f})")
    return best_artifact


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--data", required=True, help="Path ke data.yaml kartu remi")
    tr.add_argument("--out", default="models/classic_cards.joblib")
    pr = sub.add_parser("predict")
    pr.add_argument("--model", default="models/classic_cards.joblib")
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
