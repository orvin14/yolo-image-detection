"""Utilitas bersama untuk dataset YOLO, fitur HOG, dan visualisasi metode klasik."""
from pathlib import Path

import cv2
import numpy as np
import yaml
from skimage.feature import hog as sk_hog

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_dataset_config(data_yaml):
    yaml_path = Path(data_yaml).expanduser().resolve()
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    raw_root = cfg.get("path")
    if raw_root:
        root = Path(raw_root)
        if not root.is_absolute():
            root = (yaml_path.parent / root).resolve()
    else:
        root = yaml_path.parent

    names = cfg["names"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=int)]
    return cfg, root, list(names)


def resolve_split_dir(cfg, root, split):
    keys = [split, "val"] if split == "valid" else ([split, "valid"] if split == "val" else [split])
    for key in keys:
        if key in cfg and cfg[key]:
            p = Path(cfg[key])
            p = p if p.is_absolute() else (root / p).resolve()
            if p.is_dir():
                return p
    for name in keys:
        cand = (root / name / "images").resolve()
        if cand.is_dir():
            return cand
    raise FileNotFoundError(f"Folder split '{split}' tidak ditemukan di {root}")


def label_path_for(img_path):
    parts = list(img_path.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            return Path(*parts).with_suffix(".txt")
    return img_path.parent.parent / "labels" / f"{img_path.stem}.txt"


def parse_yolo_label(label_path, w, h):
    if not label_path.is_file():
        return None, None
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls = int(float(parts[0]))
        cx, cy, bw, bh = map(float, parts[1:5])
        x1 = max(0, min(w - 1, int(round((cx - bw / 2) * w))))
        y1 = max(0, min(h - 1, int(round((cy - bh / 2) * h))))
        x2 = max(x1 + 1, min(w, int(round((cx + bw / 2) * w))))
        y2 = max(y1 + 1, min(h, int(round((cy + bh / 2) * h))))
        return cls, (x1, y1, x2, y2)
    return None, None


def iter_split(data_yaml, split):
    cfg, root, names = load_dataset_config(data_yaml)
    img_dir = resolve_split_dir(cfg, root, split)
    items = []
    for p in sorted(img_dir.iterdir()):
        if p.suffix.lower() not in IMG_EXTS:
            continue
        items.append((p, label_path_for(p)))
    return items, names


def pad_box(box, w, h, ratio=0.12):
    x1, y1, x2, y2 = box
    dx, dy = int((x2 - x1) * ratio), int((y2 - y1) * ratio)
    return max(0, x1 - dx), max(0, y1 - dy), min(w, x2 + dx), min(h, y2 + dy)


def box_iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter)


def l2_norm(v):
    v = np.asarray(v, dtype=np.float32)
    return v / (np.linalg.norm(v) + 1e-6)


def softmax(x):
    x = np.asarray(x, dtype=np.float64)
    x = x - x.max()
    e = np.exp(x)
    return e / (e.sum() + 1e-12)


def hog_features(gray, pixels_per_cell=(8, 8), cells_per_block=(2, 2), orientations=9):
    return sk_hog(
        gray,
        orientations=orientations,
        pixels_per_cell=pixels_per_cell,
        cells_per_block=cells_per_block,
        block_norm="L2-Hys",
        feature_vector=True,
    ).astype(np.float32)


def hog_preview(gray, pixels_per_cell=(8, 8)):
    _, vis = sk_hog(
        gray,
        orientations=9,
        pixels_per_cell=pixels_per_cell,
        cells_per_block=(2, 2),
        visualize=True,
    )
    vis = cv2.normalize(vis, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.applyColorMap(vis, cv2.COLORMAP_INFERNO)


def hstack_vis(panels, height=260):
    rendered = []
    header = 26
    for title, img in panels:
        bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
        h, w = bgr.shape[:2]
        new_w = max(80, int(round(w * height / max(h, 1))))
        resized = cv2.resize(bgr, (new_w, height), interpolation=cv2.INTER_AREA)
        bar = np.full((header, new_w, 3), 30, dtype=np.uint8)
        cv2.putText(bar, title, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 240, 240), 1, cv2.LINE_AA)
        rendered.append(np.vstack([bar, resized]))
    sep = np.full((height + header, 4, 3), 60, dtype=np.uint8)
    out = rendered[0]
    for panel in rendered[1:]:
        out = np.hstack([out, sep, panel])
    return out
