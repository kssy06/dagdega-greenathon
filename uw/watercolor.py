"""Water-colour analysis of the dataset (TRAIN images only - never the test set).

For each training photo we measure the colour of the WATER = mean colour of the pixels outside the trash
boxes (linear RGB). These real water colours are then used by UW-PhysAug as the veiling-light colour B,
so the synthetic degradations look like the water of THIS dataset (and of its test set, same source).
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from uw.labels import label_path, list_images, read_label, to_box

# reference water types (same names as uw/physaug.py), chromaticity of their veiling light
REF = {"oceanic_blue": (0.04, 0.28, 0.50), "coastal_green": (0.07, 0.42, 0.36),
       "turbid_coastal": (0.15, 0.36, 0.30), "harbour_murky": (0.20, 0.32, 0.22)}


def background_color(img_path: Path) -> np.ndarray | None:
    im = cv2.imread(str(img_path))
    if im is None:
        return None
    im = cv2.resize(im, (160, 160), interpolation=cv2.INTER_AREA)
    lin = np.power(im[..., ::-1].astype(np.float32) / 255.0, 2.2)  # RGB, linear
    mask = np.ones((160, 160), bool)
    for _, co in read_label(label_path(img_path)):
        xc, yc, w, h = to_box(co)
        x1, y1, x2, y2 = [int(round(v * 160)) for v in (xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2)]
        mask[max(0, y1):y2, max(0, x1):x2] = False
    if mask.sum() < 200:  # image fully covered by objects
        mask[:] = True
    return lin[mask].mean(0)


def estimate(train_dir: Path, max_n: int = 800, seed: int = 0) -> np.ndarray:
    imgs = list_images(train_dir)
    rng = np.random.default_rng(seed)
    if len(imgs) > max_n:
        imgs = [imgs[i] for i in rng.choice(len(imgs), max_n, replace=False)]
    cols = [c for c in (background_color(p) for p in imgs) if c is not None]
    return np.array(cols, np.float32)


def nearest_type(rgb) -> str:
    c = np.asarray(rgb, np.float32)
    c = c / (c.sum() + 1e-6)
    best, bd = None, 1e9
    for name, ref in REF.items():
        r = np.asarray(ref, np.float32)
        d = float(((c - r / r.sum()) ** 2).sum())
        if d < bd:
            best, bd = name, d
    return best


def save(colors: np.ndarray, out_json: Path, out_png: Path | None = None) -> dict:
    types = [nearest_type(c) for c in colors]
    counts = {k: types.count(k) for k in REF}
    out_json.write_text(json.dumps({"n_images": len(colors), "water_type_counts": counts,
                                    "colors_linear_rgb": colors.round(4).tolist()}))
    if out_png is not None and len(colors):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        srgb = np.power(np.clip(colors, 0, 1), 1 / 2.2)
        ch = colors / (colors.sum(1, keepdims=True) + 1e-6)
        fig, axs = plt.subplots(1, 2, figsize=(11, 4))
        axs[0].scatter(ch[:, 2], ch[:, 0], c=srgb, s=14, edgecolors="none")
        axs[0].set_xlabel("blue share")
        axs[0].set_ylabel("red share")
        axs[0].set_title("Water colour of each train image (dot = its real colour)")
        axs[1].bar(list(counts), list(counts.values()), color=["#1f5fa8", "#2e8b57", "#7a9a8a", "#6b6b4f"])
        axs[1].set_title("Closest water type")
        axs[1].tick_params(axis="x", rotation=20)
        plt.tight_layout()
        plt.savefig(out_png, dpi=150)
        plt.close()
    return counts


def load(json_path: Path) -> np.ndarray | None:
    if not Path(json_path).exists():
        return None
    return np.array(json.loads(Path(json_path).read_text(encoding="utf-8"))["colors_linear_rgb"], np.float32)
