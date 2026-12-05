"""STEP 3 - (P1, mandatory) Balance the TRAIN set by oversampling images that contain rare classes.

Two balanced datasets are built with EXACTLY the same extra copies (same images, same count),
so the comparison baseline vs contribution is fair:

    data/bal_standard : extra copies made with classic augmentation (flip + brightness/contrast/colour jitter)
    data/bal_physics  : extra copies made with UW-PhysAug (flip + physics-based underwater degradation)

valid/ and test/ are NOT copied or modified: data.yaml points to the original folders.

Outputs: results/p1/class_stats_after.csv/.png, results/p1/balancing.txt, results/p1/physaug_examples.jpg
"""

import math
import os
import random
import shutil
import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

import config as C  # noqa: E402
from uw.labels import class_counts, class_names, flip_row, label_path, list_images, read_label, split_dirs, write_label  # noqa: E402
from uw.physaug import degrade  # noqa: E402

OUT = C.RESULTS_DIR / "p1"
SEED = 0


def plan_copies(train_dir: Path, nc: int) -> tuple[dict, dict, dict]:
    """Repeat-factor oversampling: image i gets r_i = max_c(target / count_c) over its classes."""
    inst, _ = class_counts(train_dir)
    counts = {c: inst.get(c, 0) for c in range(nc)}
    target = max(counts.values()) * C.BALANCE_TARGET_RATIO
    rng = random.Random(SEED)
    plan = {}
    for img in list_images(train_dir):
        cls = {c for c, _ in read_label(label_path(img))}
        if not cls:
            continue
        r = max(target / counts[c] for c in cls if counts[c] > 0)
        r = min(r, 1 + C.BALANCE_MAX_COPIES)
        extra = math.floor(r - 1) + (1 if rng.random() < (r - 1) % 1 else 0)  # stochastic rounding
        if extra > 0:
            plan[img] = extra
    after = dict(counts)
    for img, k in plan.items():
        for c, _ in read_label(label_path(img)):
            after[c] += k
    return plan, counts, after


def standard_aug(img, rng):
    """Classic photometric augmentation (what people usually do)."""
    out = img.astype(np.float32)
    out = out * rng.uniform(0.8, 1.2) + rng.uniform(-20, 20)  # contrast / brightness
    hsv = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-5, 5)) % 180
    hsv[..., 1] *= rng.uniform(0.8, 1.2)
    return cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)


def link_or_copy(src: Path, dst: Path):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def build(out_dir: Path, mode: str, train_dir: Path, plan: dict, names: list[str], base_yaml: dict):
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "train" / "images").mkdir(parents=True)
    (out_dir / "train" / "labels").mkdir(parents=True)
    for img in list_images(train_dir):  # originals, untouched
        link_or_copy(img, out_dir / "train" / "images" / img.name)
        lbl = label_path(img)
        if lbl.exists():
            link_or_copy(lbl, out_dir / "train" / "labels" / lbl.name)
    for img, k in plan.items():
        im = cv2.imread(str(img))
        rows = read_label(label_path(img))
        for j in range(k):
            rng = np.random.default_rng(zlib.crc32(f"{img.name}|{j}|{SEED}".encode()))  # reproducible
            new, new_rows = im, rows
            if rng.random() < 0.5:
                new = cv2.flip(new, 1)
                new_rows = [(c, flip_row(co)) for c, co in rows]
            new = standard_aug(new, rng) if mode == "standard" else degrade(new, rng)
            stem = f"{img.stem}_bal{j}_{mode}"
            cv2.imwrite(str(out_dir / "train" / "images" / f"{stem}.jpg"), new, [cv2.IMWRITE_JPEG_QUALITY, 95])
            write_label(out_dir / "train" / "labels" / f"{stem}.txt", new_rows)
    y = dict(base_yaml)
    y["path"] = str(out_dir)
    y["train"] = str(out_dir / "train" / "images")
    with open(out_dir / "data.yaml", "w") as f:
        yaml.safe_dump(y, f, sort_keys=False)
    n = len(list((out_dir / "train" / "images").iterdir()))
    print(f"[{mode}] {out_dir}: {n} train images")


def examples(train_dir: Path, n: int = 4):
    imgs = list_images(train_dir)
    rng = np.random.default_rng(1)
    pick = [imgs[i] for i in rng.choice(len(imgs), min(n, len(imgs)), replace=False)]
    rows = []
    for p in pick:
        im = cv2.resize(cv2.imread(str(p)), (320, 320))
        outs = [im]
        for k in range(3):
            d, info = degrade(im, np.random.default_rng(k + 10), return_info=True)
            cv2.putText(d, f"{info['water']} d={info['d0']}m", (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (255, 255, 255), 1, cv2.LINE_AA)
            outs.append(d)
        rows.append(np.hstack(outs))
    cv2.imwrite(str(OUT / "physaug_examples.jpg"), np.vstack(rows))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    splits = split_dirs(C.RAW_DIR)
    names = class_names(C.RAW_DIR / "data_abs.yaml")
    with open(C.RAW_DIR / "data_abs.yaml") as f:
        base_yaml = yaml.safe_load(f)

    plan, before, after = plan_copies(splits["train"], len(names))
    build(C.BAL_STANDARD_DIR, "standard", splits["train"], plan, names, base_yaml)
    build(C.BAL_PHYSICS_DIR, "physics", splits["train"], plan, names, base_yaml)

    df = pd.DataFrame({"class": names, "before": [before[i] for i in range(len(names))],
                       "after": [after[i] for i in range(len(names))]})
    df.to_csv(OUT / "class_stats_after.csv", index=False)
    ax = df.set_index("class").plot.bar(figsize=(max(8, len(names) * 0.8), 5))
    ax.set_ylabel("instances in train")
    ax.set_title("Train instances per class: before vs after balancing")
    plt.tight_layout()
    plt.savefig(OUT / "class_stats_after.png", dpi=150)
    plt.close()

    nz_b = [v for v in before.values() if v > 0]
    nz_a = [v for v in after.values() if v > 0]
    txt = (f"Method: repeat-factor oversampling of images containing rare classes "
           f"(target = {C.BALANCE_TARGET_RATIO} x most frequent class, max {C.BALANCE_MAX_COPIES} extra copies/image).\n"
           f"Images duplicated: {len(plan)}, extra copies: {sum(plan.values())}\n"
           f"Imbalance ratio max/min: before {max(nz_b) / min(nz_b):.1f}x -> after {max(nz_a) / min(nz_a):.1f}x\n")
    (OUT / "balancing.txt").write_text(txt + df.to_string(index=False) + "\n")
    print(txt)
    print(df.to_string(index=False))
    examples(splits["train"])
    print("Saved", OUT / "physaug_examples.jpg")
