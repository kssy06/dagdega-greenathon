"""STEP 2 - (P1) Check the test set is really unseen + dataset statistics + underwater image quality.

Outputs in results/p1/ :
    leakage_report.txt            same photo found in two splits? (must be 0 between train and test)
    class_stats_before.csv/.png   instances per class per split (before balancing)
    box_sizes.csv                 small / medium / large objects per class
    image_quality.csv/.png        colour cast, brightness, contrast, sharpness of the underwater images
    enhancement_examples.jpg      original vs classic colour/contrast correction (report figure)

Usage:
    python scripts/02_check_and_stats.py          # report only
    python scripts/02_check_and_stats.py --fix    # also delete from TRAIN the photos that leak into valid/test
"""

import argparse
import hashlib
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config as C  # noqa: E402
from uw.labels import class_counts, class_names, label_path, list_images, read_label, source_key, split_dirs, to_box  # noqa: E402

OUT = C.RESULTS_DIR / "p1"


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def leakage(splits: dict, fix: bool) -> list[str]:
    lines = []
    keys = {s: defaultdict(list) for s in splits}
    hashes = {s: defaultdict(list) for s in splits}
    for s, d in splits.items():
        for img in list_images(d):
            keys[s][source_key(img)].append(img)
            hashes[s][md5(img)].append(img)
    to_delete = set()
    for a, b in (("train", "valid"), ("train", "test"), ("valid", "test")):
        if a not in splits or b not in splits:
            continue
        same_src = set(keys[a]) & set(keys[b])
        same_px = set(hashes[a]) & set(hashes[b])
        lines.append(f"{a} <-> {b}: {len(same_src)} shared source photos (by Roboflow name), "
                     f"{len(same_px)} byte-identical images")
        if a == "train":
            for k in same_src:
                to_delete.update(keys[a][k])
            for h in same_px:
                to_delete.update(hashes[a][h])
    if to_delete:
        lines.append(f"{len(to_delete)} train images leak into valid/test.")
        if fix:
            for img in to_delete:
                img.unlink(missing_ok=True)
                label_path(img).unlink(missing_ok=True)
            for c in (splits["train"] / "labels").glob("*.cache"):
                c.unlink()
            lines.append("  -> deleted from TRAIN (valid/test untouched).")
        else:
            lines.append("  -> run again with --fix to delete them from train.")
    else:
        lines.append("OK: no leakage from train into valid/test.")
    return lines


def class_stats(splits: dict, names: list[str]) -> pd.DataFrame:
    rows = []
    for s, d in splits.items():
        inst, imgs = class_counts(d)
        for i, n in enumerate(names):
            rows.append({"split": s, "class": n, "instances": inst.get(i, 0), "images": imgs.get(i, 0)})
    df = pd.DataFrame(rows)
    piv = df.pivot(index="class", columns="split", values="instances").reindex(names)
    ax = piv.plot.bar(figsize=(max(8, len(names) * 0.8), 5))
    ax.set_ylabel("instances")
    ax.set_title("Instances per class (before balancing)")
    plt.tight_layout()
    plt.savefig(OUT / "class_stats_before.png", dpi=150)
    plt.close()
    return df


def backgrounds(splits: dict) -> list[str]:
    """Images with no object at all (= background images, they teach what is NOT trash)."""
    out = []
    for s, d in splits.items():
        imgs = list_images(d)
        n_bg = sum(1 for p in imgs if not read_label(label_path(p)))
        out.append(f"{s}: {n_bg}/{len(imgs)} background images ({100 * n_bg / max(1, len(imgs)):.1f}%)")
    return out


def enhancement_examples(train_dir: Path, n: int = 4):
    from uw.enhance import clahe_lab, enhance, gray_world, red_compensation

    imgs = list_images(train_dir)
    rng = np.random.default_rng(2)
    rows = []
    for i in rng.choice(len(imgs), min(n, len(imgs)), replace=False):
        im = cv2.resize(cv2.imread(str(imgs[i])), (320, 320))
        steps = [("original", im), ("red compensation", red_compensation(im)),
                 ("+ gray-world", gray_world(red_compensation(im))), ("+ CLAHE", enhance(im))]
        tiles = []
        for name, t in steps:
            t = t.copy()
            cv2.putText(t, name, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
            tiles.append(t)
        rows.append(np.hstack(tiles))
    cv2.imwrite(str(OUT / "enhancement_examples.jpg"), np.vstack(rows))


def box_sizes(splits: dict, names: list[str]) -> pd.DataFrame:
    rows = []
    for s, d in splits.items():
        for img in list_images(d):
            for c, co in read_label(label_path(img)):
                _, _, w, h = to_box(co)
                area = (w * C.IMGSZ) * (h * C.IMGSZ)
                size = "small" if area < 32**2 else "medium" if area < 96**2 else "large"
                rows.append({"split": s, "class": names[c] if c < len(names) else c, "size": size})
    df = pd.DataFrame(rows)
    return df.groupby(["split", "class", "size"]).size().unstack(fill_value=0).reset_index()


def image_quality(splits: dict, max_per_split: int = 400) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(0)
    for s, d in splits.items():
        imgs = list_images(d)
        if len(imgs) > max_per_split:
            imgs = [imgs[i] for i in rng.choice(len(imgs), max_per_split, replace=False)]
        for p in imgs:
            im = cv2.imread(str(p))
            if im is None:
                continue
            b, g, r = [float(im[..., k].mean()) for k in range(3)]
            gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            rows.append({"split": s, "mean_R": r, "mean_G": g, "mean_B": b,
                         "red_deficit": (g + b) / 2 - r,  # >0 = red absorbed (typical underwater)
                         "brightness": float(gray.mean()), "contrast": float(gray.std()),
                         "sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var())})
    df = pd.DataFrame(rows)
    fig, axs = plt.subplots(1, 4, figsize=(16, 3.5))
    for ax, col in zip(axs, ["red_deficit", "brightness", "contrast", "sharpness"]):
        for s in df.split.unique():
            v = df[df.split == s][col]
            if col == "sharpness":
                v = np.log10(v + 1)
            ax.hist(v, bins=30, alpha=0.5, label=s)
        ax.set_title(col if col != "sharpness" else "log10 sharpness")
    axs[0].legend()
    plt.suptitle("Underwater image quality (red deficit = red light absorbed by water)")
    plt.tight_layout()
    plt.savefig(OUT / "image_quality.png", dpi=150)
    plt.close()
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fix", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    splits = split_dirs(C.RAW_DIR)
    names = class_names(C.RAW_DIR / "data_abs.yaml")

    rep = leakage(splits, a.fix)
    (OUT / "leakage_report.txt").write_text("\n".join(rep) + "\n", encoding="utf-8")
    print("\n".join(rep))

    cs = class_stats(splits, names)
    cs.to_csv(OUT / "class_stats_before.csv", index=False)
    print("\nInstances per class:\n", cs.pivot(index="class", columns="split", values="instances").reindex(names))
    tr = cs[cs.split == "train"].set_index("class").instances
    if tr.min() > 0:
        print(f"Imbalance ratio in train (max/min): {tr.max() / tr.min():.1f}x")

    bg = backgrounds(splits)
    print("\nBackground images (no object):\n  " + "\n  ".join(bg))
    with open(OUT / "leakage_report.txt", "a", encoding="utf-8") as f:
        f.write("\nBackground images:\n" + "\n".join(bg) + "\n")

    bs = box_sizes(splits, names)
    bs.to_csv(OUT / "box_sizes.csv", index=False)
    print("\nObject sizes (COCO: small < 32x32 px, large > 96x96 px at 640):\n",
          bs.groupby("split")[[c for c in ("small", "medium", "large") if c in bs]].sum())
    enhancement_examples(splits["train"])
    q = image_quality(splits)
    q.to_csv(OUT / "image_quality.csv", index=False)
    print("\nImage quality (means per split):\n", q.groupby("split").mean(numeric_only=True).round(1))
    print("\nSaved everything in", OUT)
