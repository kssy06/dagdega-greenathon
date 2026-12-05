"""Small helpers to read YOLO datasets (boxes or polygons) exported by Roboflow."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import yaml

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def class_names(data_yaml: Path) -> list[str]:
    names = load_yaml(data_yaml)["names"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    return list(names)


def split_dirs(raw_dir: Path) -> dict[str, Path]:
    """Return {'train': .../train, 'valid': .../valid, 'test': .../test} for the splits that exist."""
    out = {}
    for s in ("train", "valid", "test"):
        if (raw_dir / s / "images").is_dir():
            out[s] = raw_dir / s
    return out


def list_images(split_dir: Path) -> list[Path]:
    return sorted(p for p in (split_dir / "images").iterdir() if p.suffix.lower() in IMG_EXT)


def label_path(img: Path) -> Path:
    return img.parent.parent / "labels" / (img.stem + ".txt")


def read_label(lbl: Path) -> list[tuple[int, list[float]]]:
    """[(class_id, coords)] - coords are 4 values (box) or 2k values (polygon), normalised 0..1."""
    if not lbl.exists():
        return []
    rows = []
    for line in lbl.read_text(encoding="utf-8").strip().splitlines():
        v = line.split()
        if len(v) < 5:
            continue
        rows.append((int(float(v[0])), [float(x) for x in v[1:]]))
    return rows


def to_box(coords: list[float]) -> tuple[float, float, float, float]:
    """Any row -> (xc, yc, w, h) normalised."""
    if len(coords) == 4:
        return tuple(coords)
    xs, ys = coords[0::2], coords[1::2]
    x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
    return ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)


def flip_row(coords: list[float]) -> list[float]:
    """Horizontal flip of a box or polygon row."""
    if len(coords) == 4:
        xc, yc, w, h = coords
        return [1 - xc, yc, w, h]
    out = list(coords)
    out[0::2] = [1 - x for x in coords[0::2]]
    return out


def write_label(lbl: Path, rows: list[tuple[int, list[float]]]):
    lbl.write_text("".join(f"{c} " + " ".join(f"{x:.6f}" for x in co) + "\n" for c, co in rows))


def source_key(img: Path) -> str:
    """Roboflow names files 'name_jpg.rf.<hash>.jpg'. The part before '.rf.' identifies the original photo."""
    return re.split(r"\.rf\.", img.name)[0]


def class_counts(split_dir: Path) -> tuple[Counter, Counter]:
    """(instances per class, images containing class)."""
    inst, imgs = Counter(), Counter()
    for img in list_images(split_dir):
        rows = read_label(label_path(img))
        inst.update(c for c, _ in rows)
        imgs.update({c for c, _ in rows})
    return inst, imgs
