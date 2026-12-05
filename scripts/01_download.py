"""STEP 1 - Download the 'detect underwater' dataset from Roboflow (YOLO format).

Usage:
    python scripts/01_download.py                 # uses ROBOFLOW_API_KEY (env var or Kaggle secret)
    python scripts/01_download.py --zip file.zip  # if you downloaded the zip yourself from the website
"""

import argparse
import os
import shutil
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import yaml  # noqa: E402

import config as C  # noqa: E402
from uw.labels import class_names, label_path, list_images, read_label, split_dirs, to_box, write_label  # noqa: E402


def get_api_key() -> str:
    key = os.environ.get("ROBOFLOW_API_KEY")
    if not key:
        try:  # Kaggle: Add-ons -> Secrets -> ROBOFLOW_API_KEY
            from kaggle_secrets import UserSecretsClient

            key = UserSecretsClient().get_secret("ROBOFLOW_API_KEY")
        except Exception:
            pass
    if not key:
        try:  # Colab: key icon on the left -> ROBOFLOW_API_KEY
            from google.colab import userdata

            key = userdata.get("ROBOFLOW_API_KEY")
        except Exception:
            pass
    if not key:
        import getpass

        key = getpass.getpass("Roboflow API key: ")
    return key.strip()


def download_api():
    from roboflow import Roboflow

    rf = Roboflow(api_key=get_api_key())
    project = rf.workspace(C.ROBOFLOW_WORKSPACE).project(C.ROBOFLOW_PROJECT)
    v = C.ROBOFLOW_VERSION
    if v is None:
        nums = []
        try:
            for ver in project.versions():
                nums.append(int(str(getattr(ver, "version", getattr(ver, "id", ""))).split("/")[-1]))
        except Exception as e:
            print("Could not list versions automatically:", e)
        v = max(nums) if nums else 1
    print(f"Downloading version {v} in format {C.ROBOFLOW_FORMAT} ...")
    if C.RAW_DIR.exists():
        shutil.rmtree(C.RAW_DIR)
    project.version(v).download(C.ROBOFLOW_FORMAT, location=str(C.RAW_DIR), overwrite=True)
    return v


def extract_zip(zip_path: Path):
    if C.RAW_DIR.exists():
        shutil.rmtree(C.RAW_DIR)
    C.RAW_DIR.mkdir(parents=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(C.RAW_DIR)
    # if the zip contains one top folder, move its content up
    inner = [p for p in C.RAW_DIR.iterdir() if p.is_dir()]
    if not (C.RAW_DIR / "data.yaml").exists() and len(inner) == 1 and (inner[0] / "data.yaml").exists():
        for p in inner[0].iterdir():
            shutil.move(str(p), C.RAW_DIR / p.name)
        inner[0].rmdir()


def normalize_labels():
    """Convert polygon rows to boxes. Ultralytics DROPS images whose label file mixes boxes and polygons."""
    n_files = n_rows = 0
    for s, d in split_dirs(C.RAW_DIR).items():
        for img in list_images(d):
            lbl = label_path(img)
            rows = read_label(lbl)
            if any(len(co) != 4 for _, co in rows):
                n_rows += sum(len(co) != 4 for _, co in rows)
                write_label(lbl, [(c, list(to_box(co))) for c, co in rows])
                n_files += 1
        for cache in (d / "labels").glob("*.cache"):
            cache.unlink()
    print(f"Label check: {n_files} files had polygons -> converted {n_rows} polygons to boxes (detection task)")


def write_clean_yaml():
    """Rewrite data.yaml with absolute paths so every script/Ultralytics finds the images."""
    src = C.RAW_DIR / "data.yaml"
    names = class_names(src)
    splits = split_dirs(C.RAW_DIR)
    if "train" not in splits or "valid" not in splits:
        raise SystemExit(f"Expected train/ and valid/ folders in {C.RAW_DIR}, found {list(splits)}")
    d = {"path": str(C.RAW_DIR), "train": str(splits["train"] / "images"), "val": str(splits["valid"] / "images"),
         "nc": len(names), "names": names}
    if "test" in splits:
        d["test"] = str(splits["test"] / "images")
    else:
        print("WARNING: no test/ split in the download. Ask the organizers which images are the test set!")
    with open(C.RAW_DIR / "data_abs.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(d, f, sort_keys=False)
    print("Classes:", names)
    for s, p in splits.items():
        print(f"  {s:5s}: {len(list((p / 'images').iterdir()))} images")
    print("Wrote", C.RAW_DIR / "data_abs.yaml")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", type=Path, help="Roboflow export zip downloaded manually (YOLOv11 / YOLOv8 format)")
    a = ap.parse_args()
    if a.zip:
        extract_zip(a.zip)
    else:
        download_api()
    normalize_labels()
    write_clean_yaml()
