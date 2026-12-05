"""Central settings for the whole project. Edit THIS file, not the scripts."""

from pathlib import Path

# ---------------------------------------------------------------- team / dataset
TEAM_NAME = "Dagdega"  # used for <TEAM_NAME>_predictions.json

ROBOFLOW_WORKSPACE = "fatmas-workspace-kgmvv"
ROBOFLOW_PROJECT = "detect-underwater-lfukb"
ROBOFLOW_VERSION = None  # None = latest version; or put a number, e.g. 2
ROBOFLOW_FORMAT = "yolov11"  # YOLO txt labels + data.yaml

# ---------------------------------------------------------------- folders
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"  # everything downloaded / generated goes here (git-ignored)
RAW_DIR = DATA_DIR / "raw"  # original Roboflow download
BAL_STANDARD_DIR = DATA_DIR / "bal_standard"  # balanced with classic augmentation (baseline)
BAL_PHYSICS_DIR = DATA_DIR / "bal_physics"  # balanced with physics-based underwater augmentation
RESULTS_DIR = ROOT / "results"
RUNS_JSON_DIR = RESULTS_DIR / "runs"  # one small JSON per training run (commit these!)
TRAIN_DIR = ROOT / "runs_train"  # heavy Ultralytics outputs (weights, plots) (git-ignored)

# ---------------------------------------------------------------- training (same for every experiment = fair)
IMGSZ = 640  # the jury measures at 640x640
EPOCHS = 60
BATCH = 32  # lower to 16 if "CUDA out of memory"
WORKERS = 4
PATIENCE = 20  # early stop if no improvement for N epochs

# ---------------------------------------------------------------- balancing
BALANCE_TARGET_RATIO = 1.0  # rare classes are pushed towards (most frequent class count * ratio)
BALANCE_MAX_COPIES = 8  # an image is never duplicated more than this many extra times

# ---------------------------------------------------------------- experiments
# model: pretrained weights (downloaded automatically)
# data : which balanced dataset
# online_p: probability of the online physics augmentation during training (0 = off)
EXPERIMENTS = {
    # ---- P2 baseline (unmodified network, balanced data, default training) ----
    "baseline": {"model": "yolo26n.pt", "data": "bal_standard", "online_p": 0.0},
    # ---- P3 contribution, step by step (ablation) ----
    "phys_balance": {"model": "yolo26n.pt", "data": "bal_physics", "online_p": 0.0},
    "phys_full": {"model": "yolo26n.pt", "data": "bal_physics", "online_p": 0.5},
    # ---- bonus: same conditions, other families ----
    "yolo11n_baseline": {"model": "yolo11n.pt", "data": "bal_standard", "online_p": 0.0},
    "yolo12n_baseline": {"model": "yolo12n.pt", "data": "bal_standard", "online_p": 0.0},
    "yolo11n_phys_full": {"model": "yolo11n.pt", "data": "bal_physics", "online_p": 0.5},
    "yolo12n_phys_full": {"model": "yolo12n.pt", "data": "bal_physics", "online_p": 0.5},
}

# Which runs to launch for each level of the plan: (experiment, seed)
PLANS = {
    "level0": [("baseline", 0)],
    "level1": [
        ("phys_full", 0),
        ("phys_balance", 0),
        ("baseline", 1),
        ("phys_full", 1),
        ("baseline", 2),
        ("phys_full", 2),
    ],
    "bonus": [
        ("yolo11n_baseline", 0),
        ("yolo12n_baseline", 0),
        ("yolo11n_phys_full", 0),
        ("yolo12n_phys_full", 0),
    ],
}

BASELINE_EXP = "baseline"
