"""Central settings for the whole project. Edit THIS file, not the scripts."""

from pathlib import Path

# ---------------------------------------------------------------- team / dataset
TEAM_NAME = "Dagdega"  # used for <TEAM_NAME>_predictions.json

ROBOFLOW_WORKSPACE = "fatmas-workspace-kgmvv"
ROBOFLOW_PROJECT = "detect-underwater-lfukb"
ROBOFLOW_VERSION = 1  # pinned for reproducibility (the only version, 2026-06-16)
# Dataset facts (Roboflow, checked 2026-12-05): 5323 images, 12 classes, split train 3726 / valid 1065 / test 532.
# 7 trash classes: tire_rubber, rope_fiber, bottle_glass, bottle_plastic, can_metal, net_plastic, bag_plastic
# 5 animal classes: animal_urchin (4049 boxes, the biggest), animal_etc, animal_sponge, animal_shells, animal_fish
ROBOFLOW_FORMAT = "yolov11"  # YOLO txt labels + data.yaml

# ---------------------------------------------------------------- folders
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"  # everything downloaded / generated goes here (git-ignored)
RAW_DIR = DATA_DIR / "raw"  # original Roboflow download
BAL_STANDARD_DIR = DATA_DIR / "bal_standard"  # balanced with classic augmentation (baseline)
BAL_PHYSICS_DIR = DATA_DIR / "bal_physics"  # balanced with physics-based underwater augmentation
BAL_ENH_DIR = DATA_DIR / "bal_standard_enh"  # same as bal_standard but ALL images colour-corrected (tested alternative)
RESULTS_DIR = ROOT / "results"
RUNS_JSON_DIR = RESULTS_DIR / "runs"  # one small JSON per training run (commit these!)
TRAIN_DIR = ROOT / "runs_train"  # heavy Ultralytics outputs (weights, plots) (git-ignored)

# ---------------------------------------------------------------- training (same for every experiment = fair)
IMGSZ = 640  # the jury measures at 640x640
EPOCHS = 40
PILOT_EPOCHS = 20  # short runs used only to CHOOSE the network (P2 justification)
BATCH = 16  # 16 fits an 8 GB laptop GPU (RTX 4060) and a Kaggle T4. Lower to 8 if "CUDA out of memory"
WORKERS = 6  # online UW-PhysAug runs on the CPU: 4 workers left the GPU waiting (2:02/epoch vs 0:54)
PATIENCE = 20  # early stop if no improvement for N epochs

# ---------------------------------------------------------------- data preparation
BALANCE_TARGET_RATIO = 0.4  # rare classes are pushed towards 40% of the most frequent class (urchin dominates: 1.0 made 4x data)
BALANCE_MAX_COPIES = 2  # an image is duplicated at most 2 extra times (keeps epochs short enough for 9 runs overnight)
# background images (no trash: rocks, sand, water) cut from the train photos where there is no box.
# They teach the model what is NOT trash -> fewer false alarms on rocks. Added equally to all datasets.
BACKGROUND_FRACTION = 0.05  # 5% of train images (Ultralytics recommends 0-10%)

# ---------------------------------------------------------------- main network
# After the pilot (scripts/05_agent.py run --plan pilot), put the winner here, e.g. "yolo11s.pt".
MAIN_MODEL = "yolo26n.pt"
PILOT_MODELS = ["yolo26n.pt", "yolo26s.pt", "yolo11n.pt", "yolo11s.pt"]
BONUS_MODELS = ["yolo26n.pt", "yolo11n.pt", "yolo12n.pt"]  # multi-family comparison (+5 bonus)


def _stem(m):
    return m.replace(".pt", "")


# ---------------------------------------------------------------- experiments
# model: pretrained weights (downloaded automatically) | data: which balanced dataset
# online_p: probability of the online physics augmentation during training (0 = off)
# uwcc: add the learned water-colour compensation layer in front of the network (uw/colorlayer.py)
EXPERIMENTS = {
    # ---- P2 baseline (unmodified network, balanced data, default training) ----
    "baseline": {"model": MAIN_MODEL, "data": "bal_standard", "online_p": 0.0},
    # ---- P3 contribution, step by step (ablation) ----
    "phys_balance": {"model": MAIN_MODEL, "data": "bal_physics", "online_p": 0.0},
    "phys_full": {"model": MAIN_MODEL, "data": "bal_physics", "online_p": 0.5},
    "uwcc": {"model": MAIN_MODEL, "data": "bal_standard", "online_p": 0.0, "uwcc": True},
    "phys_uwcc": {"model": MAIN_MODEL, "data": "bal_physics", "online_p": 0.5, "uwcc": True},
    # ---- tested alternative: classic colour correction of every image (train + val + test) ----
    "enh_preproc": {"model": MAIN_MODEL, "data": "bal_standard_enh", "online_p": 0.0},
}
for _m in PILOT_MODELS:  # pilot: choose family + size
    EXPERIMENTS[f"pilot_{_stem(_m)}"] = {"model": _m, "data": "bal_standard", "online_p": 0.0}
for _m in BONUS_MODELS:  # bonus: same conditions, other families
    if _m != MAIN_MODEL:
        EXPERIMENTS[f"{_stem(_m)}_baseline"] = {"model": _m, "data": "bal_standard", "online_p": 0.0}
        EXPERIMENTS[f"{_stem(_m)}_phys_full"] = {"model": _m, "data": "bal_physics", "online_p": 0.5}

# Which runs to launch for each level of the plan: (experiment, seed)
PLANS = {
    "pilot": [(f"pilot_{_stem(m)}", 0) for m in PILOT_MODELS],  # run with PILOT_EPOCHS
    "level0": [("baseline", 0)],
    # ablation, 1 seed each (the most complete first, so the best model exists early)
    # incremental ablation: baseline -> + colour layer (uwcc) -> + physaug (phys_uwcc). Physaug runs are CPU-bound
    # on the laptop (~77 min), so phys_full (physaug alone) runs LAST ("late"), only if time is left.
    "level1": [("phys_uwcc", 0), ("uwcc", 0)],
    "late": [("phys_full", 0)],
    # "seeds" is computed by the agent: seeds 1 and 2 for the baseline AND for the best experiment on validation
    "seeds": [],
    "bonus": [(e, 0) for e in EXPERIMENTS if e.endswith(("_baseline", "_phys_full")) and not e.startswith("pilot")],
    "extra": [("enh_preproc", 0), ("phys_balance", 0)],  # Kaggle, if time
}

BASELINE_EXP = "baseline"
NOT_DEPLOYABLE = {"enh_preproc"}  # needs a separate filter the iPhone app cannot run -> never the final model
SEEDS_EXTRA = [1, 2]
WEIGHTS_DIR = ROOT / "weights"  # generated pretrained checkpoints (colour layer), git-ignored
