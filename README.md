# SmallTrash-Net — GREENATHON 1.0 (team Dagdega)

Underwater trash detection that is **robust to murky water** and **runs live on an iPhone 15**.

## The idea in 30 seconds

| | |
|---|---|
| **Model** | YOLO26n (family 2 of the brief: light, NMS-free, made for embedded devices) |
| **Contribution** | **UW-PhysAug**: physics-informed underwater augmentation. During training we create realistic "murkier water" versions of the photos using the underwater image formation model (red light absorbed first, blue/green haze from backscatter, scattering blur, weak ROV lighting, marine snow, noise). |
| **Why it is smart** | It only happens during training, so there's **zero extra cost on the phone**. Recent papers show physics-based augmentation helps underwater detection, while "cleaning" images first often hurts. |
| **Board** | iPhone 15 (smartphone category), CoreML FP16 on the Apple Neural Engine |

## Project map

```
config.py                    <- ALL settings (team name, epochs, experiments)
uw/physaug.py                <- our contribution (UW-PhysAug)
scripts/01_download.py       P1  download Roboflow dataset, fix labels
scripts/02_check_and_stats.py P1 leakage check (test must be unseen) + class stats + image quality
scripts/03_balance.py        P1  mandatory balancing (2 versions: classic copies / physics copies)
scripts/04_train.py              train 1 experiment x 1 seed, evaluate on valid + test, save JSON
scripts/05_agent.py          P3+P6 experiment agent: runs everything, ablation, mean±std, t-test, Pareto
scripts/06_predict_coco.py   P4  <TEAM>_predictions.json (COCO)
scripts/07_export.py         P5  ONNX / INT8 / CoreML + accuracy loss after quantization + FLOPs
scripts/08_phone_metrics.py  P5  iPhone numbers -> p50/p95, FPS level, W, J/image, FPS/W, throttling
kaggle_runner.ipynb              run everything on Kaggle (free GPU T4 x2)
results/                         all proofs for the report (small files, commit them)
```

## Step by step

### 0. Who does what (team of 2)
| Person A — laptop (RTX 4060) | Person B — Kaggle + iPhone |
|---|---|
| Laptop setup, then data steps 1-3 | Kaggle + Roboflow + Ultralytics Platform accounts |
| Level 0 (baseline) → **first submission** | Installs the **Ultralytics YOLO** app on the iPhone 15 |
| Level 1 (all ablation runs, same GPU = fair) overnight | Bonus runs on Kaggle (other YOLO families) |
| Final predictions + exports | iPhone import (QR), live test, measurements, report |

### 1. Laptop setup (Windows, once, ~20 min)
1. Install **Python 3.12** (python.org, tick "Add to PATH") and **Git** (git-scm.com).
2. Open *PowerShell*:
```bash
git clone -b claude/kind-carson-f28ybz https://github.com/kssy06/dagdega-greenathon.git
```
```bash
cd dagdega-greenathon
```
```bash
python -m venv venv
```
```bash
venv\Scripts\activate
```
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```
```bash
pip install -r requirements.txt
```
```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
The last line must print `True NVIDIA GeForce RTX 4060 ...`.
3. Windows settings → Power → **never sleep when plugged in**. Keep the laptop plugged in all night.
4. Roboflow API key: `setx ROBOFLOW_API_KEY "your_key"`, then **close and reopen** PowerShell (and run `venv\Scripts\activate` again).

### 2. Run it on the laptop (Person A)
```bash
python scripts/01_download.py
```
```bash
python scripts/02_check_and_stats.py --fix
```
```bash
python scripts/03_balance.py
```
**Level 0** (baseline + safety-net submission):
```bash
python scripts/05_agent.py run --plan level0 --device 0
```
```bash
python scripts/06_predict_coco.py --weights runs_train/baseline_s0/weights/best.pt
```
→ upload `results/Dagdega_predictions.json` to the Drive (submission 1).
Watch the time per epoch during the first run: if it's > 90 s, set `EPOCHS = 40` in `config.py`.
If "CUDA out of memory": `BATCH = 16`.

**Level 1** (contribution + 3 seeds, overnight, resumable: just rerun the same line after any crash):
```bash
python scripts/05_agent.py run --plan level1 --device 0
```
**Final** (in the morning): the best experiment on validation is printed by the agent and listed in `results/summary.csv`.
```bash
python scripts/06_predict_coco.py --weights runs_train/phys_full_s0/weights/best.pt
```
```bash
python scripts/07_export.py --weights runs_train/phys_full_s0/weights/best.pt --skip-coreml
```
(Replace `phys_full` with the best experiment. CoreML for the iPhone is made by Ultralytics Platform, see step 4.)

### 3. Kaggle (Person B, bonus + backup)
1. Kaggle → *Create* → *Notebook* → *File* → *Import notebook* → `kaggle_runner.ipynb`.
2. Right panel: **Accelerator = GPU T4 x2**, **Internet = On**. *Add-ons → Secrets*: `ROBOFLOW_API_KEY`, `GITHUB_TOKEN`.
3. Run cells 1-4 (setup + data), then the **BONUS** cell (10) and cell 11 (zip). For long runs use
   *Save Version → Save & Run All*, which keeps running when the browser is closed.
4. Download `outputs.zip`, copy its `results/runs/*.json` into the laptop's `results/runs/`, then run
   `python scripts/05_agent.py report`.

### 4. iPhone 15, no Mac needed (Person B, TONIGHT with the baseline model)
1. App Store → install **Ultralytics YOLO** (version ≥ 8.9.17).
2. On the PC: platform.ultralytics.com → free account → upload `best.pt` (*Models → Upload*).
3. On the model page → *Deploy/Export* → **Core ML** → when the export is done, click its **QR** button.
4. In the app: tap the **QR button** (bottom toolbar) → scan → confirm. The model appears under **Custom**
   and then works **offline**.
5. Check that the class names are ours, then point the camera at trash/printed test images → live detection.
   This is also the demo for the pitch.
6. Do it again in the morning with the final model.

### 5. Measuring on the iPhone (P5, 30 points)
Same protocol for every model, input 640×640:
1. Charge the iPhone to **100%**, plug it into the charger **through the USB-C wattmeter**.
2. **Idle:** app open, model paused → write 3 wattmeter readings in `results/phone/idle.csv` (column `watts`).
3. **Run 10 minutes nonstop** on the same scene. Every 10 s write a line in `results/phone/<exp>.csv`:
   `t_s,latency_ms,fps,watts,temp_c` (read `ms` and `FPS` from the app screen; screen-record and read it back afterwards if that's easier).
4. `python scripts/08_phone_metrics.py` gives p50/p95, FPS level, W, J/image, FPS/W and the throttling curve.
   Then `python scripts/05_agent.py report` puts the phone numbers in the Pareto curve.

Jury scale (smartphone): FPS ≥10 = level 1 (6 pts) · p95 < 150 ms = 4 pts.

### 6. Final deliverables (one zip, Sunday 12:00)
- [ ] `Dagdega_predictions.json` (COCO, test set), uploaded to the team's Drive (max 5 submissions, the last one counts)
- [ ] model `.pt` + `.onnx` (+ `.mlpackage`) — `export/`
- [ ] code (this repo) + `requirements.txt` + versions/seeds (inside every `results/runs/*.json`)
- [ ] report PDF ≤ 10 pages
- [ ] agent workflow diagram (`docs/agent_workflow.md`)
- [ ] 3–5 seed results on the test set: `results/all_runs.csv`, `results/ablation.md`
- [ ] precision–latency–energy curve: `results/pareto.png`

## Ask the organizers
1. Which images form the **test set** the jury scores (the Roboflow `test` split?) and which **image_id / category_id**? If there is a COCO file, use `06_predict_coco.py --gt file.json`.
2. Do they lend a **USB-C wattmeter**? Otherwise buy one.
3. The link to the team's Google Drive folder.

## Reproducibility
Fixed seeds (0, 1, 2), `deterministic=True`, pinned `ultralytics==8.4.227`. Each run's JSON stores all parameters, library versions and the GPU.
External data: none by default (TrashCan 1.0 pre-training is optional and must be declared in the report).
