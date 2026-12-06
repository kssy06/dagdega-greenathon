# Ablation (test set, unseen images) — values in mAP points, mean ± std over seeds

| Config | What changes | seeds | mAP50-95 | Δ vs baseline | mAP50 | Δ mAP50 | Recall | p-value (Welch) |
|---|---|---|---|---|---|---|---|---|
| baseline | yolo26n, balanced (classic aug copies), default training | 3 | 58.72 ± 0.27 | +0.00 | 83.49 ± 0.49 | +0.00 | 78.35 ± 1.20 |  |
| uwcc | + UW-CC learned water-colour layer (no physics aug) | 1 | 58.44 | -0.28 | 82.22 | -1.27 | 74.51 |  |
| phys_full | + UW-PhysAug online during training (p from config) | 1 | 56.31 | -2.41 | 81.32 | -2.17 | 73.76 |  |
| phys_uwcc | + UW-PhysAug (copies + online) + UW-CC water-colour layer (full method) | 1 | 56.99 | -1.73 | 81.15 | -2.34 | 74.36 |  |
