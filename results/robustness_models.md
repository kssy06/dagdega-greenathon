# Robustness when the water gets worse (test images, official COCO mAP50-95 in points)

as_filmed = test set as is; turbid = UW-PhysAug strength 1.0; deep_murky_dark = strength 1.8 + 40% less light. Same degraded images for every model (seeded).

| model     |   as_filmed_mAP50_95 |   turbid_mAP50_95 |   deep_murky_dark_mAP50_95 |   turbid_kept_% |   deep_murky_dark_kept_% |   as_filmed_delta_vs_baseline |   turbid_delta_vs_baseline |   deep_murky_dark_delta_vs_baseline |
|:----------|---------------------:|------------------:|---------------------------:|----------------:|-------------------------:|------------------------------:|---------------------------:|------------------------------------:|
| baseline  |                58.65 |             39.85 |                      29.02 |            67.9 |                     49.5 |                          0    |                       0    |                                0    |
| uwcc      |                58.51 |             41.59 |                      31.95 |            71.1 |                     54.6 |                         -0.14 |                       1.74 |                                2.93 |
| phys_full |                56.86 |             55    |                      51.53 |            96.7 |                     90.6 |                         -1.79 |                      15.15 |                               22.51 |
| phys_uwcc |                57.33 |             55.66 |                      52.25 |            97.1 |                     91.1 |                         -1.32 |                      15.81 |                               23.23 |
