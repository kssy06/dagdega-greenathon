# Simulated ROV mission (bonus)

- Model: `best.pt` on board, latency 30 ms/frame, camera 25 FPS, decision threshold 0.35
- Mission: 532 real ROV frames from 29 test videos (one survey lane each), 21 s, depth 6 -> 24 m, water getting harder: as filmed -> turbid -> deep/murky/dark
- Frames processed on board: 100.0% (others dropped because the model was busy)
- Unique objects found (IoU tracker): 226 trash, 246 animals

## Trash found per class

| class          |   objects |
|:---------------|----------:|
| bottle_glass   |        45 |
| tire_rubber    |        43 |
| rope_fiber     |        38 |
| bottle_plastic |        34 |
| can_metal      |        28 |
| bag_plastic    |        21 |
| net_plastic    |        17 |

## Detection rate of the real objects during the mission (IoU >= 0.5, processed frames)

| water phase | GT boxes seen | detected | rate |
|---|---|---|---|
| as_filmed | 151 | 143 | 94.7% |
| turbid | 649 | 297 | 45.8% |
| deep_murky_dark | 607 | 272 | 44.8% |

## Robustness on all test images

| condition       |   physaug_strength |   light |   mAP50_95 |   mAP50 |   recall_AR100 |   kept_% |
|:----------------|-------------------:|--------:|-----------:|--------:|---------------:|---------:|
| as_filmed       |                0   |     1   |     0.5892 |  0.8407 |         0.6583 |    100   |
| turbid          |                1   |     1   |     0.4012 |  0.5865 |         0.4817 |     68.1 |
| deep_murky_dark |                1.8 |     0.6 |     0.2965 |  0.4436 |         0.3693 |     50.3 |

Files: mission_log.csv (every frame), objects_found.csv, mission_map.png, mission_video.mp4
