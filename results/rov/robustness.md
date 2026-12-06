# Robustness of the on-board model to harder water (all test images, official COCO tool)

| condition       |   physaug_strength |   light |   mAP50_95 |   mAP50 |   recall_AR100 |   kept_% |
|:----------------|-------------------:|--------:|-----------:|--------:|---------------:|---------:|
| as_filmed       |                0   |     1   |     0.5892 |  0.8407 |         0.6583 |    100   |
| turbid          |                1   |     1   |     0.4012 |  0.5865 |         0.4817 |     68.1 |
| deep_murky_dark |                1.8 |     0.6 |     0.2965 |  0.4436 |         0.3693 |     50.3 |
