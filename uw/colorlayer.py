"""UW-CC: learned adaptive water-colour compensation layer, INSIDE the network.

Idea (simple words): before detecting anything, the model first looks at the average colour of the
whole image (= the colour of the water: blue, green, grey...) and re-weights the red / green / blue
channels to cancel that colour cast. It learns by itself how to do this during training.

    x_out = x * sigmoid( W . mean_rgb(x) + b )        (W: 3x3, b: 3  ->  12 parameters, ~0 FLOPs)

Initialisation = a differentiable GRAY-WORLD white balance (physics prior):
    W = -k (I - 1/3),  b = 0   ->  z_c = -k (mean_c - mean_gray)
    a channel darker than average (red, absorbed by water) gets a HIGHER gain, the dominant water colour
    (blue / green) a LOWER gain. Example, blue water mean RGB (0.10, 0.35, 0.55), k=4 -> gains R 0.72, G 0.48, B 0.30.
Then the 12 parameters are fine-tuned end-to-end with the detector.

Why inside the model and not as a separate filter?
    - the iPhone app only runs the model, it cannot run a separate filter -> here the correction is exported
      to CoreML / ONNX with the network and costs nothing on the phone
    - it adapts to EACH image (different water types), unlike a fixed filter
    - it is trained together with the detector (optimised for detection, not for "pretty" images)

It is built with Ultralytics' own ChannelAttention block (global average pooling -> 1x1 conv -> sigmoid),
inserted as layer 0 in front of the pretrained YOLO. The pretrained weights are kept (layer indices shifted).
"""

from __future__ import annotations

import re
from copy import deepcopy
from datetime import datetime
from pathlib import Path


def register():
    """Make 'ChannelAttention' usable in model YAML (needed when Ultralytics rebuilds the model to train it)."""
    import ultralytics.nn.tasks as T
    from ultralytics.nn.modules.conv import ChannelAttention

    T.ChannelAttention = ChannelAttention


def _shift(f):
    if isinstance(f, list):
        return [_shift(x) for x in f]
    return f + 1 if f >= 0 else f  # absolute layer index -> +1, relative (-1) unchanged


def build_checkpoint(base_pt: str, out_dir: Path, k: float = 4.0) -> Path:
    """yolo26n.pt -> weights/yolo26n-uwcc.pt : same pretrained network + colour layer in front."""
    import torch
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.nn.tasks import DetectionModel

    register()
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / (Path(base_pt).stem + "-uwcc.pt")
    if out.exists():
        return out
    base = YOLO(base_pt)
    cfg = deepcopy(base.model.yaml)
    cfg["backbone"] = [[-1, 1, "ChannelAttention", [3]]] + [[_shift(l[0])] + list(l[1:]) for l in cfg["backbone"]]
    cfg["head"] = [[_shift(l[0])] + list(l[1:]) for l in cfg["head"]]
    model = DetectionModel(cfg, ch=3, nc=cfg.get("nc", 80), verbose=False)

    sd = {re.sub(r"^model\.(\d+)\.", lambda k: f"model.{int(k.group(1)) + 1}.", k): v
          for k, v in base.model.float().state_dict().items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    bad = [k for k in missing if not k.startswith("model.0.")] + list(unexpected)
    if bad:
        raise RuntimeError(f"pretrained weights did not transfer cleanly: {bad[:10]}")
    with torch.no_grad():
        # gray-world prior; average gain is ~0.5 (sigmoid around 0), so the first conv weights are x2 to keep
        # the same signal level as the pretrained network (conv is linear, no bias before its BatchNorm).
        eye = torch.eye(3)
        model.model[0].fc.weight.copy_((-k * (eye - 1.0 / 3.0)).view(3, 3, 1, 1))
        model.model[0].fc.bias.zero_()
        model.model[1].conv.weight.mul_(2.0)
    model.names = base.model.names
    torch.save({"model": model, "train_args": {}, "date": datetime.now().isoformat(),
                "version": ultralytics.__version__, "note": f"UW-CC colour layer (gray-world k={k}) + {base_pt}"}, out)
    print(f"Built {out} (colour layer + pretrained {base_pt}, {len(sd)} tensors transferred)")
    return out


def describe(weights: str) -> str:
    """Print what the trained colour layer does for typical water colours (for the report)."""
    import torch
    from ultralytics import YOLO

    register()
    m = YOLO(weights).model.float()
    layer = m.model[0]
    rows = ["water colour (mean RGB) -> channel gains R G B"]
    for name, rgb in {"blue": (0.10, 0.35, 0.55), "green": (0.12, 0.45, 0.35), "grey/turbid": (0.35, 0.40, 0.38),
                      "neutral": (0.45, 0.45, 0.45)}.items():
        x = torch.tensor(rgb).view(1, 3, 1, 1).expand(1, 3, 8, 8)
        g = torch.sigmoid(layer.fc(layer.pool(x))).flatten()
        g = g.tolist()
        rows.append(f"{name:12s} {rgb} -> gains R {g[0]:.2f}  G {g[1]:.2f}  B {g[2]:.2f}")
    return "\n".join(rows)
