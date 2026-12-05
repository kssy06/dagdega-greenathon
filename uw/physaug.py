r"""UW-PhysAug: physics-informed underwater degradation augmentation.

Idea (simple words): we take a training photo and make it look like it was taken
farther away / in murkier water, following how light really behaves underwater.

Physics (simplified underwater image formation model, Jaffe-McGlamery / Akkaynak-Treibitz 2018):

    I_c(x) = J_c(x) * exp(-beta_D_c * d(x))  +  B_c * (1 - exp(-beta_B_c * d(x)))
             \_____ direct signal ________/     \_______ backscatter ________/

    c       : colour channel (R, G, B) - red is absorbed fastest, blue/green slowest
    d(x)    : extra distance through water (varies across the image)
    beta_D  : attenuation coefficients, depend on the water type (oceanic, coastal, turbid...)
    B       : veiling light colour (blue / green / brownish haze)

On top of that we add the other typical underwater degradations:
    forward scattering (blur), low / uneven artificial light, marine snow particles, sensor noise.

All of this is PHOTOMETRIC only: boxes do not move, labels stay valid.
It is used only during TRAINING -> zero extra cost on the iPhone at inference.
"""

from __future__ import annotations

import random

import cv2
import numpy as np

# water types: attenuation (1/m) and veiling light, in RGB order, linear colour space.
# Values are approximate, inspired by Jerlov water types (oceanic I-III, coastal 1-9).
WATER_TYPES = {
    "oceanic_blue": {"beta": (0.40, 0.07, 0.04), "B": (0.04, 0.28, 0.50)},
    "coastal_green": {"beta": (0.55, 0.12, 0.20), "B": (0.07, 0.42, 0.36)},
    "turbid_coastal": {"beta": (0.70, 0.30, 0.40), "B": (0.15, 0.36, 0.30)},
    "harbour_murky": {"beta": (0.90, 0.50, 0.60), "B": (0.20, 0.32, 0.22)},
}


def _srgb_to_lin(x):
    return np.power(x, 2.2, dtype=np.float32)


def _lin_to_srgb(x):
    return np.power(np.clip(x, 0, 1), 1 / 2.2, dtype=np.float32)


def _smooth_field(h, w, rng, cells=4):
    """Low-frequency random field in [0,1] (used for distance / light variations)."""
    g = rng.random((cells, cells)).astype(np.float32)
    f = cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC)
    f -= f.min()
    return f / (f.max() + 1e-6)


# real water colours measured on the TRAIN images (uw/watercolor.py). When set, most degradations use them.
_COLORS = None
P_DATA_COLOR = 0.7  # 70% of the time: a real water colour of this dataset, 30%: a generic water type (robustness)


def set_water_colors(colors):
    global _COLORS
    _COLORS = None if colors is None or len(colors) == 0 else np.asarray(colors, np.float32)


def degrade(img_bgr: np.ndarray, rng: np.random.Generator | None = None, strength: float = 1.0,
            return_info: bool = False, colors=None):
    """Apply one random physics-based underwater degradation to a uint8 BGR image."""
    if rng is None:
        rng = np.random.default_rng(random.getrandbits(32))
    h, w = img_bgr.shape[:2]
    rgb = img_bgr[..., ::-1].astype(np.float32) / 255.0
    lin = _srgb_to_lin(rgb)

    # 1) water type + random variation (prioritise the real water colours of this dataset)
    colors = _COLORS if colors is None else colors
    if colors is not None and len(colors) and rng.random() < P_DATA_COLOR:
        from uw.watercolor import nearest_type

        B0 = colors[int(rng.integers(len(colors)))]
        wname = nearest_type(B0)  # attenuation of the closest water type
        B = np.clip(B0 * rng.uniform(0.9, 1.1, 3) * rng.uniform(0.8, 1.2), 0, 1).astype(np.float32)
        wname = "data:" + wname
    else:
        wname = str(rng.choice(list(WATER_TYPES)))
        B = np.clip(np.array(WATER_TYPES[wname]["B"], np.float32) * rng.uniform(0.8, 1.2, 3) * rng.uniform(0.6, 1.2), 0, 1)
    wt = WATER_TYPES[wname.replace("data:", "")]
    beta_d = np.array(wt["beta"], np.float32) * rng.uniform(0.8, 1.25, 3).astype(np.float32)
    beta_b = beta_d * np.float32(rng.uniform(0.7, 1.1))

    # 2) extra distance map: base distance + vertical gradient (top = farther) + smooth noise
    d0 = rng.uniform(0.2, 1.5) * strength  # moderate: objects must stay visible (labels stay true)
    ramp = np.linspace(1.0, 0.0, h, dtype=np.float32)[:, None].repeat(w, 1)
    mix = rng.uniform(0, 1)
    field = mix * ramp + (1 - mix) * _smooth_field(h, w, rng)
    d = (d0 * (1 + rng.uniform(0, 0.8) * field)).astype(np.float32)[..., None]

    # 3) image formation model: attenuation + backscatter
    t_d = np.exp(-beta_d[None, None, :] * d)
    t_b = np.exp(-beta_b[None, None, :] * d)
    out = lin * t_d + B[None, None, :] * (1 - t_b)

    # 4) forward scattering -> blur (stronger in murky water)
    turb = float(beta_d.mean())
    if rng.random() < 0.7:
        a = min(0.8, rng.uniform(0.1, 0.6) * (0.5 + turb))
        sigma = rng.uniform(0.8, 2.5)
        out = (1 - a) * out + a * cv2.GaussianBlur(out, (0, 0), sigma)

    # 5) lighting: global exposure + optional artificial spotlight (ROV lamp) with vignetting
    out *= np.float32(rng.uniform(0.55, 1.05))
    if rng.random() < 0.4:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx, cy = rng.uniform(0.3, 0.7) * w, rng.uniform(0.3, 0.7) * h
        r = rng.uniform(0.5, 1.0) * max(h, w)
        spot = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * (r / 2) ** 2))
        lo = rng.uniform(0.35, 0.7)
        out *= (lo + (1 - lo) * spot)[..., None]

    # 6) marine snow: small bright floating particles
    if rng.random() < 0.5:
        n = int(rng.uniform(20, 200) * h * w / (640 * 640))
        snow = np.zeros((h, w), np.float32)
        for _ in range(n):
            cv2.circle(snow, (int(rng.uniform(0, w)), int(rng.uniform(0, h))), int(rng.integers(1, 4)),
                       float(rng.uniform(0.3, 1.0)), -1)
        snow = cv2.GaussianBlur(snow, (0, 0), 0.8)[..., None]
        out = out * (1 - 0.6 * snow) + (0.6 * snow) * (0.5 + 0.5 * B[None, None, :])

    # 7) sensor noise
    if rng.random() < 0.5:
        out = out + rng.normal(0, rng.uniform(0.003, 0.015), out.shape).astype(np.float32)

    res = (_lin_to_srgb(out) * 255.0 + 0.5).astype(np.uint8)[..., ::-1]
    res = np.ascontiguousarray(res)
    if return_info:
        return res, {"water": str(wname), "d0": round(float(d0), 2)}
    return res


# ------------------------------------------------------------------ online use inside Ultralytics training
_P = 0.0

try:  # subclass of Ultralytics' photometric transform step (applied after mosaic, training only)
    from ultralytics.data.augment import Albumentations as _UltralyticsAlbumentations

    class UWAlbumentations(_UltralyticsAlbumentations):
        """Same as Ultralytics' step + UW-PhysAug with probability p.

        p is stored ON the object, so it travels with the dataset to the dataloader workers
        (works with 'fork' on Linux AND 'spawn' on Windows/macOS).
        """

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.uw_p = _P
            self.uw_colors = _COLORS  # travels with the dataset to the workers too

        def __call__(self, labels):
            if self.uw_p > 0 and random.random() < self.uw_p:
                img = labels.get("img")
                if isinstance(img, np.ndarray) and img.ndim == 3 and img.shape[2] == 3:
                    labels["img"] = degrade(img, colors=self.uw_colors)
            return super().__call__(labels)

except ImportError:  # ultralytics not installed (e.g. only using degrade() for offline copies)
    UWAlbumentations = None


def install(p: float = 0.5, colors=None):
    """Plug UW-PhysAug into Ultralytics' training augmentation pipeline.

    Validation / test images are never touched (Ultralytics only uses this step for training).
    """
    global _P
    _P = float(p)
    if colors is not None:
        set_water_colors(colors)
    from ultralytics.data import augment

    augment.Albumentations = UWAlbumentations  # v8_transforms() now builds our subclass
