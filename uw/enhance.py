"""Classic underwater colour / contrast correction (used for P1 analysis and as a tested alternative).

    red_compensation : Ancuti et al. 2018 (CVPR) - give back to the red channel what water absorbed,
                       using the green channel (which is better preserved underwater)
    gray_world       : white balance, removes the blue/green colour cast
    clahe_lab        : local contrast enhancement on the lightness channel only
"""

import cv2
import numpy as np


def red_compensation(img_bgr, alpha=1.0):
    f = img_bgr.astype(np.float32) / 255.0
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    r = r + alpha * (g.mean() - r.mean()) * (1 - r) * g
    f[..., 2] = np.clip(r, 0, 1)
    return (f * 255).astype(np.uint8)


def gray_world(img_bgr):
    f = img_bgr.astype(np.float32)
    means = f.reshape(-1, 3).mean(0) + 1e-6
    f *= means.mean() / means
    return np.clip(f, 0, 255).astype(np.uint8)


def clahe_lab(img_bgr, clip=2.0, tiles=8):
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def enhance(img_bgr):
    """Full classic pipeline: red compensation -> white balance -> CLAHE."""
    return clahe_lab(gray_world(red_compensation(img_bgr)))
