import math

import cv2
import numpy as np


def enhance_image(img: np.ndarray, cfg: dict) -> np.ndarray:
    out = img
    mode = cfg.get("denoise")
    if mode == "bilateral":
        out = cv2.bilateralFilter(out, 5, 40, 40)
    elif mode == "nlm":
        out = cv2.fastNlMeansDenoisingColored(out, None, 3, 3, 5, 15)
    elif mode == "gaussian":
        out = cv2.GaussianBlur(out, (3, 3), 0)

    L, A, B = cv2.split(cv2.cvtColor(out, cv2.COLOR_BGR2LAB))
    if cfg.get("auto_gamma"):
        mean = float(np.clip(L.mean() / 255.0, 0.05, 0.95))
        gamma = float(np.clip(math.log(cfg.get("gamma_target", 0.45)) / math.log(mean), 0.6, 1.6))
        if abs(gamma - 1.0) > 0.05:
            lut = (np.power(np.arange(256) / 255.0, gamma) * 255.0).astype(np.uint8)
            L = cv2.LUT(L, lut)
    if cfg.get("clahe"):
        grid = int(cfg.get("clahe_grid", 8))
        L = cv2.createCLAHE(
            clipLimit=float(cfg.get("clahe_clip", 2.0)),
            tileGridSize=(grid, grid),
        ).apply(L)
    out = cv2.cvtColor(cv2.merge([L, A, B]), cv2.COLOR_LAB2BGR)
    if cfg.get("sharpen"):
        amount = float(cfg.get("sharpen_amount", 0.6))
        blur = cv2.GaussianBlur(out, (0, 0), 1.2)
        out = cv2.addWeighted(out, 1.0 + amount, blur, -amount, 0)
    return out
