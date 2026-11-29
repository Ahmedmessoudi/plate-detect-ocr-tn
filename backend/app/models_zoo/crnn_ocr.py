"""OCR CRNN (ONNX) pour plaques tunisiennes standard (format série T numéro).

Prétraitement et décodage identiques au notebook d'entraînement :
- niveaux de gris, redimensionnement 192x48 (L x H)
- autocontraste (percentiles 1-99)
- normalisation [-1, 1]
- décodage CTC glouton, indice 0 = blanc, charset indices 1..N
"""
import re
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

IMG_H, IMG_W = 48, 192
STD_RE = re.compile(r"^[1-9]\d{1,2}T[1-9]\d{0,3}$")


def _autocontrast(g: np.ndarray, lo_p: float = 1, hi_p: float = 99) -> np.ndarray:
    lo, hi = np.percentile(g, [lo_p, hi_p])
    if hi - lo < 8:  # image quasi uniforme : on ne touche pas
        return g
    return np.clip((g.astype(np.float32) - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)


def to_arabic(code: str) -> str:
    s, sep, n = code.partition("T")
    return f"{s} تونس {n}" if sep else code


class CRNNReader:
    def __init__(self, onnx_path, charset_path):
        self.charset = Path(charset_path).read_text(encoding="utf-8").strip()
        self.idx2char = {i + 1: c for i, c in enumerate(self.charset)}
        self.session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    @staticmethod
    def _preprocess(img: np.ndarray) -> np.ndarray:
        g = img
        if g.ndim == 3:
            g = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)
        interp = cv2.INTER_AREA if g.shape[1] > IMG_W else cv2.INTER_CUBIC
        g = cv2.resize(g, (IMG_W, IMG_H), interpolation=interp)
        g = _autocontrast(g)
        return (g.astype(np.float32) / 255.0 - 0.5) / 0.5  # (H, W) dans [-1, 1]

    def read(self, img: np.ndarray) -> dict:
        """img : image OpenCV (BGR ou gris) d'une plaque déjà recadrée."""
        x = self._preprocess(img)[None, None]  # (1, 1, H, W)
        logits = self.session.run(None, {"image": x})[0][0]  # (T, C)

        ids = logits.argmax(1)
        probs = np.exp(logits - logits.max(1, keepdims=True))
        probs /= probs.sum(1, keepdims=True)
        conf_steps = probs.max(1)

        out, kept, prev = [], [], 0
        for t, k in enumerate(ids):
            if k != prev and k != 0:
                out.append(self.idx2char[int(k)])
                kept.append(float(conf_steps[t]))
            prev = k

        code = "".join(out)
        return {
            "code": code,
            "arabic": to_arabic(code),
            "confidence": float(np.mean(kept)) if kept else 0.0,
            "format_valid": bool(STD_RE.match(code)),
        }
