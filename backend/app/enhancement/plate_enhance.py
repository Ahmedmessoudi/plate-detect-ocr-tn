import cv2
import numpy as np

from backend.app.enhancement.quality import quality_metrics


def variants(image: np.ndarray) -> dict[str, np.ndarray]:
    if image is None or image.size == 0:
        return {}

    quality = quality_metrics(image)
    raw = image.copy()
    h, w = image.shape[:2]

    # Target height around 64-96px for robust OCR character segmentation
    scale = 1.0
    if h < 48:
        scale = 2.5
    elif h < 72:
        scale = 1.8
    elif h > 200:
        scale = 200.0 / h

    if scale != 1.0:
        enlarged = cv2.resize(raw, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    else:
        enlarged = raw

    # 1. CLAHE + Sharpness
    lab = cv2.cvtColor(enlarged, cv2.COLOR_BGR2LAB)
    L, A, B = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    L_clahe = clahe.apply(L)
    enhanced = cv2.cvtColor(cv2.merge([L_clahe, A, B]), cv2.COLOR_LAB2BGR)
    blur = cv2.GaussianBlur(enhanced, (0, 0), 1.2)
    enhanced_light = cv2.addWeighted(enhanced, 1.3, blur, -0.3, 0)

    # 2. Grayscale & adaptive polarity (invert if dark background)
    gray = cv2.cvtColor(enlarged, cv2.COLOR_BGR2GRAY)
    is_dark = np.mean(gray) < 127
    if is_dark:
        gray_norm = cv2.bitwise_not(gray)
    else:
        gray_norm = gray

    # 3. Bilateral filter for noise reduction while keeping edges
    denoised = cv2.bilateralFilter(gray_norm, 5, 50, 50)
    _, otsu_bin = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 4. Adaptive threshold
    adaptive_bin = cv2.adaptiveThreshold(
        denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 4
    )

    return {
        "raw": raw,
        "enhanced_light": enhanced_light,
        "inverted_otsu": cv2.cvtColor(otsu_bin, cv2.COLOR_GRAY2BGR),
        "adaptive_bin": cv2.cvtColor(adaptive_bin, cv2.COLOR_GRAY2BGR),
        "gray_binarized": cv2.cvtColor(otsu_bin, cv2.COLOR_GRAY2BGR),
    }
