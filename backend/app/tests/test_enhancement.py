import numpy as np

from backend.app.enhancement.global_enhance import enhance_image
from backend.app.enhancement.quality import quality_metrics


def test_enhance_preserves_shape_dtype():
    image = np.zeros((64, 96, 3), dtype=np.uint8)
    result = enhance_image(image, {"use_enhancement": True, "denoise": "bilateral",
                                   "auto_gamma": True, "clahe": True, "sharpen": True})
    assert result.shape == image.shape
    assert result.dtype == np.uint8


def test_dark_image_quality_changes():
    image = np.full((64, 96, 3), 20, dtype=np.uint8)
    result = enhance_image(image, {"auto_gamma": True, "gamma_target": 0.45})
    assert quality_metrics(result)["brightness"] > quality_metrics(image)["brightness"]
