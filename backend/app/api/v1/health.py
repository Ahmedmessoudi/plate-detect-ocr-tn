import importlib.util
import platform
from pathlib import Path

from fastapi import APIRouter, Request

from backend.app.core.config import settings

router = APIRouter(tags=["health"])


def _available(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


@router.get("/health")
def health(request: Request):
    registry = getattr(request.app.state, "registry", None)
    weights_present = Path(settings.vehicle_model_path).is_file() and Path(settings.plate_model_path).is_file()
    ultralytics_ready = _available("ultralytics") and _available("torch")
    models_loaded = bool(
        registry
        and registry.vehicle is not None
        and registry.plate is not None
        and registry.ocr is not None
        and registry.load_error is None
    )
    if settings.mock_models:
        note = (
            "Inférence simulée : les poids sont présents, mais MOCK_MODELS=true remplace les détecteurs "
            "et l'OCR par une lecture déterministe. Installez torch et ultralytics, puis passez "
            "MOCK_MODELS=false et OCR_BACKEND=tesseract pour lire de vraies plaques."
            if weights_present and not ultralytics_ready
            else "Inférence simulée (MOCK_MODELS=true). Les lectures ne proviennent pas des poids."
        )
    elif registry and registry.load_error:
        note = registry.load_error
    else:
        note = "Détecteurs chargés depuis les poids configurés."
    return {
        "status": "ok" if models_loaded else "degraded",
        "mock_models": settings.mock_models,
        "device": settings.device,
        "models_loaded": models_loaded,
        "weights_present": weights_present,
        "ultralytics_available": ultralytics_ready,
        "ocr_backend": settings.ocr_backend,
        "note": note,
        "versions": {"python": platform.python_version(), "api": "1.0.0"},
    }


@router.get("/models/info")
def models_info():
    return {
        "vehicle": {"path": settings.vehicle_model_path, "classes": ["car", "bus", "van"], "imgsz": 960, "backend": "ultralytics"},
        "plate": {"path": settings.plate_model_path, "classes": ["plate"], "imgsz": 640, "backend": "ultralytics"},
        "ocr": {"backend": settings.ocr_backend, "path": "models/ocr/"},
    }
