import importlib.util
import json
import platform
from pathlib import Path

from fastapi import APIRouter, Request

from backend.app.core.config import settings

router = APIRouter(tags=["health"])

OCR_LABELS = {
    "crnn": "CRNN (ONNX)",
    "tesseract": "Tesseract",
    "mock": "OCR simulé",
}


def _available(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


def _enhancement_cfg() -> dict:
    path = Path(settings.enhancement_config_path)
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    except (OSError, ValueError):
        return {}


def _detector_classes(detector) -> list[str]:
    """Classes réellement chargées depuis les poids (UltralyticsDetector.model.names)."""
    names = getattr(getattr(detector, "model", None), "names", None)
    if isinstance(names, dict):
        return [str(names[k]) for k in sorted(names)]
    if isinstance(names, (list, tuple)):
        return [str(n) for n in names]
    return []


def _ocr_label(registry) -> str:
    label = OCR_LABELS.get(settings.ocr_backend, settings.ocr_backend)
    ocr = getattr(registry, "ocr", None) if registry else None
    if type(ocr).__name__ == "MockOCR":
        return OCR_LABELS["mock"]
    if settings.ocr_backend == "crnn" and getattr(ocr, "fallback", None) is not None:
        label += " + repli Tesseract"
    elif settings.ocr_backend == "tesseract":
        label += f" {settings.tesseract_languages}"
    return label


def _models(registry) -> dict:
    cfg = _enhancement_cfg()
    vehicle = getattr(registry, "vehicle", None) if registry else None
    plate = getattr(registry, "plate", None) if registry else None
    return {
        "vehicle": {
            "path": settings.vehicle_model_path,
            "file": Path(settings.vehicle_model_path).name,
            "classes": _detector_classes(vehicle) or cfg.get("classes", []),
            "imgsz": int(cfg.get("imgsz", 960)),
            "enhancement": bool(cfg.get("use_enhancement", True)),
        },
        "plate": {
            "path": settings.plate_model_path,
            "file": Path(settings.plate_model_path).name,
            "classes": _detector_classes(plate) or ["plate"],
            "imgsz": 640,
        },
        "ocr": {
            "backend": settings.ocr_backend,
            "label": _ocr_label(registry),
            # Avec le CRNN, seul le format standard « NNN تونس NNNN » est accepté (cf. orchestrator).
            "profiles": ["tunisie_standard"] if settings.ocr_backend == "crnn" else "all",
        },
        "morphological_fallback": settings.morphological_fallback,
        "max_upload_mb": settings.max_upload_mb,
    }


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
            "MOCK_MODELS=false et OCR_BACKEND=crnn pour lire de vraies plaques."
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
        "models": _models(registry),
        "note": note,
        "versions": {"python": platform.python_version(), "api": "1.0.0"},
    }


@router.get("/models/info")
def models_info(request: Request):
    return _models(getattr(request.app.state, "registry", None))
