from backend.app.core.config import settings
from backend.app.models_zoo import registry as registry_module
from backend.app.models_zoo.registry import MockDetector, MockOCR, ModelRegistry


def test_mock_models_keep_mock_ocr_by_default():
    registry = ModelRegistry()
    assert isinstance(registry.vehicle, MockDetector)
    assert isinstance(registry.ocr, MockOCR)


def test_mock_detectors_can_use_configured_ocr(monkeypatch):
    expected_ocr = MockOCR()
    monkeypatch.setattr(settings, "mock_models", True)
    monkeypatch.setattr(settings, "mock_ocr", False)
    monkeypatch.setattr(settings, "ocr_backend", "tesseract")
    monkeypatch.setattr(registry_module, "TesseractOCR", lambda languages, command: expected_ocr)

    registry = ModelRegistry()

    assert isinstance(registry.vehicle, MockDetector)
    assert isinstance(registry.plate, MockDetector)
    assert registry.ocr is expected_ocr
