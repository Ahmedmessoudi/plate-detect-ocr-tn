import os

import numpy as np

from backend.app.core.config import settings
from backend.app.models_zoo.base import BaseDetector, BaseOCR, Detection, OCRResult


class MockDetector(BaseDetector):
    def __init__(self, kind: str):
        self.kind = kind

    def detect(self, image: np.ndarray, conf: float, iou: float = 0.45, imgsz: int = 640) -> list[Detection]:
        h, w = image.shape[:2]
        if self.kind == "vehicle":
            return [Detection([int(w * 0.10), int(h * 0.30), int(w * 0.82), int(h * 0.88)], 0.93, "car")]
        return [Detection([int(w * 0.30), int(h * 0.70), int(w * 0.72), int(h * 0.84)], 0.89, "plate")]


class MockOCR(BaseOCR):
    def read(self, image: np.ndarray) -> OCRResult:
        text = "123TUN4567"
        return OCRResult(text, 0.84, [{"c": c, "conf": 0.84} for c in text])


class TesseractOCR(BaseOCR):
    def __init__(self, languages: str, command: str = ""):
        try:
            import pytesseract
            from pytesseract import Output
        except ImportError as exc:
            raise RuntimeError(
                "OCR_BACKEND=tesseract requires the pytesseract Python package."
            ) from exc

        self.pytesseract = pytesseract
        self.output = Output
        self.languages = languages
        if command:
            self.pytesseract.pytesseract.tesseract_cmd = command
        try:
            self.pytesseract.get_tesseract_version()
            installed = set(self.pytesseract.get_languages(config=""))
        except (OSError, RuntimeError) as exc:
            raise RuntimeError(
                "Tesseract is unavailable. Install the Tesseract executable and Arabic/English language data."
            ) from exc
        required = set(languages.split("+"))
        missing = required - installed
        if missing:
            raise RuntimeError(
                f"Tesseract language data is missing: {', '.join(sorted(missing))}."
            )

    def read(self, image: np.ndarray) -> OCRResult:
        import cv2

        if image is None or image.size == 0:
            return OCRResult("", 0.0, [])

        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if image.ndim == 3 else image
        
        # Try PSM 7 (single text line) first, fallback to PSM 6 (uniform block)
        data = self._run_tesseract(rgb_image, psm=7)
        if not data["text"] or not any(t.strip() for t in data["text"]):
            data = self._run_tesseract(rgb_image, psm=6)

        tokens = []
        char_results = []
        token_digit_confidences = {}
        weighted_confidence = 0.0
        total_characters = 0
        country_label = None

        for index, (text, raw_confidence) in enumerate(zip(data["text"], data["conf"])):
            token = text.strip()
            try:
                confidence = float(raw_confidence) / 100.0
            except (TypeError, ValueError):
                continue
            if token and confidence >= 0:
                tokens.append(token)
                char_results.extend({"c": char, "conf": confidence} for char in token)
                weighted_confidence += confidence * len(token)
                total_characters += len(token)
                token_digits = "".join(char for char in token if char in "0123456789٠١٢٣٤٥٦٧٨٩")
                if token_digits:
                    token_digit_confidences[token_digits] = max(
                        confidence, token_digit_confidences.get(token_digits, 0.0)
                    )
                # Check for Tunisian identifier "تونس" (or near matches)
                if any(w in token for w in ["تونس", "توس", "تـونس"]):
                    country_label = {
                        "left": int(data["left"][index]),
                        "right": int(data["left"][index]) + int(data["width"][index]),
                        "confidence": max(confidence, 0.70),
                    }

        raw_text = " ".join(tokens)
        confidence = weighted_confidence / total_characters if total_characters else 0.0
        chars = char_results

        # If central Arabic "تونس" is found, perform precise left & right digit group extraction
        if country_label:
            margin = max(4, int(rgb_image.shape[1] * 0.04))
            left_crop = rgb_image[:, :min(rgb_image.shape[1], country_label["left"] + margin)]
            right_crop = rgb_image[:, max(0, country_label["right"] - margin):]
            left_digits, left_confidence = self._read_digit_group(left_crop)
            right_digits, right_confidence = self._read_digit_group(right_crop)
            left_confidence = max(left_confidence, token_digit_confidences.get(left_digits, 0.0))
            right_confidence = max(right_confidence, token_digit_confidences.get(right_digits, 0.0))

            if len(left_digits) == 4 and 2 <= len(right_digits) <= 3:
                short_digits, long_digits = right_digits, left_digits
                short_confidence, long_confidence = right_confidence, left_confidence
            elif len(right_digits) == 4 and 2 <= len(left_digits) <= 3:
                short_digits, long_digits = left_digits, right_digits
                short_confidence, long_confidence = left_confidence, right_confidence
            elif (2 <= len(left_digits) <= 3) and (2 <= len(right_digits) <= 4):
                short_digits, long_digits = left_digits, right_digits
                short_confidence, long_confidence = left_confidence, right_confidence
            else:
                short_digits = long_digits = ""
                short_confidence = long_confidence = 0.0

            if short_digits and long_digits:
                label_confidence = float(country_label["confidence"])
                raw_text = f"{short_digits} تونس {long_digits}"
                confidence = (
                    len(short_digits) * short_confidence
                    + 4 * label_confidence
                    + len(long_digits) * long_confidence
                ) / (len(short_digits) + 4 + len(long_digits))
                chars = (
                    [{"c": char, "conf": short_confidence} for char in short_digits]
                    + [{"c": char, "conf": label_confidence} for char in "تونس"]
                    + [{"c": char, "conf": long_confidence} for char in long_digits]
                )

        return OCRResult(raw_text, confidence, chars)

    def _run_tesseract(self, image: np.ndarray, psm: int = 7) -> dict:
        return self.pytesseract.image_to_data(
            image,
            lang=self.languages,
            config=f"--oem 1 --psm {psm} -c preserve_interword_spaces=1",
            output_type=self.output.DICT,
        )

    def _read_digit_group(self, image: np.ndarray) -> tuple[str, float]:
        if image is None or image.size == 0 or image.shape[1] < 6:
            return "", 0.0
        data = self.pytesseract.image_to_data(
            image,
            lang="eng",
            config="--oem 1 --psm 7 -c tessedit_char_whitelist=0123456789",
            output_type=self.output.DICT,
        )
        tokens = []
        weighted_confidence = 0.0
        total_characters = 0
        for text, raw_confidence in zip(data["text"], data["conf"]):
            digits = "".join(char for char in text if char in "0123456789")
            try:
                confidence = float(raw_confidence) / 100.0
            except (TypeError, ValueError):
                continue
            if digits and confidence >= 0:
                tokens.append(digits)
                weighted_confidence += confidence * len(digits)
                total_characters += len(digits)
        return "".join(tokens), weighted_confidence / total_characters if total_characters else 0.0


class CRNNOCR(BaseOCR):
    """CRNN (ONNX) pour plaques standard 'serie T numero', avec repli optionnel (ex. Tesseract)."""

    def __init__(self, onnx_path: str, charset_path: str, fallback: BaseOCR | None = None):
        from backend.app.models_zoo.crnn_ocr import CRNNReader

        self.reader = CRNNReader(onnx_path, charset_path)
        self.fallback = fallback

    def read(self, image: np.ndarray) -> OCRResult:
        if image is None or image.size == 0:
            return OCRResult("", 0.0, [])
        result = self.reader.read(image)
        if not result["format_valid"] and self.fallback is not None:
            return self.fallback.read(image)
        text = result["arabic"] if result["code"] else ""
        confidence = result["confidence"]
        return OCRResult(text, confidence, [{"c": c, "conf": confidence} for c in text if c != " "])


class ModelRegistry:
    def __init__(self):
        self.load_error: str | None = None
        self.using_mock_detectors = True
        self.vehicle: BaseDetector | None = MockDetector("vehicle")
        self.plate: BaseDetector | None = MockDetector("plate")
        use_mock_ocr = settings.mock_models if settings.mock_ocr is None else settings.mock_ocr
        try:
            self.ocr: BaseOCR | None = MockOCR() if use_mock_ocr else self._create_ocr()
        except Exception as exc:
            self.ocr = None
            self.load_error = str(exc)
        if not settings.mock_models:
            try:
                self.vehicle = UltralyticsDetector(settings.vehicle_model_path)
                self.plate = UltralyticsDetector(settings.plate_model_path)
                self.using_mock_detectors = False
            except Exception as exc:
                self.vehicle = None
                self.plate = None
                self.using_mock_detectors = False
                self.load_error = str(exc)

    @staticmethod
    def _create_ocr() -> BaseOCR:
        if settings.ocr_backend == "mock":
            return MockOCR()
        if settings.ocr_backend == "tesseract":
            return TesseractOCR(settings.tesseract_languages, settings.tesseract_cmd)
        if settings.ocr_backend == "crnn":
            try:
                fallback = TesseractOCR(settings.tesseract_languages, settings.tesseract_cmd)
            except Exception:
                fallback = None
            return CRNNOCR(
                os.getenv("CRNN_ONNX_PATH", "models/ocr/crnn_plates.onnx"),
                os.getenv("CRNN_CHARSET_PATH", "models/ocr/charset.txt"),
                fallback,
            )
        return ModelRegistry._unsupported_ocr(settings.ocr_backend)

    @staticmethod
    def _unsupported_ocr(backend: str) -> BaseOCR:
        raise ValueError(f"Unsupported OCR_BACKEND: {backend}")


class UltralyticsDetector(BaseDetector):
    def __init__(self, path: str):
        from ultralytics import YOLO
        self.model = YOLO(path)

    def detect(self, image: np.ndarray, conf: float, iou: float = 0.45, imgsz: int = 640) -> list[Detection]:
        names = self.model.names
        detections = []
        for result in self.model.predict(image, conf=conf, iou=iou, imgsz=imgsz, verbose=False):
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                class_id = int(box.cls[0].item())
                detections.append(Detection([x1, y1, x2, y2], float(box.conf[0].item()), str(names[class_id])))
        return detections
