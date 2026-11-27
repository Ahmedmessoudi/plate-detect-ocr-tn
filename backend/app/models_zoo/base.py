from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass
class Detection:
    bbox: list[int]
    confidence: float
    class_name: str


@dataclass
class OCRResult:
    raw_text: str
    confidence: float
    chars: list[dict]


class BaseDetector(ABC):
    @abstractmethod
    def detect(self, image: np.ndarray, conf: float, iou: float = 0.45, imgsz: int = 640) -> list[Detection]:
        raise NotImplementedError


class BaseOCR(ABC):
    @abstractmethod
    def read(self, image: np.ndarray) -> OCRResult:
        raise NotImplementedError
