import json
import re
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont
from sqlalchemy.orm import Session

from backend.app.core.config import settings
from backend.app.core.errors import ModelUnavailable
from backend.app.db.session import Alert, engine
from backend.app.db.session import Detection as DetectionRow
from backend.app.enhancement.global_enhance import enhance_image
from backend.app.enhancement.plate_enhance import variants
from backend.app.models_zoo.base import Detection
from backend.app.models_zoo.registry import ModelRegistry
from backend.app.pipeline.matching import find_match
from backend.app.pipeline.postprocess import postprocess


def find_morphological_plate_candidates(image_bgr: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Smart classical morphological detector to localize rectangular plate candidates.

    Serves as a robust fallback for foreign/yellow plates or truncated bboxes.
    """
    if image_bgr is None or image_bgr.size == 0:
        return []
    h, w = image_bgr.shape[:2]
    if h < 20 or w < 40:
        return []

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    sobel = cv2.Sobel(gray, cv2.CV_8U, 1, 0, ksize=3)
    _, thresh = cv2.threshold(sobel, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 3))
    morph = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates = []
    for c in contours:
        x, y, cw, ch = cv2.boundingRect(c)
        aspect = cw / max(ch, 1)
        if 2.0 <= aspect <= 6.5 and cw >= 50 and ch >= 14:
            candidates.append((x, y, x + cw, y + ch))
    return candidates


class ALPRPipeline:
    def __init__(self, registry: ModelRegistry):
        self.registry = registry
        cfg_path = Path(settings.enhancement_config_path)
        self.enhancement_cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
        with open("config.yaml", "r", encoding="utf-8") as handle:
            self.match_config = yaml.safe_load(handle)
        # Le CRNN n'est entraîné que sur le format standard « série تونس numéro » :
        # on ne valide alors que ce profil (pas de RS / ن ت / خ ت / CD / IT…).
        self.allowed_profiles = {"tunisie_standard"} if settings.ocr_backend == "crnn" else None

    def run_image(
        self,
        image_bgr: np.ndarray,
        persist: bool = True,
        debug: bool = False,
        vehicle_conf: float | None = None,
        plate_conf: float | None = None,
        enhance: bool | None = None,
        source: str = "image",
        frame_index: int | None = None,
        timecode: str | None = None,
        return_image: bool = False,
        skip_vehicle_detection: bool = False,
    ) -> dict:
        if self.registry.vehicle is None or self.registry.plate is None or self.registry.ocr is None:
            raise ModelUnavailable(self.registry.load_error or "Modèles indisponibles.")
        started = time.perf_counter()
        request_id = str(uuid.uuid4())
        h, w = image_bgr.shape[:2]
        timings = {}
        use_enhance = self.enhancement_cfg.get("use_enhancement", True) if enhance is None else enhance
        vehicle_threshold = settings.vehicle_conf if vehicle_conf is None else vehicle_conf
        plate_threshold = settings.plate_conf if plate_conf is None else plate_conf

        step = time.perf_counter()
        enhanced = enhance_image(image_bgr, self.enhancement_cfg) if use_enhance else image_bgr
        timings["enhance_global"] = round((time.perf_counter() - step) * 1000, 2)

        output_dir = Path("data/annotated")
        crop_dir = Path("data/crops")
        output_dir.mkdir(parents=True, exist_ok=True)
        crop_dir.mkdir(parents=True, exist_ok=True)
        annotated = image_bgr.copy()
        labels: list[tuple[str, tuple[int, int], tuple[int, int, int]]] = []
        vehicle_results = []

        total_enhance_plate_time = 0.0
        total_ocr_time = 0.0
        total_plate_det_time = 0.0
        found_plate_areas: list[list[int]] = []

        # ── MODE B: Direct Plate Detection (skip vehicle detector) ──────────────
        # Used when image is a close-up shot where vehicle detector would miss.
        if skip_vehicle_detection:
            with Session(engine) as db:
                p_step = time.perf_counter()
                plates_direct = self.registry.plate.detect(enhanced, plate_threshold, imgsz=640)
                total_plate_det_time += (time.perf_counter() - p_step)

                # Morphological fallback if YOLO plate finds nothing
                if not plates_direct and settings.morphological_fallback:
                    candidates = find_morphological_plate_candidates(enhanced)
                    for mx1, my1, mx2, my2 in candidates:
                        cand_crop = enhanced[my1:my2, mx1:mx2]
                        r = self.registry.ocr.read(cand_crop)
                        cand_clean = "".join(c for c in r.raw_text if c.isalnum() or "\u0600" <= c <= "\u06ff")
                        if len(cand_clean) >= 4:
                            plates_direct = [Detection([mx1, my1, mx2, my2], 0.85, "plate")]
                            break

                for idx, plate_det in enumerate(plates_direct):
                    px1, py1, px2, py2 = plate_det.bbox
                    pp = int(max(px2 - px1, py2 - py1) * 0.08)
                    px1c, py1c = max(0, px1 - pp), max(0, py1 - pp)
                    px2c, py2c = min(w, px2 + pp), min(h, py2 + pp)
                    plate_crop = enhanced[py1c:py2c, px1c:px2c].copy()

                    if plate_crop.size == 0:
                        continue

                    crop_name = f"{request_id}_direct_{idx}_plate.jpg"
                    crop_url = f"/api/v1/files/crops/{crop_name}"
                    cv2.imwrite(str(crop_dir / crop_name), plate_crop)
                    full_bbox = [px1c, py1c, px2c, py2c]
                    found_plate_areas.append(full_bbox)

                    e_step = time.perf_counter()
                    image_variants = {"raw": plate_crop} if settings.ocr_backend == "crnn" else variants(plate_crop)
                    total_enhance_plate_time += (time.perf_counter() - e_step)

                    ocr_step = time.perf_counter()
                    best = None
                    for variant_name, variant_image in image_variants.items():
                        reading = self.registry.ocr.read(variant_image)
                        candidate = postprocess(reading.raw_text, reading.chars, reading.confidence, self.allowed_profiles)
                        candidate["variant"] = variant_name
                        if best is None or (candidate["valid_format"], candidate["confidence"]) > (
                            best["valid_format"], best["confidence"]
                        ):
                            best = candidate
                    total_ocr_time += (time.perf_counter() - ocr_step)

                    ocr = best or postprocess("", [], 0.0)
                    status = "ok" if ocr["valid_format"] else "unreadable"
                    if ocr["valid_format"] and ocr["confidence"] < 0.35:
                        status = "low_confidence"

                    match = find_match(db, ocr["text"], ocr["confidence"], {
                        "fuzzy_max_distance": self.match_config.get("fuzzy_max_distance", 1),
                        "fuzzy_min_score": self.match_config.get("fuzzy_min_score", 0.85),
                        "fuzzy_min_ocr_conf": self.match_config.get("fuzzy_min_ocr_conf", 0.35),
                    })

                    if match["is_suspect"]:
                        status = "suspect"
                        cutoff = datetime.utcnow() - timedelta(seconds=settings.alert_cooldown_seconds)
                        existing = db.query(Alert).filter(
                            Alert.plate_read == ocr["text"],
                            Alert.created_at >= cutoff,
                        ).first()
                        if existing is None:
                            alert = Alert(
                                plate_read=ocr["text"],
                                plate_matched=match["matched_plate"],
                                severity=match["severity"],
                                reason=match["reason"],
                                match_type=match["match_type"],
                                source=source,
                                frame_index=frame_index,
                                timecode=timecode,
                                crop_url=crop_url,
                                capture_url=f"/api/v1/files/annotated/{request_id}.jpg",
                            )
                            db.add(alert)
                            db.flush()
                            match["alert_id"] = alert.id
                            match["notify"] = True
                        else:
                            match["alert_id"] = existing.id
                            match["notify"] = False

                    plate_result = {
                        "bbox": full_bbox,
                        "confidence": plate_det.confidence,
                        "crop_url": crop_url,
                        "ocr": ocr,
                        "match": match,
                    }
                    p_color = (40, 40, 225) if status == "suspect" else (240, 120, 20)
                    cv2.rectangle(annotated, (px1c, py1c), (px2c, py2c), p_color, 2)
                    plate_label = f"PLAQUE: {format_plate_label(ocr['text'])}" if ocr['text'] else "PLAQUE"
                    labels.append((plate_label, (px1c, max(10, py1c - 26)), p_color))

                    vehicle_result = {
                        "id": idx,
                        "class": "plaque_directe",
                        "confidence": plate_det.confidence,
                        "bbox": full_bbox,
                        "status": status,
                        "plate": plate_result,
                        "match": match,
                        "mode": "direct_plate",
                    }
                    vehicle_results.append(vehicle_result)

                    if persist:
                        db.add(DetectionRow(
                            plate=ocr["text"],
                            vehicle_class="plaque_directe",
                            confidence=plate_det.confidence,
                            suspect=status == "suspect",
                            source=source,
                            payload_json=json.dumps(vehicle_result),
                        ))

                db.commit()

            timings["plate_det"] = round(total_plate_det_time * 1000, 2)
            timings["enhance_plate"] = round(total_enhance_plate_time * 1000, 2)
            timings["ocr"] = round(total_ocr_time * 1000, 2)
            annotated = _draw_labels(annotated, labels)
            annotated_name = f"{request_id}.jpg"
            annotated_url = f"/api/v1/files/annotated/{annotated_name}"
            cv2.imwrite(str(output_dir / annotated_name), annotated)
            timings["total"] = round((time.perf_counter() - started) * 1000, 2)
            payload = {
                "request_id": request_id,
                "image": {"width": w, "height": h},
                "vehicles": vehicle_results,
                "timings_ms": timings,
                "annotated_image_url": annotated_url,
                "pipeline_mode": "direct_plate",
                "debug": bool(debug),
            }
            if return_image:
                payload["_annotated_bgr"] = annotated
            return payload

        # ── MODE A: Full Cascade Vehicle → Plate → OCR (default) ────────────────
        # 1. Detection of Vehicles (YOLO)
        step = time.perf_counter()
        vehicles = self.registry.vehicle.detect(
            enhanced, vehicle_threshold, imgsz=int(self.enhancement_cfg.get("imgsz", 960))
        )
        timings["vehicle_det"] = round((time.perf_counter() - step) * 1000, 2)

        with Session(engine) as db:
            for index, vehicle in enumerate(vehicles):
                x1, y1, x2, y2 = vehicle.bbox
                class_name = vehicle.class_name or "car"

                # Generous padding (especially downward where bumper/plate is located)
                pad_x = int((x2 - x1) * 0.08)
                pad_y_top = int((y2 - y1) * 0.05)
                pad_y_bottom = int((y2 - y1) * 0.30)

                cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y_top)
                cx2, cy2 = min(w, x2 + pad_x), min(h, y2 + pad_y_bottom)
                original_crop = image_bgr[cy1:cy2, cx1:cx2].copy()
                if original_crop.size == 0:
                    continue

                plate_result = None
                status = "no_plate"

                # 2. Detection of Plate inside cropped vehicle (YOLO)
                p_step = time.perf_counter()
                plates = self.registry.plate.detect(original_crop, plate_threshold, imgsz=640)
                total_plate_det_time += (time.perf_counter() - p_step)

                # Fallback: if YOLO plate detector found 0 plates, check morphological candidates
                if not plates and settings.morphological_fallback:
                    candidates = find_morphological_plate_candidates(original_crop)
                    for mx1, my1, mx2, my2 in candidates:
                        cand_crop = original_crop[my1:my2, mx1:mx2]
                        r = self.registry.ocr.read(cand_crop)
                        cand_clean = "".join(c for c in r.raw_text if c.isalnum() or "\u0600" <= c <= "\u06ff")
                        if len(cand_clean) >= 4:
                            plates = [Detection([mx1, my1, mx2, my2], 0.85, "plate")]
                            break

                if plates:
                    plate = max(plates, key=lambda item: item.confidence)
                    px1, py1, px2, py2 = plate.bbox
                    ph, pw = original_crop.shape[:2]
                    pp = int(max(px2 - px1, py2 - py1) * 0.08)
                    px1, py1 = max(0, px1 - pp), max(0, py1 - pp)
                    px2, py2 = min(pw, px2 + pp), min(ph, py2 + pp)
                    plate_crop = original_crop[py1:py2, px1:px2].copy()

                    if plate_crop.size > 0:
                        crop_name = f"{request_id}_{index}_plate.jpg"
                        crop_url = f"/api/v1/files/crops/{crop_name}"
                        cv2.imwrite(str(crop_dir / crop_name), plate_crop)
                        full_bbox = [cx1 + px1, cy1 + py1, cx1 + px2, cy1 + py2]
                        found_plate_areas.append(full_bbox)

                        # 3. Multi-variant enhancement & OCR
                        e_step = time.perf_counter()
                        image_variants = {"raw": plate_crop} if settings.ocr_backend == "crnn" else variants(plate_crop)
                        total_enhance_plate_time += (time.perf_counter() - e_step)

                        ocr_step = time.perf_counter()
                        best = None
                        for variant_name, variant_image in image_variants.items():
                            reading = self.registry.ocr.read(variant_image)
                            candidate = postprocess(reading.raw_text, reading.chars, reading.confidence, self.allowed_profiles)
                            candidate["variant"] = variant_name
                            if best is None or (candidate["valid_format"], candidate["confidence"]) > (
                                best["valid_format"], best["confidence"]
                            ):
                                best = candidate
                        total_ocr_time += (time.perf_counter() - ocr_step)

                        ocr = best or postprocess("", [], 0.0)
                        status = "ok" if ocr["valid_format"] else "unreadable"
                        if ocr["valid_format"] and ocr["confidence"] < 0.35:
                            status = "low_confidence"

                        # 4. Watchlist Matching
                        match = find_match(db, ocr["text"], ocr["confidence"], {
                            "fuzzy_max_distance": self.match_config.get("fuzzy_max_distance", 1),
                            "fuzzy_min_score": self.match_config.get("fuzzy_min_score", 0.85),
                            "fuzzy_min_ocr_conf": self.match_config.get("fuzzy_min_ocr_conf", 0.35),
                        })

                        plate_result = {
                            "bbox": full_bbox,
                            "confidence": plate.confidence,
                            "crop_url": crop_url,
                            "ocr": ocr,
                            "match": match,
                        }

                        if match["is_suspect"]:
                            status = "suspect"
                            cutoff = datetime.utcnow() - timedelta(seconds=settings.alert_cooldown_seconds)
                            existing = db.query(Alert).filter(
                                Alert.plate_read == ocr["text"],
                                Alert.created_at >= cutoff,
                            ).first()
                            if existing is None:
                                alert = Alert(
                                    plate_read=ocr["text"],
                                    plate_matched=match["matched_plate"],
                                    severity=match["severity"],
                                    reason=match["reason"],
                                    match_type=match["match_type"],
                                    source=source,
                                    frame_index=frame_index,
                                    timecode=timecode,
                                    crop_url=crop_url,
                                    capture_url=f"/api/v1/files/annotated/{request_id}.jpg",
                                )
                                db.add(alert)
                                db.flush()
                                match["alert_id"] = alert.id
                                match["notify"] = True
                            else:
                                match["alert_id"] = existing.id
                                match["notify"] = False

                        plate_box_color = (40, 40, 225) if status == "suspect" else (240, 120, 20)
                        cv2.rectangle(annotated, (full_bbox[0], full_bbox[1]), (full_bbox[2], full_bbox[3]), plate_box_color, 2)
                        plate_label = f"PLAQUE: {format_plate_label(ocr['text'])}" if ocr['text'] else "PLAQUE"
                        labels.append((plate_label, (full_bbox[0], max(10, full_bbox[1] - 26)), plate_box_color))

                vehicle_result = {
                    "id": index,
                    "class": class_name,
                    "confidence": vehicle.confidence,
                    "bbox": [cx1, cy1, cx2, cy2],
                    "status": status,
                    "plate": plate_result,
                }
                if plate_result and "match" in plate_result:
                    vehicle_result["match"] = plate_result["match"]
                vehicle_results.append(vehicle_result)

                # Vehicle box annotation
                v_box_color = (35, 35, 230) if status == "suspect" else (180, 100, 40)
                cv2.rectangle(annotated, (cx1, cy1), (cx2, cy2), v_box_color, 2)
                veh_label = f"{class_name.upper()} #{index+1} ({vehicle.confidence:.2f})"
                if status == "suspect":
                    veh_label = f"SUSPECT #{index+1} [{class_name.upper()}]"
                labels.append((veh_label, (cx1, max(10, cy1 - 26)), v_box_color))

                if persist:
                    db.add(DetectionRow(
                        plate=(plate_result["ocr"]["text"] if plate_result else ""),
                        vehicle_class=class_name,
                        confidence=vehicle.confidence,
                        suspect=status == "suspect",
                        source=source,
                        payload_json=json.dumps(vehicle_result),
                    ))

            # ----------------------------------------------------
            # 5. GLOBAL SCENE RECOVERY (Catch plates missed by vehicle bbox)
            # ----------------------------------------------------
            global_candidates = (
                find_morphological_plate_candidates(image_bgr) if settings.morphological_fallback else []
            )
            for gx1, gy1, gx2, gy2 in global_candidates:
                # Check overlap with already detected plates
                overlapping = False
                for bx1, by1, bx2, by2 in found_plate_areas:
                    if not (gx2 < bx1 or gx1 > bx2 or gy2 < by1 or gy1 > by2):
                        overlapping = True
                        break
                if overlapping:
                    continue

                g_crop = image_bgr[gy1:gy2, gx1:gx2]
                g_reading = self.registry.ocr.read(g_crop)
                g_clean = "".join(c for c in g_reading.raw_text if c.isalnum() or "\u0600" <= c <= "\u06ff")
                if len(g_clean) >= 4:
                    # Valid plate recovered!
                    g_ocr = postprocess(g_reading.raw_text, g_reading.chars, g_reading.confidence, self.allowed_profiles)
                    g_status = "ok" if g_ocr["valid_format"] else "unreadable"
                    g_match = find_match(db, g_ocr["text"], g_ocr["confidence"], {
                        "fuzzy_max_distance": self.match_config.get("fuzzy_max_distance", 1),
                        "fuzzy_min_score": self.match_config.get("fuzzy_min_score", 0.85),
                        "fuzzy_min_ocr_conf": self.match_config.get("fuzzy_min_ocr_conf", 0.35),
                    })
                    if g_match["is_suspect"]:
                        g_status = "suspect"

                    crop_name = f"{request_id}_rec_{len(vehicle_results)}_plate.jpg"
                    crop_url = f"/api/v1/files/crops/{crop_name}"
                    cv2.imwrite(str(crop_dir / crop_name), g_crop)
                    found_plate_areas.append([gx1, gy1, gx2, gy2])

                    g_plate_result = {
                        "bbox": [gx1, gy1, gx2, gy2],
                        "confidence": 0.90,
                        "crop_url": crop_url,
                        "ocr": g_ocr,
                        "match": g_match,
                    }
                    g_veh_result = {
                        "id": len(vehicle_results),
                        "class": "car",
                        "confidence": 0.85,
                        "bbox": [max(0, gx1 - 100), max(0, gy1 - 150), min(w, gx2 + 100), min(h, gy2 + 100)],
                        "status": g_status,
                        "plate": g_plate_result,
                        "match": g_match,
                        "mode": "scene_recovery",  # plaque trouvée par le rattrapage morphologique, pas par YOLO
                    }
                    vehicle_results.append(g_veh_result)

                    p_color = (40, 40, 225) if g_status == "suspect" else (240, 120, 20)
                    cv2.rectangle(annotated, (gx1, gy1), (gx2, gy2), p_color, 2)
                    labels.append((f"PLAQUE: {format_plate_label(g_ocr['text'])}", (gx1, max(10, gy1 - 26)), p_color))

            db.commit()

        timings["plate_det"] = round(total_plate_det_time * 1000, 2)
        timings["enhance_plate"] = round(total_enhance_plate_time * 1000, 2)
        timings["ocr"] = round(total_ocr_time * 1000, 2)

        annotated = _draw_labels(annotated, labels)
        annotated_name = f"{request_id}.jpg"
        annotated_url = f"/api/v1/files/annotated/{annotated_name}"
        cv2.imwrite(str(output_dir / annotated_name), annotated)
        timings["total"] = round((time.perf_counter() - started) * 1000, 2)

        payload = {
            "request_id": request_id,
            "image": {"width": w, "height": h},
            "vehicles": vehicle_results,
            "timings_ms": timings,
            "annotated_image_url": annotated_url,
            "debug": bool(debug),
        }
        if return_image:
            payload["_annotated_bgr"] = annotated
        return payload


_STD_PLATE = re.compile(r"^\s*(\d{1,3})\s*تونس\s*(\d{1,4})\s*$")
# « تونس » déjà façonné (formes de présentation arabes) et écrit dans l'ordre visuel
# gauche→droite : ﺲ ﻧ ﻮ ﺗ. Pillow sans libraqm ne gère ni le bidi ni la ligature.
_TOUNES_VISUAL = "ﺲﻧﻮﺗ"


def format_plate_label(text: str) -> str:
    """Texte de plaque pour l'image annotée : « 153 تونس 8783 » comme sur la plaque."""
    match = _STD_PLATE.match(text or "")
    if not match:
        return text
    return f"{match.group(1)} {_TOUNES_VISUAL} {match.group(2)}"


def _draw_labels(image: np.ndarray, labels: list[tuple[str, tuple[int, int], tuple[int, int, int]]]) -> np.ndarray:
    if not labels:
        return image
    canvas = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", 18)
    except OSError:
        font = ImageFont.load_default()

    for text, origin, color_bgr in labels:
        x, y = origin
        color_rgb = (color_bgr[2], color_bgr[1], color_bgr[0])
        try:
            bbox = draw.textbbox((x, y), text, font=font)
            pad = 3
            bg_box = [bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad]
            draw.rectangle(bg_box, fill=(15, 23, 42))
            draw.rectangle(bg_box, outline=color_rgb, width=2)
            draw.text((x, y), text, font=font, fill=(255, 255, 255))
        except Exception:
            draw.text((x, y), text, font=font, fill=color_rgb)

    return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)
