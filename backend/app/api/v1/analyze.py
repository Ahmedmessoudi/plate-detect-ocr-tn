import threading
import uuid
from pathlib import Path

import cv2
import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool

from backend.app.core.config import settings
from backend.app.core.errors import ModelUnavailable, error_payload

router = APIRouter(tags=["analysis"])

_IMAGE_TYPES = {"image/jpeg", "image/jpg", "image/pjpeg", "image/png", "image/webp", "application/octet-stream"}
_VIDEO_TYPES = {
    "video/mp4",
    "video/x-msvideo",
    "video/quicktime",
    "video/webm",
    "application/octet-stream",
    "application/mp4",
}
_VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


def _looks_like_image(content: bytes) -> bool:
    if content.startswith(b"\xff\xd8\xff") or content.startswith(b"\x89PNG\r\n\x1a\n"):
        return True
    return len(content) >= 12 and content.startswith(b"RIFF") and content[8:12] == b"WEBP"


def _looks_like_video(content: bytes, filename: str) -> bool:
    suffix = Path(filename or "").suffix.lower()
    if suffix in _VIDEO_SUFFIXES:
        return True
    if len(content) >= 12 and content[4:8] == b"ftyp":
        return True
    return content.startswith(b"RIFF") and b"AVI " in content[:16]


@router.post("/analyze/image")
async def analyze_image(
    request: Request,
    file: UploadFile = File(...),  # noqa: B008
    persist: bool = Form(True),
    debug: bool = Form(False),
    vehicle_conf: float | None = Form(None),
    plate_conf: float | None = Form(None),
    enhance: bool | None = Form(None),
    skip_vehicle_detection: bool = Form(False),
):
    content = await file.read()
    if len(content) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, detail=error_payload("FILE_TOO_LARGE", f"La taille du fichier dépasse la limite autorisée ({settings.max_upload_mb} Mo)."))
    content_type = (file.content_type or "").split(";")[0].lower()
    if content_type not in _IMAGE_TYPES and not _looks_like_image(content):
        raise HTTPException(415, detail=error_payload("UNSUPPORTED_MEDIA_TYPE", "Format d'image non pris en charge."))
    encoded = np.frombuffer(content, dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise HTTPException(422, detail=error_payload("CORRUPTED_IMAGE", "Impossible de décoder l'image."))
    height, width = image.shape[:2]
    if width < 32 or height < 32 or width > 10000 or height > 10000:
        raise HTTPException(422, detail=error_payload("INVALID_DIMENSIONS", "Dimensions d'image non prises en charge."))
    try:
        return await run_in_threadpool(
            request.app.state.pipeline.run_image,
            image,
            persist,
            debug,
            vehicle_conf,
            plate_conf,
            enhance,
            "image",
            None,
            None,
            False,
            skip_vehicle_detection,
        )
    except ModelUnavailable as exc:
        raise HTTPException(503, detail=error_payload("MODEL_UNAVAILABLE", str(exc))) from exc


@router.get("/files/{kind}/{name}")
def serve_file(kind: str, name: str):
    if kind not in {"annotated", "crops"} or Path(name).name != name:
        raise HTTPException(404, detail="Fichier introuvable.")
    path = (Path("data") / kind / name).resolve()
    base = (Path("data") / kind).resolve()
    if base not in path.parents or not path.is_file():
        raise HTTPException(404, detail="Fichier introuvable.")
    return FileResponse(str(path))


@router.get("/files/frames/{job_id}/{name}")
def serve_frame(job_id: str, name: str):
    """Serve individual sampled frames from a video job."""
    if "/" in job_id or "\\" in job_id or "/" in name or "\\" in name:
        raise HTTPException(404, detail="Fichier introuvable.")
    path = (Path("data/frames") / job_id / name).resolve()
    base = Path("data/frames").resolve()
    if base not in path.parents or not path.is_file():
        raise HTTPException(404, detail="Fichier introuvable.")
    return FileResponse(str(path))


jobs: dict[str, dict] = {}


def _plate_rank(reading: dict) -> tuple:
    # Une lecture issue de YOLO prime sur le rattrapage, puis format valide, puis confiance.
    return (reading["source"] == "yolo", reading["valid_format"], reading["confidence"])


def _collect_plates(vehicles: list[dict], plates_by_text: dict[str, dict], timecode: str,
                    timecode_seconds: float, frame_url: str) -> list[dict]:
    """Lectures OCR d'une frame : détail par plaque pour la frame + agrégat sur toute la vidéo.

    - Sur la frame, une plaque lue plusieurs fois (boîtes véhicule qui se chevauchent) n'apparaît
      qu'une fois, avec sa meilleure lecture.
    - ``plates_by_text`` (clé = texte normalisé) garde la meilleure lecture de chaque plaque,
      le nombre de frames où elle apparaît et ses premier / dernier timecodes.
    Renvoie le détail des plaques lues sur cette frame (texte, confiance, recadrage…).
    """
    best_on_frame: dict[str, dict] = {}
    for vehicle in vehicles:
        plate = vehicle.get("plate") or {}
        ocr = plate.get("ocr") or {}
        text = ocr.get("text") or ""
        if not text:
            continue
        match = vehicle.get("match") or plate.get("match") or {}
        is_suspect = vehicle.get("status") == "suspect" or bool(match.get("is_suspect"))
        reading = {
            "text": text,
            "raw_text": ocr.get("raw_text", ""),
            "confidence": float(ocr.get("confidence") or 0.0),
            "valid_format": bool(ocr.get("valid_format")),
            "matched_profile": ocr.get("matched_profile"),
            "variant": ocr.get("variant"),
            "vehicle_class": vehicle.get("class"),
            "status": vehicle.get("status"),
            "source": "rattrapage" if vehicle.get("mode") == "scene_recovery" else "yolo",
            "crop_url": plate.get("crop_url"),
            "suspect": is_suspect,
            "matched_plate": match.get("matched_plate") if is_suspect else None,
            "severity": match.get("severity") if is_suspect else None,
        }
        current = best_on_frame.get(text)
        if current is None or _plate_rank(reading) > _plate_rank(current):
            if current is not None and current["suspect"] and not reading["suspect"]:
                reading.update(suspect=True, matched_plate=current["matched_plate"], severity=current["severity"])
            best_on_frame[text] = reading
        elif reading["suspect"] and not current["suspect"]:
            current.update(suspect=True, matched_plate=reading["matched_plate"], severity=reading["severity"])

    frame_plates = list(best_on_frame.values())
    for reading in frame_plates:
        text = reading["text"]
        entry = plates_by_text.get(text)
        if entry is None:
            entry = plates_by_text[text] = {
                **reading,
                "frame_url": frame_url,
                "best_timecode": timecode,
                "occurrences": 0,
                "first_timecode": timecode,
                "first_seconds": timecode_seconds,
                "last_timecode": timecode,
            }
        elif _plate_rank(reading) > _plate_rank(entry):
            suspect_info = {k: entry[k] for k in ("suspect", "matched_plate", "severity")} if entry["suspect"] else {}
            entry.update(reading, frame_url=frame_url, best_timecode=timecode)
            entry.update(suspect_info)
        if reading["suspect"] and not entry["suspect"]:
            entry.update(suspect=True, matched_plate=reading["matched_plate"], severity=reading["severity"])
        entry["occurrences"] += 1
        entry["last_timecode"] = timecode
    return frame_plates


@router.post("/analyze/video")
async def analyze_video(
    request: Request,
    file: UploadFile = File(...),  # noqa: B008
    annotate_video: bool = Form(False),
    frame_step: int = Form(0),
    interval_seconds: float = Form(1.0),
):
    content = await file.read()
    max_video_mb = max(settings.max_upload_mb, 50)
    if len(content) > max_video_mb * 1024 * 1024:
        raise HTTPException(413, detail=error_payload("FILE_TOO_LARGE", f"La taille du fichier vidéo dépasse la limite ({max_video_mb} Mo)."))
    content_type = (file.content_type or "").split(";")[0].lower()
    filename = file.filename or "video.mp4"
    if content_type not in _VIDEO_TYPES and not _looks_like_video(content, filename):
        raise HTTPException(415, detail=error_payload("UNSUPPORTED_MEDIA_TYPE", "Format vidéo non pris en charge."))

    job_id = str(uuid.uuid4())
    video_dir = Path("data/videos")
    video_dir.mkdir(parents=True, exist_ok=True)
    suffix = Path(filename).suffix.lower()
    if suffix not in _VIDEO_SUFFIXES:
        suffix = ".mp4"
    video_path = video_dir / f"{job_id}{suffix}"
    video_path.write_bytes(content)

    jobs[job_id] = {
        "status": "queued",
        "progress": 0.0,
        "result_url": None,
        "live_alerts": [],
        "timeline": [],
        "sampled_frames": [],   # list of {timecode, frame_url, vehicles_count, has_suspect, plates}
        "plates": [],           # plaques lues (OCR), regroupées par texte : meilleure lecture + occurrences
        "summary": {
            "total_frames_sampled": 0,
            "total_vehicles_detected": 0,
            "total_suspects_found": 0,
            "duration_seconds": 0.0,
        },
    }

    pipeline = request.app.state.pipeline

    def process():
        jobs[job_id]["status"] = "running"
        capture = cv2.VideoCapture(str(video_path))
        writer = None
        try:
            if not capture.isOpened():
                raise RuntimeError("Impossible de lire la vidéo. Conteneur ou codec non reconnu.")
            frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
            fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
            duration = frame_count / fps
            jobs[job_id]["summary"]["duration_seconds"] = round(duration, 2)

            max_duration = 300.0  # Limit to 5 minutes
            if duration > max_duration:
                raise RuntimeError(f"La durée de la vidéo ({duration:.1f}s) dépasse la limite autorisée ({max_duration}s).")

            # Determine frame sampling step
            if interval_seconds > 0:
                step = max(1, int(round(fps * interval_seconds)))
            elif frame_step > 0:
                step = frame_step
            else:
                step = max(1, int(round(fps)))  # Default: 1 frame every 1 second

            jobs[job_id]["step"] = step
            jobs[job_id]["sampling_interval_sec"] = round(step / fps, 2)

            index = 0
            seen_alerts: set[str] = set()
            plates_by_text: dict[str, dict] = {}
            sampled_count = 0
            vehicles_count = 0
            suspects_count = 0

            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                if index % step == 0:
                    sampled_count += 1
                    timecode_sec = index / fps
                    timecode_str = f"{int(timecode_sec // 60):02d}:{int(timecode_sec % 60):02d}s"

                    result = pipeline.run_image(
                        frame,
                        persist=True,
                        source="video",
                        frame_index=index,
                        timecode=timecode_str,
                        return_image=True,  # always get annotated frame for gallery
                    )
                    annotated = result.pop("_annotated_bgr", None)

                    # Save sampled frame (annotated) for gallery display
                    frames_dir = Path("data/frames") / job_id
                    frames_dir.mkdir(parents=True, exist_ok=True)
                    frame_name = f"frame_{sampled_count:04d}_{timecode_str.replace(':', '-')}.jpg"
                    frame_to_save = annotated if annotated is not None else frame
                    cv2.imwrite(str(frames_dir / frame_name), frame_to_save)
                    frame_url = f"/api/v1/files/frames/{job_id}/{frame_name}"
                    n_vehicles = len(result.get("vehicles", []))
                    has_suspect = any(v.get("status") == "suspect" for v in result.get("vehicles", []))
                    frame_plates = _collect_plates(
                        result.get("vehicles", []), plates_by_text, timecode_str, round(timecode_sec, 1), frame_url
                    )
                    jobs[job_id]["plates"] = sorted(
                        plates_by_text.values(),
                        key=lambda p: (p["source"] == "yolo", p["valid_format"], p["occurrences"], p["confidence"]),
                        reverse=True,
                    )
                    jobs[job_id]["sampled_frames"].append({
                        "timecode": timecode_str,
                        "frame_index": index,
                        "frame_url": frame_url,
                        "vehicles_count": n_vehicles,
                        "has_suspect": has_suspect,
                        "plates": frame_plates,
                    })

                    # Only write annotated video if requested
                    if not annotate_video:
                        annotated = None
                    if annotate_video and annotated is not None:
                        if writer is None:
                            output = Path("data/annotated") / f"{job_id}.mp4"
                            output.parent.mkdir(parents=True, exist_ok=True)
                            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                            out_fps = max(1.0, fps / step)
                            writer = cv2.VideoWriter(
                                str(output), fourcc, out_fps, (annotated.shape[1], annotated.shape[0])
                            )
                            jobs[job_id]["annotated_video_url"] = f"/api/v1/files/annotated/{job_id}.mp4"
                        writer.write(annotated)

                    vehicles = result.get("vehicles", [])
                    vehicles_count += len(vehicles)

                    for vehicle in vehicles:
                        match = vehicle.get("match") or {}
                        plate = vehicle.get("plate") or {}
                        ocr = plate.get("ocr") or {}
                        plate_text = ocr.get("text", "")

                        if vehicle.get("status") == "suspect" or match.get("is_suspect"):
                            suspects_count += 1
                            alert_key = f"{match.get('matched_plate', plate_text)}_{int(timecode_sec)}"
                            if alert_key not in seen_alerts:
                                seen_alerts.add(alert_key)
                                live = {
                                    "alert_id": match.get("alert_id"),
                                    "plate_read": plate_text,
                                    "plate_matched": match.get("matched_plate"),
                                    "timecode": timecode_str,
                                    "timecode_seconds": round(timecode_sec, 1),
                                    "frame_index": index,
                                    "severity": match.get("severity", "medium"),
                                    "match_type": match.get("match_type", "exact"),
                                    "reason": match.get("reason", "Véhicule signalé"),
                                    "vehicle_class": vehicle.get("class", "véhicule"),
                                    "crop_url": plate.get("crop_url"),
                                }
                                jobs[job_id]["live_alerts"].append(live)
                                jobs[job_id]["timeline"].append(live)

                jobs[job_id]["progress"] = min(1.0, (index + 1) / frame_count)
                jobs[job_id]["summary"].update({
                    "total_frames_sampled": sampled_count,
                    "total_vehicles_detected": vehicles_count,
                    "total_suspects_found": suspects_count,
                })
                index += 1

            jobs[job_id].update({
                "status": "done",
                "progress": 1.0,
                "result_url": f"/api/v1/jobs/{job_id}",
            })
        except Exception as exc:  # noqa: BLE001
            jobs[job_id].update({"status": "failed", "error": str(exc)})
        finally:
            capture.release()
            if writer is not None:
                writer.release()

    threading.Thread(target=process, daemon=True).start()
    return {"job_id": job_id, "interval_seconds": interval_seconds}


@router.get("/jobs/{job_id}")
def get_job(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404, detail="Job introuvable.")
    return jobs[job_id]
