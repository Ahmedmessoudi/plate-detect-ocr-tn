from fastapi import APIRouter
from sqlalchemy.orm import Session

from backend.app.db.session import Detection, engine

router = APIRouter(tags=["detections"])


@router.get("/detections")
def detections():
    with Session(engine) as db:
        rows = db.query(Detection).order_by(Detection.created_at.desc()).all()
        return [{"id": r.id, "created_at": r.created_at.isoformat(), "plate": r.plate,
                 "vehicle_class": r.vehicle_class, "confidence": r.confidence,
                 "suspect": r.suspect, "source": r.source} for r in rows]
