from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from backend.app.db.session import Alert, engine

router = APIRouter(tags=["alerts"])


class AlertStatus(BaseModel):
    status: str


@router.get("/alerts")
def list_alerts():
    with Session(engine) as db:
        rows = db.query(Alert).order_by(Alert.created_at.desc()).all()
        return [{"id": r.id, "created_at": r.created_at.isoformat(), "plate_read": r.plate_read,
                 "plate_matched": r.plate_matched, "severity": r.severity, "reason": r.reason,
                 "match_type": r.match_type, "status": r.status, "source": r.source,
                 "frame_index": r.frame_index, "timecode": r.timecode,
                 "crop_url": r.crop_url, "capture_url": r.capture_url} for r in rows]


@router.get("/alerts/unread-count")
def unread_count():
    with Session(engine) as db:
        count = db.query(Alert).filter(Alert.status == "new").count()
        last = db.query(Alert).order_by(Alert.created_at.desc()).first()
    latest = None
    if last:
        latest = {"id": last.id, "plate_read": last.plate_read, "severity": last.severity,
                  "created_at": last.created_at.isoformat()}
    return {"count": count, "latest": latest}


@router.patch("/alerts/{alert_id}")
def update_alert(alert_id: int, payload: AlertStatus):
    if payload.status not in {"acknowledged", "confirmed", "false_positive"}:
        raise HTTPException(422, detail="Statut d'alerte invalide.")
    with Session(engine) as db:
        row = db.get(Alert, alert_id)
        if row is None:
            raise HTTPException(404, detail="Alerte introuvable.")
        row.status = payload.status
        db.commit()
        return {"id": row.id, "status": row.status}
