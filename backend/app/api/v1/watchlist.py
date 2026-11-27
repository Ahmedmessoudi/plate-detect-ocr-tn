import csv
import io
from datetime import datetime

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.app.db.session import Watchlist, engine, normalize_plate

router = APIRouter(tags=["watchlist"])


class WatchlistCreate(BaseModel):
    plate: str
    plate_display: str | None = None
    reason: str = ""
    severity: str = "medium"
    notes: str = ""
    active: bool = True
    expires_at: datetime | None = None


@router.get("/watchlist")
def list_watchlist():
    with Session(engine) as db:
        rows = db.query(Watchlist).all()
        return [{"id": r.id, "plate": r.plate, "plate_display": r.plate_display, "reason": r.reason,
                 "severity": r.severity, "notes": r.notes, "active": r.active,
                 "created_at": r.created_at.isoformat(), "expires_at": r.expires_at.isoformat() if r.expires_at else None} for r in rows]


@router.post("/watchlist")
def create_watchlist(payload: WatchlistCreate):
    plate = normalize_plate(payload.plate)
    if not plate:
        raise HTTPException(422, detail="Plaque invalide.")
    with Session(engine) as db:
        row = Watchlist(plate=plate, plate_display=payload.plate_display or payload.plate,
                        reason=payload.reason, severity=payload.severity, notes=payload.notes,
                        active=payload.active, expires_at=payload.expires_at)
        db.add(row)
        try:
            db.commit()
        except IntegrityError:
            db.rollback()
            raise HTTPException(409, detail="Cette plaque est déjà enregistrée.") from None
        db.refresh(row)
        return {"id": row.id, "plate": row.plate, "plate_display": row.plate_display,
                "reason": row.reason, "severity": row.severity, "active": row.active}


@router.put("/watchlist/{item_id}")
def update_watchlist(item_id: int, payload: WatchlistCreate):
    with Session(engine) as db:
        row = db.get(Watchlist, item_id)
        if row is None:
            raise HTTPException(404, detail="Entrée introuvable.")
        row.plate = normalize_plate(payload.plate)
        row.plate_display = payload.plate_display or payload.plate
        row.reason, row.severity, row.notes, row.active = payload.reason, payload.severity, payload.notes, payload.active
        row.expires_at = payload.expires_at
        db.commit()
        return {"id": row.id, "plate": row.plate, "active": row.active}


@router.delete("/watchlist/{item_id}")
def delete_watchlist(item_id: int):
    with Session(engine) as db:
        row = db.get(Watchlist, item_id)
        if row is None:
            raise HTTPException(404, detail="Entrée introuvable.")
        db.delete(row)
        db.commit()
        return {"deleted": True}


@router.post("/watchlist/import")
async def import_watchlist(file: UploadFile = File(...)):  # noqa: B008
    raw = (await file.read()).decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(raw))
    if reader.fieldnames is None or "plate" not in reader.fieldnames:
        raise HTTPException(422, detail="Le CSV doit contenir une colonne plate.")
    imported = 0
    skipped = 0
    with Session(engine) as db:
        for row in reader:
            plate = normalize_plate((row.get("plate") or "").strip())
            if not plate:
                skipped += 1
                continue
            existing = db.query(Watchlist).filter(Watchlist.plate == plate).one_or_none()
            reason = row.get("reason") or ""
            severity = row.get("severity") or "medium"
            notes = row.get("notes") or ""
            if existing is None:
                db.add(Watchlist(plate=plate, plate_display=row.get("plate") or plate,
                                 reason=reason, severity=severity, notes=notes, active=True))
            else:
                existing.reason = reason or existing.reason
                existing.severity = severity or existing.severity
                existing.notes = notes or existing.notes
                existing.active = True
            imported += 1
        db.commit()
    return {"imported": imported, "skipped": skipped}


@router.get("/watchlist/export")
def export_watchlist():
    with Session(engine) as db:
        rows = db.query(Watchlist).all()
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["plate", "reason", "severity", "notes"])
    for row in rows:
        writer.writerow([row.plate, row.reason, row.severity, row.notes])
    return StreamingResponse(io.StringIO(output.getvalue()), media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=watchlist.csv"})
