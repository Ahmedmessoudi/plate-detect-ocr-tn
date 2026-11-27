from datetime import datetime

from rapidfuzz.distance import Levenshtein
from sqlalchemy import select

from backend.app.db.session import Watchlist


def find_match(session, plate: str, ocr_confidence: float, config: dict) -> dict:
    now = datetime.now()
    rows = session.scalars(
        select(Watchlist).where(Watchlist.active.is_(True))
    ).all()
    for row in rows:
        if row.expires_at is not None and row.expires_at < now:
            continue
        if plate == row.plate:
            return {"is_suspect": True, "watchlist_id": row.id, "matched_plate": row.plate,
                    "match_type": "exact", "distance": 0, "score": 1.0,
                    "severity": row.severity, "reason": row.reason}
        if (ocr_confidence >= config["fuzzy_min_ocr_conf"]
                and len(plate) == len(row.plate)):
            distance = Levenshtein.distance(plate, row.plate)
            score = 1.0 - (distance / max(len(plate), len(row.plate), 1))
            if distance <= config["fuzzy_max_distance"] and score >= config["fuzzy_min_score"]:
                return {"is_suspect": True, "watchlist_id": row.id, "matched_plate": row.plate,
                        "match_type": "approximate", "distance": distance, "score": score,
                        "severity": row.severity, "reason": row.reason}
    return {"is_suspect": False, "watchlist_id": None, "matched_plate": None,
            "match_type": None, "distance": None, "score": 0.0, "severity": None, "reason": None}
