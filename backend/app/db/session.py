from datetime import datetime
from pathlib import Path

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    Integer,
    String,
    Text,
    create_engine,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from backend.app.core.config import settings


class Base(DeclarativeBase):
    pass


class Watchlist(Base):
    __tablename__ = "watchlist"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    plate: Mapped[str] = mapped_column(String(32), unique=True)
    plate_display: Mapped[str] = mapped_column(String(32), default="")
    reason: Mapped[str] = mapped_column(String(255), default="")
    severity: Mapped[str] = mapped_column(String(16), default="medium")
    notes: Mapped[str] = mapped_column(Text, default="")
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)


class Detection(Base):
    __tablename__ = "detections"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    plate: Mapped[str] = mapped_column(String(32), default="")
    vehicle_class: Mapped[str] = mapped_column(String(32), default="")
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    suspect: Mapped[bool] = mapped_column(Boolean, default=False)
    source: Mapped[str] = mapped_column(String(16), default="image")
    payload_json: Mapped[str] = mapped_column(Text, default="{}")


class Alert(Base):
    __tablename__ = "alerts"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    plate_read: Mapped[str] = mapped_column(String(32))
    plate_matched: Mapped[str] = mapped_column(String(32))
    severity: Mapped[str] = mapped_column(String(16))
    reason: Mapped[str] = mapped_column(Text, default="")
    match_type: Mapped[str] = mapped_column(String(16))
    status: Mapped[str] = mapped_column(String(32), default="new")
    source: Mapped[str] = mapped_column(String(16), default="image")
    frame_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    timecode: Mapped[str | None] = mapped_column(String(32), nullable=True)
    crop_url: Mapped[str | None] = mapped_column(String(255), nullable=True)
    capture_url: Mapped[str | None] = mapped_column(String(255), nullable=True)


database_url = settings.database_url
if database_url.startswith("sqlite"):
    db_file = Path("data")
    db_file.mkdir(parents=True, exist_ok=True)
engine = create_engine(database_url, connect_args={"check_same_thread": False} if "sqlite" in database_url else {})
Base.metadata.create_all(engine)


def normalize_plate(value: str) -> str:
    from backend.app.pipeline.postprocess import postprocess

    return postprocess(value)["text"]
