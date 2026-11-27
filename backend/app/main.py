from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError

from backend.app.api.v1 import alerts, analyze, detections, health, watchlist
from backend.app.core.errors import validation_handler
from backend.app.models_zoo.registry import ModelRegistry
from backend.app.pipeline.orchestrator import ALPRPipeline


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.registry = ModelRegistry()
    app.state.pipeline = ALPRPipeline(app.state.registry)
    yield


def create_app() -> FastAPI:
    app = FastAPI(title="CVision ALPR", version="1.0.0", lifespan=lifespan)
    app.add_exception_handler(RequestValidationError, validation_handler)
    app.include_router(health.router, prefix="/api/v1")
    app.include_router(analyze.router, prefix="/api/v1")
    app.include_router(watchlist.router, prefix="/api/v1")
    app.include_router(alerts.router, prefix="/api/v1")
    app.include_router(detections.router, prefix="/api/v1")
    return app


app = create_app()
