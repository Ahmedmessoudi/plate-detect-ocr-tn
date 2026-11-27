from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse


class ModelUnavailable(RuntimeError):
    """Raised when a requested detector or OCR backend cannot be used."""


def error_payload(code: str, message: str, details=None):
    return {"error": {"code": code, "message": message, "details": details}}


async def validation_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(status_code=422, content=error_payload("VALIDATION_ERROR", "Requête invalide.", exc.errors()))
