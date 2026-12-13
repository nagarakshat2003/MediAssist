"""Shared-secret authentication for the API."""

import secrets

from fastapi import HTTPException, Security
from fastapi.security import APIKeyHeader

from app import config

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(provided: str = Security(api_key_header)) -> None:
    # Fail closed: an unconfigured server must not serve patient data.
    if not config.API_KEY:
        raise HTTPException(status_code=503, detail="API_KEY is not configured on the server.")
    if not provided or not secrets.compare_digest(provided.encode(), config.API_KEY.encode()):
        raise HTTPException(status_code=401, detail="Missing or invalid API key.")
