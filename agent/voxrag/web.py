"""Small web server: the browser page and the endpoint that issues LiveKit tokens.

    uvicorn voxrag.web:app --port 8090

The API secret never leaves the server; the browser only receives a short-lived
token that lets it join one room.
"""

from __future__ import annotations

import os
import re
import secrets
from datetime import timedelta
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from livekit import api

STATIC_DIR = Path(__file__).parent / "static"
_SAFE_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

app = FastAPI(title="VoxRAG web", version="0.1.0")


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/api/token")
def token(identity: str | None = Query(None), room: str | None = Query(None)) -> dict:
    key = os.getenv("LIVEKIT_API_KEY")
    secret = os.getenv("LIVEKIT_API_SECRET")
    if not key or not secret:
        raise HTTPException(status_code=500, detail="LIVEKIT_API_KEY and LIVEKIT_API_SECRET are not set")
    identity = identity or f"user-{secrets.token_hex(3)}"
    room = room or f"voxrag-{secrets.token_hex(4)}"
    if not _SAFE_NAME.match(identity) or not _SAFE_NAME.match(room):
        raise HTTPException(status_code=400, detail="identity and room may use letters, digits, '-' and '_'")
    jwt = (
        api.AccessToken(key, secret)
        .with_identity(identity)
        .with_name(identity)
        .with_ttl(timedelta(hours=1))
        .with_grants(api.VideoGrants(room_join=True, room=room, can_publish=True, can_subscribe=True))
        .to_jwt()
    )
    return {
        "token": jwt,
        "url": os.getenv("LIVEKIT_PUBLIC_URL", "ws://localhost:7880"),
        "room": room,
        "identity": identity,
    }


app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
