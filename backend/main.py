from __future__ import annotations

import base64
import hmac
import logging
import os
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

from duckmini.simulation.duckmini_env import (
    BALL_RESTITUTION_COEFFICIENT,
    DEFAULT_BALL_GROUND_FRICTION,
    MAX_BALL_GROUND_FRICTION,
    MIN_BALL_GROUND_FRICTION,
)
from duckmini.web_server import MAX_ROOM_FRAME_BATCH, DuckminiWebController

logger = logging.getLogger(__name__)
DEFAULT_LOCAL_API_TOKEN = "local-dev-token"
DEFAULT_CORS_ALLOW_ORIGINS = (
    "https://duckmini.vercel.app,http://127.0.0.1:5173,http://localhost:5173"
)
MAX_REQUEST_BYTES = 16 * 1024
CommandName = Literal[
    "walk_forward",
    "walk_backward",
    "turn_left",
    "turn_right",
    "stop",
    "look_around",
]


def _configured_origins() -> set[str]:
    configured = os.getenv("CORS_ALLOW_ORIGINS", "").strip()
    if os.getenv("RENDER") and not configured:
        raise RuntimeError("Set CORS_ALLOW_ORIGINS in the Render environment.")
    origins = set(DEFAULT_CORS_ALLOW_ORIGINS.split(","))
    if configured:
        origins.update(configured.split(","))
    return {
        origin.strip().rstrip("/")
        for origin in origins
        if origin.strip()
    }


def _configured_api_token() -> str:
    api_token = os.getenv("DUCKMINI_API_TOKEN", "").strip()
    if os.getenv("RENDER") and not api_token:
        raise RuntimeError("Set DUCKMINI_API_TOKEN in the Render environment.")
    if not api_token:
        logger.info("DUCKMINI_API_TOKEN is unset; using the local development token.")
        api_token = DEFAULT_LOCAL_API_TOKEN
    return api_token


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.controller = DuckminiWebController()
    try:
        app.state.allowed_origins = _configured_origins()
        app.state.api_token = _configured_api_token()
        yield
    finally:
        app.state.controller.close()


app = FastAPI(
    title="Duckmini MuJoCo Room API",
    description="Command and render the fixed MuJoCo virtual room.",
    version="1.0.0",
    lifespan=lifespan,
    openapi_url=None,
    docs_url=None,
    redoc_url=None,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=sorted(_configured_origins()),
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type"],
    expose_headers=["X-Simulation-Active", "X-Steps-Remaining"],
)


class RoomCommandRequest(BaseModel):
    command: CommandName


class RoomPhysicsRequest(BaseModel):
    friction_coefficient: float = Field(
        default=DEFAULT_BALL_GROUND_FRICTION,
        ge=MIN_BALL_GROUND_FRICTION,
        le=MAX_BALL_GROUND_FRICTION,
    )


@app.middleware("http")
async def limit_request_size(request: Request, call_next):
    content_length = request.headers.get("Content-Length")
    if content_length:
        try:
            request_size = int(content_length)
        except ValueError:
            return JSONResponse(
                status_code=400,
                content={"detail": "Invalid Content-Length header."},
            )
        if request_size > MAX_REQUEST_BYTES:
            return JSONResponse(
                status_code=413,
                content={"detail": "Request body exceeds the 16 KB limit."},
            )
    return await call_next(request)


def _require_browser_origin(request: Request) -> None:
    origin = request.headers.get("Origin")
    allowed_origins: set[str] = request.app.state.allowed_origins
    if origin:
        if origin.rstrip("/") not in allowed_origins:
            raise HTTPException(status_code=403, detail="Browser origin is not allowed.")
        return

    fetch_site = request.headers.get("Sec-Fetch-Site", "").lower()
    if fetch_site not in {"same-origin", "same-site", "none"}:
        raise HTTPException(
            status_code=403,
            detail="Same-origin browser requests are required.",
        )


def _require_api_access(request: Request) -> None:
    expected_token: str = request.app.state.api_token
    if not expected_token:
        return
    authorization = request.headers.get("Authorization", "")
    scheme, separator, supplied_token = authorization.partition(" ")
    if (
        scheme.lower() != "bearer"
        or not separator
        or not hmac.compare_digest(supplied_token.strip(), expected_token)
    ):
        raise HTTPException(
            status_code=401,
            detail="A valid Duckmini API token is required.",
        )


def _controller(request: Request) -> DuckminiWebController:
    return request.app.state.controller


@app.get("/api/status")
def get_status(request: Request) -> dict[str, object]:
    _require_api_access(request)
    _require_browser_origin(request)
    return _controller(request).status()


@app.post("/api/room/command")
def room_command(
    request: Request,
    payload: RoomCommandRequest,
) -> dict[str, object]:
    _require_api_access(request)
    _require_browser_origin(request)
    try:
        decision, simulation_frames = _controller(request).submit_room_command(
            payload.command
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "decision": decision,
        "simulation_frames": simulation_frames,
        "simulation": "MuJoCo virtual 3D room",
    }


@app.get("/api/room/frame")
def get_room_frame(request: Request) -> Response:
    _require_api_access(request)
    _require_browser_origin(request)
    controller = _controller(request)
    try:
        frame, active, remaining = controller.next_room_frame()
    except (RuntimeError, ValueError, IndexError) as exc:
        logger.exception("Could not render the virtual Duckmini room")
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return Response(
        content=frame,
        media_type="image/jpeg",
        headers={
            "Cache-Control": "no-store",
            "X-Simulation-Active": str(active).lower(),
            "X-Steps-Remaining": str(remaining),
        },
    )


@app.get("/api/room/frames")
def get_room_frames(
    request: Request,
    count: int = Query(default=MAX_ROOM_FRAME_BATCH, ge=1, le=MAX_ROOM_FRAME_BATCH),
) -> dict[str, object]:
    _require_api_access(request)
    _require_browser_origin(request)
    try:
        frames = _controller(request).next_room_frames(count)
    except (RuntimeError, ValueError, IndexError) as exc:
        logger.exception("Could not render a batch of virtual Duckmini room frames")
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return {
        "frames": [
            {
                "image": base64.b64encode(frame).decode("ascii"),
                "active": active,
                "remaining_steps": remaining,
            }
            for frame, active, remaining in frames
        ]
    }


@app.post("/api/room/physics")
def set_room_physics(
    request: Request,
    payload: RoomPhysicsRequest,
) -> dict[str, float]:
    _require_api_access(request)
    _require_browser_origin(request)
    try:
        friction = _controller(request).set_room_friction(
            payload.friction_coefficient
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "friction_coefficient": friction,
        "restitution_coefficient": BALL_RESTITUTION_COEFFICIENT,
    }


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
