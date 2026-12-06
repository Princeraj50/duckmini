from __future__ import annotations

import hmac
import logging
import os
import threading
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

from duckmini.config import CONFIG
from duckmini.simulation.duckmini_env import (
    BALL_RESTITUTION_COEFFICIENT,
    DEFAULT_BALL_GROUND_FRICTION,
    MAX_BALL_GROUND_FRICTION,
    MIN_BALL_GROUND_FRICTION,
)
from duckmini.voice.audio import VoiceCommandSource
from duckmini.web_server import (
    MAX_REQUEST_BYTES,
    SupersededCommandError,
    DuckminiWebController,
    decode_camera_image,
)

logger = logging.getLogger(__name__)
DEFAULT_LOCAL_API_TOKEN = "local-dev-token"
DEFAULT_CORS_ALLOW_ORIGINS = (
    "http://127.0.0.1:5173,http://localhost:5173"
)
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
    if not configured:
        configured = DEFAULT_CORS_ALLOW_ORIGINS
    return {
        origin.strip().rstrip("/")
        for origin in configured.split(",")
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
    api_token = _configured_api_token()
    app.state.controller = DuckminiWebController()
    try:
        app.state.voice_source = VoiceCommandSource(
            sample_rate_hz=CONFIG.sample_rate_hz,
            record_seconds=CONFIG.audio_record_seconds,
        )
        app.state.voice_lock = threading.Lock()
        app.state.allowed_origins = _configured_origins()
        app.state.api_token = api_token
        yield
    finally:
        app.state.controller.close()


app = FastAPI(
    title="Duckmini Robotics API",
    description="Local-first visual command and kinematic MuJoCo simulation API.",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=sorted(_configured_origins()),
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type"],
    expose_headers=["X-Simulation-Active", "X-Steps-Remaining"],
)


class CommandRequest(BaseModel):
    command: CommandName
    image: str | None = Field(default=None, max_length=MAX_REQUEST_BYTES)


class RoomCommandRequest(BaseModel):
    command: CommandName


class RoomPhysicsRequest(BaseModel):
    friction_coefficient: float = Field(
        default=DEFAULT_BALL_GROUND_FRICTION,
        ge=MIN_BALL_GROUND_FRICTION,
        le=MAX_BALL_GROUND_FRICTION,
    )


class VoiceCommandRequest(BaseModel):
    transcript: str = Field(min_length=1, max_length=500)
    image: str = Field(min_length=1, max_length=MAX_REQUEST_BYTES)


class VoiceCaptureRequest(BaseModel):
    seconds: int = Field(default=7, ge=1, le=10)


class SimulationStepRequest(BaseModel):
    steps: int = Field(default=1, ge=1, le=10)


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
                content={"detail": "Request body exceeds the 4 MB limit."},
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
        raise HTTPException(status_code=401, detail="A valid Duckmini API token is required.")


def _controller(request: Request) -> DuckminiWebController:
    return request.app.state.controller


def _decode_image(image_data: str | None):
    try:
        return decode_camera_image(image_data) if image_data else None
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _submit_command(
    controller: DuckminiWebController,
    command: str,
    image_data: str | None,
    *,
    allow_natural_language: bool = False,
) -> dict[str, object]:
    frame = _decode_image(image_data)
    try:
        decision, simulation_frames = controller.submit_command(
            command,
            frame,
            allow_natural_language=allow_natural_language,
        )
    except SupersededCommandError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (RuntimeError, IndexError) as exc:
        logger.exception("Could not process a Duckmini command")
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return {
        "decision": decision,
        "simulation_frames": simulation_frames,
        "simulation": "kinematic MuJoCo preview",
    }


def _frame_response(
    controller: DuckminiWebController,
    step_count: int = 1,
) -> Response:
    try:
        frame, active, remaining = b"", False, 0
        for _ in range(step_count):
            frame, active, remaining = controller.next_frame()
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (RuntimeError, IndexError) as exc:
        logger.exception("Could not render a Duckmini simulation frame")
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


def _room_frame_response(controller: DuckminiWebController) -> Response:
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


@app.get("/api/status")
def get_status(request: Request) -> dict[str, object]:
    return _controller(request).status()


@app.post("/api/room/command")
def room_command(request: Request, payload: RoomCommandRequest) -> dict[str, object]:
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
    return _room_frame_response(_controller(request))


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


@app.post("/api/command")
def command(request: Request, payload: CommandRequest) -> dict[str, object]:
    _require_api_access(request)
    _require_browser_origin(request)
    return _submit_command(
        _controller(request),
        payload.command,
        payload.image,
    )


@app.post("/api/voice")
def voice_command(request: Request, payload: VoiceCommandRequest) -> dict[str, object]:
    _require_api_access(request)
    _require_browser_origin(request)
    result = _submit_command(
        _controller(request),
        payload.transcript.strip(),
        payload.image,
        allow_natural_language=True,
    )
    result["transcript"] = payload.transcript.strip()
    return result


@app.post("/api/voice/transcribe")
def transcribe_server_microphone(
    request: Request,
    payload: VoiceCaptureRequest,
) -> dict[str, str]:
    _require_api_access(request)
    _require_browser_origin(request)
    voice_source: VoiceCommandSource = request.app.state.voice_source
    with request.app.state.voice_lock:
        transcript = voice_source.listen(seconds=payload.seconds)
    if not transcript:
        raise HTTPException(
            status_code=503,
            detail=(
                "No voice transcript was captured. Check the Python host microphone "
                "and speech-recognition connectivity."
            ),
        )
    return {"transcript": transcript}


@app.post("/api/simulation/step")
def simulation_step(
    request: Request,
    payload: SimulationStepRequest,
) -> Response:
    _require_api_access(request)
    _require_browser_origin(request)
    return _frame_response(_controller(request), payload.steps)


@app.get("/api/frame")
def get_simulation_frame(request: Request) -> Response:
    _require_api_access(request)
    _require_browser_origin(request)
    return _frame_response(_controller(request))


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
