from __future__ import annotations

import argparse
import base64
import binascii
import json
import logging
import mimetypes
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

import cv2
import numpy as np

from duckmini.agent.multimodal_agent import MultimodalRobotAgent
from duckmini.gpu import gpu_if_available
from duckmini.simulation.duckmini_env import DuckMiniEnv
from duckmini.utils.safety import VALID_COMMANDS, validate_llm_response
from duckmini.vision.gemini_vision import GeminiVisionReasoner
from duckmini.vision.overlay import annotate_robot_vision
from duckmini.vision.robot_compositor import RobotFrameCompositor

logger = logging.getLogger(__name__)
FRONTEND_ROOT = Path(__file__).resolve().parent.parent / "frontend" / "dist"
MAX_REQUEST_BYTES = 4 * 1024 * 1024
MAX_IMAGE_BYTES = 3 * 1024 * 1024
SIMULATION_FRAMES_PER_COMMAND = 50
ROOM_SIMULATION_FRAMES_PER_COMMAND = 50


@gpu_if_available(duration=10)
def _predict_policy(policy, observation):
    return policy.predict(observation, deterministic=True)


class SupersededCommandError(Exception):
    pass


def decode_camera_image(data_url: str) -> np.ndarray:
    if not isinstance(data_url, str) or not data_url.startswith("data:image/"):
        raise ValueError("A browser-captured image is required.")
    try:
        header, encoded = data_url.split(",", 1)
        if ";base64" not in header:
            raise ValueError("Camera image must be base64 encoded.")
        image_bytes = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError("Camera image data is invalid.") from exc
    if not image_bytes or len(image_bytes) > MAX_IMAGE_BYTES:
        raise ValueError("Camera image is empty or exceeds the 3 MB limit.")

    frame = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Camera image could not be decoded.")
    height, width = frame.shape[:2]
    if width > 1920 or height > 1200:
        raise ValueError("Camera image dimensions must not exceed 1920 x 1200.")
    return frame


class DuckminiWebController:
    def __init__(self):
        self.env = DuckMiniEnv(render_mode="rgb_array")
        self.observation, _ = self.env.reset()
        self.policy = self._load_policy()
        self.simulation_thread = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="duckmini-simulation"
        )
        self.reasoner = GeminiVisionReasoner()
        self.lock = threading.Lock()
        self.generation = 0
        self.pending = False
        self.remaining_steps = 0
        self.ball_physics_active = False
        self.action = np.zeros(3, dtype=np.float32)
        self.decision = {"command": "stop", "reason": "Waiting for a web command."}
        self.camera_frame: np.ndarray | None = None
        self.compositor: RobotFrameCompositor | None = None
        self.compositor_size: tuple[int, int] | None = None

    def _load_policy(self):
        policy_path = os.getenv("DUCKMINI_PPO_PATH")
        if not policy_path:
            return None

        target = Path(policy_path).expanduser()
        if not target.is_file():
            raise FileNotFoundError(f"PPO policy file does not exist: {target}")
        from stable_baselines3 import PPO

        policy = PPO.load(str(target), device="auto")
        if (
            policy.observation_space.shape != self.env.observation_space.shape
            or policy.action_space.shape != self.env.action_space.shape
        ):
            raise ValueError("PPO policy observation/action shapes do not match DuckMiniEnv.")
        logger.info("Loaded Duckmini PPO policy from %s", target)
        return policy

    def _set_camera_frame_locked(self, frame: np.ndarray) -> None:
        height, width = frame.shape[:2]
        size = (width, height)
        if self.compositor is not None and self.compositor_size != size:
            compositor = self.compositor
            self.simulation_thread.submit(compositor.close).result()
            self.compositor = None
        if self.compositor is None:
            self.compositor = self.simulation_thread.submit(
                RobotFrameCompositor, self.env.model, width, height
            ).result()
            self.compositor_size = size
        self.camera_frame = frame.copy()

    def submit_command(
        self,
        command: str,
        frame: np.ndarray | None,
        *,
        allow_natural_language: bool = False,
    ) -> tuple[dict[str, str], int]:
        normalized_command = command.strip().lower()
        if not normalized_command or (
            not allow_natural_language and normalized_command not in VALID_COMMANDS
        ):
            raise ValueError(f"Unsupported command: {command}")
        if normalized_command != "stop" and frame is None:
            raise ValueError("Enable the webcam before sending a movement command.")

        with self.lock:
            self.generation += 1
            generation = self.generation
            self.pending = normalized_command != "stop"
            self.action = np.zeros(3, dtype=np.float32)
            self.remaining_steps = 0
            try:
                if frame is not None:
                    self._set_camera_frame_locked(frame)
            except (RuntimeError, ValueError, IndexError):
                self.pending = False
                raise

            if normalized_command == "stop" and not allow_natural_language:
                self.pending = False
                self.decision = {
                    "command": "stop",
                    "reason": "Stop requested from the web control panel.",
                }
                self.remaining_steps = 1 if self.camera_frame is not None else 0
                return self.decision.copy(), self.remaining_steps

        raw_decision = self.reasoner.reason(normalized_command, frame)
        try:
            decision = validate_llm_response(raw_decision)
        except (TypeError, ValueError) as exc:
            logger.warning("Invalid Gemini decision; stopping the simulation: %s", exc)
            decision = {
                "command": "stop",
                "reason": "Gemini returned an invalid decision; simulation stopped.",
            }

        with self.lock:
            if generation != self.generation:
                raise SupersededCommandError("A newer web command replaced this request.")
            self.pending = False
            self.decision = decision
            self.action = MultimodalRobotAgent.command_to_action(decision["command"])
            if self.policy is not None and decision["command"] != "stop":
                policy_action, _ = _predict_policy(self.policy, self.observation)
                self.action = np.clip(
                    0.7 * self.action + 0.3 * policy_action,
                    -1.0,
                    1.0,
                ).astype(np.float32)
            self.remaining_steps = (
                SIMULATION_FRAMES_PER_COMMAND
                if decision["command"] != "stop"
                else 1
            )
            return self.decision.copy(), self.remaining_steps

    def submit_room_command(self, command: str) -> tuple[dict[str, str], int]:
            normalized_command = command.strip().lower()
            if normalized_command not in VALID_COMMANDS:
                raise ValueError(f"Unsupported command: {command}")

            with self.lock:
                self.generation += 1
                self.pending = False
                self.action = MultimodalRobotAgent.command_to_action(normalized_command)
                self.decision = {
                    "command": normalized_command,
                    "reason": (
                        "Executing directly in the virtual MuJoCo room; "
                        "webcam and Gemini are not required."
                        if normalized_command != "stop"
                        else "Robot stopped in the virtual MuJoCo room."
                    ),
                }
                self.remaining_steps = (
                    ROOM_SIMULATION_FRAMES_PER_COMMAND
                    if normalized_command != "stop"
                    else 0
                )
                return self.decision.copy(), (
                    self.remaining_steps if self.remaining_steps else 1
                )

    def set_room_friction(self, coefficient: float) -> float:
        with self.lock:
            return self.simulation_thread.submit(
                self.env.set_ball_ground_friction,
                coefficient,
            ).result()

    def next_frame(self) -> tuple[bytes, bool, int]:
        with self.lock:
            if self.camera_frame is None or self.compositor is None:
                raise ValueError("Capture a webcam frame before requesting the simulation view.")
            return self.simulation_thread.submit(self._advance_and_render_locked).result()

    def next_room_frame(self) -> tuple[bytes, bool, int]:
            with self.lock:
                return self.simulation_thread.submit(
                    self._advance_and_render_room_locked
                ).result()

    def _advance_and_render_room_locked(self) -> tuple[bytes, bool, int]:
            if self.remaining_steps > 0:
                self.observation, _, terminated, truncated, _ = self.env.step(self.action)
                self.remaining_steps -= 1
                if terminated or truncated:
                    self.observation, _ = self.env.reset()
                    self.remaining_steps = 0
            else:
                self.env.advance_ball_physics()

            self.ball_physics_active = self.env.balls_have_kinetic_energy()

            rendered = self.env.render()
            if rendered is None:
                raise RuntimeError("The virtual room renderer did not return an image.")
            display_frame = annotate_robot_vision(
                cv2.cvtColor(rendered, cv2.COLOR_RGB2BGR),
                self.decision,
            )
            encoded_ok, encoded = cv2.imencode(
                ".jpg",
                display_frame,
                [cv2.IMWRITE_JPEG_QUALITY, 84],
            )
            if not encoded_ok:
                raise RuntimeError("Unable to encode the virtual room frame.")
            return (
                encoded.tobytes(),
                self.remaining_steps > 0 or self.ball_physics_active,
                self.remaining_steps,
            )

    def _advance_and_render_locked(self) -> tuple[bytes, bool, int]:
        if self.remaining_steps > 0:
            self.observation, _, terminated, truncated, _ = self.env.step(self.action)
            self.remaining_steps -= 1
            if terminated or truncated:
                self.observation, _ = self.env.reset()
                self.remaining_steps = 0

        composite = self.compositor.compose(self.camera_frame, self.env.data)
        display_frame = annotate_robot_vision(composite, self.decision)
        encoded_ok, encoded = cv2.imencode(
            ".jpg",
            display_frame,
            [cv2.IMWRITE_JPEG_QUALITY, 82],
        )
        if not encoded_ok:
            raise RuntimeError("Unable to encode the simulation frame.")
        return (
            encoded.tobytes(),
            self.remaining_steps > 0,
            self.remaining_steps,
        )

    def status(self) -> dict[str, object]:
        with self.lock:
            return {
                "ready": True,
                "simulation": "MuJoCo virtual 3D room",
                "pending": self.pending,
                "active": self.remaining_steps > 0 or self.ball_physics_active,
                "policy": "PPO enabled" if self.policy is not None else "kinematic command fallback",
                "decision": self.decision.copy(),
            }

    def close(self) -> None:
        with self.lock:
            self.simulation_thread.submit(self._close_simulation).result()
        self.simulation_thread.shutdown(wait=True)

    def _close_simulation(self) -> None:
        if self.compositor is not None:
            self.compositor.close()
            self.compositor = None
        self.env.close()


def make_request_handler(controller: DuckminiWebController):
    class DuckminiRequestHandler(BaseHTTPRequestHandler):
        server_version = "DuckminiLocal/1.0"

        def _json_response(self, status: int, payload: dict[str, object]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _check_local_host(self) -> bool:
            host = self.headers.get("Host", "")
            try:
                parsed_host = urlsplit(f"//{host}")
                valid_port = parsed_host.port == self.server.server_port
            except ValueError:
                valid_port = False
                parsed_host = None
            if (
                parsed_host is None
                or parsed_host.hostname not in {"localhost", "127.0.0.1"}
                or not valid_port
            ):
                self._json_response(403, {"error": "Only local browser access is allowed."})
                return False
            return True

        def _check_same_origin(self, require_fetch_metadata: bool = False) -> bool:
            if not self._check_local_host():
                return False
            origin = self.headers.get("Origin")
            if origin:
                try:
                    parsed_origin = urlsplit(origin)
                except ValueError:
                    self._json_response(
                        403, {"error": "Cross-origin requests are not allowed."}
                    )
                    return False
                if (
                    parsed_origin.scheme != "http"
                    or parsed_origin.netloc.lower()
                    != self.headers.get("Host", "").lower()
                ):
                    self._json_response(
                        403, {"error": "Cross-origin requests are not allowed."}
                    )
                    return False
            else:
                fetch_site = self.headers.get("Sec-Fetch-Site", "").lower()
                if fetch_site not in {"same-origin", "none"} or (
                    require_fetch_metadata and fetch_site != "same-origin"
                ):
                    self._json_response(
                        403, {"error": "Same-origin browser requests are required."}
                    )
                    return False
            return True

        def do_GET(self) -> None:
            if not self._check_local_host():
                return
            request_path = urlsplit(self.path).path
            if request_path == "/api/status":
                self._json_response(200, controller.status())
                return
            if request_path == "/api/frame":
                if not self._check_same_origin(require_fetch_metadata=True):
                    return
                try:
                    frame, active, remaining = controller.next_frame()
                except ValueError as exc:
                    self._json_response(409, {"error": str(exc)})
                    return
                except (RuntimeError, IndexError) as exc:
                    logger.exception("Could not render a web simulation frame")
                    self._json_response(500, {"error": str(exc)})
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(frame)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Simulation-Active", str(active).lower())
                self.send_header("X-Steps-Remaining", str(remaining))
                self.end_headers()
                self.wfile.write(frame)
                return
            self._serve_frontend(request_path)

        def _serve_frontend(self, request_path: str) -> None:
            relative_path = unquote(request_path).lstrip("/") or "index.html"
            root = FRONTEND_ROOT.resolve()
            target = (root / relative_path).resolve()
            try:
                target.relative_to(root)
            except ValueError:
                self._json_response(403, {"error": "Invalid frontend path."})
                return
            if not root.is_dir():
                self._json_response(
                    503,
                    {"error": "Build the Vite frontend with `npm run build` first."},
                )
                return
            if not target.is_file():
                self._json_response(404, {"error": "Page not found."})
                return
            content = target.read_bytes()
            content_type = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(content)

        def do_POST(self) -> None:
            if not self._check_same_origin():
                return
            if urlsplit(self.path).path != "/api/command":
                self._json_response(404, {"error": "Endpoint not found."})
                return
            try:
                content_length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._json_response(400, {"error": "Invalid Content-Length header."})
                return
            if content_length <= 0 or content_length > MAX_REQUEST_BYTES:
                self._json_response(413, {"error": "Request body is empty or exceeds 4 MB."})
                return
            body = self.rfile.read(content_length)
            if len(body) != content_length:
                self._json_response(400, {"error": "Incomplete request body."})
                return
            try:
                payload = json.loads(body)
            except (json.JSONDecodeError, UnicodeDecodeError):
                self._json_response(400, {"error": "Request body must be valid JSON."})
                return
            if not isinstance(payload, dict):
                self._json_response(400, {"error": "Request JSON must be an object."})
                return

            command = str(payload.get("command", "")).strip().lower()
            if command not in VALID_COMMANDS:
                self._json_response(400, {"error": "Unsupported robot command."})
                return
            image_data = payload.get("image")
            try:
                frame = decode_camera_image(image_data) if image_data else None
                decision, steps = controller.submit_command(command, frame)
            except SupersededCommandError as exc:
                self._json_response(409, {"error": str(exc)})
                return
            except ValueError as exc:
                self._json_response(400, {"error": str(exc)})
                return
            except (RuntimeError, IndexError) as exc:
                logger.exception("Could not process a web simulation command")
                self._json_response(500, {"error": str(exc)})
                return
            self._json_response(
                200,
                {
                    "decision": decision,
                    "simulation_frames": steps,
                    "simulation": "kinematic MuJoCo preview",
                },
            )

        def log_message(self, format_string: str, *args: object) -> None:
            logger.info("%s - %s", self.address_string(), format_string % args)

    return DuckminiRequestHandler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Duckmini's local web control panel.")
    parser.add_argument("--port", type=int, default=8081, help="Local web server port")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    controller = DuckminiWebController()
    try:
        server = ThreadingHTTPServer(
            ("127.0.0.1", args.port),
            make_request_handler(controller),
        )
    except OSError:
        controller.close()
        raise
    server.daemon_threads = True
    print(
        f"Duckmini web control ready at http://127.0.0.1:{args.port} "
        "(simulation only; press Ctrl+C to stop).",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Duckmini web control.", flush=True)
    finally:
        server.server_close()
        controller.close()


if __name__ == "__main__":
    main()
