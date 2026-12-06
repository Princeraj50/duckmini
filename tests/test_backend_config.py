import os
import sys
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.main import app, _configured_api_token, _configured_origins


class BackendConfigTests(unittest.TestCase):
    def test_openapi_and_docs_are_disabled(self):
        self.assertIsNone(app.openapi_url)
        self.assertIsNone(app.docs_url)
        self.assertIsNone(app.redoc_url)

    def test_api_exposes_room_routes_without_camera_or_audio_routes(self):
        routes = {route.path for route in app.routes}
        self.assertTrue(
            {
                "/api/status",
                "/api/room/command",
                "/api/room/reset",
                "/api/room/frame",
                "/api/room/physics",
            }.issubset(routes)
        )
        self.assertTrue(
            {
                "/api/command",
                "/api/voice",
                "/api/voice/transcribe",
                "/api/frame",
                "/api/simulation/step",
            }.isdisjoint(routes)
        )

    def test_room_command_returns_steps_remaining_for_keyframe_playback(self):
        decision = {
            "command": "walk_forward",
            "reason": "Executing directly in the virtual MuJoCo room.",
        }
        with patch("backend.main.DuckminiWebController") as controller_factory:
            controller_factory.return_value.execute_room_command.return_value = (
                decision,
                b"jpeg-frame",
                43,
            )
            with TestClient(app) as client:
                response = client.post(
                    "/api/room/command",
                    headers={
                        "Authorization": "Bearer local-dev-token",
                        "Origin": "https://duckmini.vercel.app",
                    },
                    json={"command": "walk_forward"},
                )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["steps_remaining"], 43)
        self.assertEqual(response.json()["image"], "anBlZy1mcmFtZQ==")

    def test_room_reset_returns_reset_frame(self):
        decision = {
            "command": "reset",
            "reason": "The robot and room returned to their default positions.",
        }
        with patch("backend.main.DuckminiWebController") as controller_factory:
            controller_factory.return_value.reset_room.return_value = (
                decision,
                b"jpeg-frame",
            )
            with TestClient(app) as client:
                response = client.post(
                    "/api/room/reset",
                    headers={
                        "Authorization": "Bearer local-dev-token",
                        "Origin": "https://duckmini.vercel.app",
                    },
                )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["decision"], decision)
        self.assertEqual(response.json()["image"], "anBlZy1mcmFtZQ==")

    def test_backend_does_not_load_optional_camera_or_gemini_modules(self):
        self.assertNotIn("duckmini.vision.camera", sys.modules)
        self.assertNotIn("duckmini.vision.gemini_vision", sys.modules)
        self.assertNotIn("duckmini.simulation.train", sys.modules)

    def test_local_api_token_and_cors_origins_have_defaults(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(_configured_api_token(), "local-dev-token")
            self.assertEqual(
                _configured_origins(),
                {
                    "https://duckmini.vercel.app",
                    "http://127.0.0.1:5173",
                    "http://localhost:5173",
                },
            )

    def test_render_requires_an_explicit_api_token(self):
        with patch.dict(os.environ, {"RENDER": "true"}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "DUCKMINI_API_TOKEN"):
                _configured_api_token()

    def test_render_requires_allowed_frontend_origins(self):
        with patch.dict(os.environ, {"RENDER": "true"}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "CORS_ALLOW_ORIGINS"):
                _configured_origins()

    def test_vercel_origin_is_allowed_even_when_render_variable_has_localhost(self):
        with patch.dict(
            os.environ,
            {"RENDER": "true", "CORS_ALLOW_ORIGINS": "http://localhost:5173"},
            clear=True,
        ):
            self.assertIn("https://duckmini.vercel.app", _configured_origins())


if __name__ == "__main__":
    unittest.main()
