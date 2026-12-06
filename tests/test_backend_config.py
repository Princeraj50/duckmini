import os
import unittest
from unittest.mock import patch

from backend.main import _configured_api_token, _configured_origins


class BackendConfigTests(unittest.TestCase):
    def test_local_api_token_and_cors_origins_have_defaults(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(_configured_api_token(), "local-dev-token")
            self.assertEqual(
                _configured_origins(),
                {"http://127.0.0.1:5173", "http://localhost:5173"},
            )

    def test_render_requires_an_explicit_api_token(self):
        with patch.dict(os.environ, {"RENDER": "true"}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "DUCKMINI_API_TOKEN"):
                _configured_api_token()

    def test_render_requires_allowed_frontend_origins(self):
        with patch.dict(os.environ, {"RENDER": "true"}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "CORS_ALLOW_ORIGINS"):
                _configured_origins()


if __name__ == "__main__":
    unittest.main()
