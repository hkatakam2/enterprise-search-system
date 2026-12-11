"""Unit tests for configuration precedence and environment overrides."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from dotenv import load_dotenv

from enterprise_search.config import Settings


class ConfigPrecedenceTest(unittest.TestCase):
    """Verify explicit environment variables take precedence over .env (Docker Compose parity)."""

    def test_explicit_env_overrides_dotenv(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            env_path = Path(tmpdir) / ".env"
            env_path.write_text(
                "GEMINI_API_KEY=dotenv-key\n"
                "QDRANT_URL=http://localhost:6333\n"
                "PHOENIX_COLLECTOR_ENDPOINT=http://localhost:6006/v1/traces\n",
                encoding="utf-8",
            )
            with patch.dict(
                os.environ,
                {
                    "GEMINI_API_KEY": "env-key",
                    "QDRANT_URL": "http://qdrant:6333",
                    "PHOENIX_COLLECTOR_ENDPOINT": "http://phoenix:6006/v1/traces",
                    "PHOENIX_PROJECT_NAME": "enterprise-search-prod",
                },
                clear=True,
            ):
                load_dotenv(dotenv_path=env_path, override=False)
                settings = Settings(_env_file=env_path)
                self.assertEqual(settings.gemini_api_key, "env-key")
                self.assertEqual(settings.qdrant_url, "http://qdrant:6333")
                self.assertEqual(settings.phoenix_collector_endpoint, "http://phoenix:6006/v1/traces")
                self.assertEqual(settings.phoenix_project_name, "enterprise-search-prod")
