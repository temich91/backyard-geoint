import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from src.web.config import load_config


class WebConfigTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.config_path = self.root / "web.yaml"
        self.settings = {
            "index_dir": "artifacts/index",
            "checkpoint_path": str(self.root / "model.pt"),
            "photo_dir": "data/photos with spaces",
            "page_path": "site/index.html",
        }
        env = patch.dict(os.environ, {"GEOINT_CONFIG": str(self.config_path)}, clear=True)
        env.start()
        self.addCleanup(env.stop)

    def write_config(self):
        self.config_path.write_text(yaml.safe_dump(self.settings), encoding="utf-8")

    def test_paths_from_yaml(self):
        self.write_config()
        config = load_config()
        self.assertEqual(config.index_dir, self.root / "artifacts/index")
        self.assertEqual(config.checkpoint_path, self.root / "model.pt")
        self.assertEqual(config.photo_dir, self.root / "data/photos with spaces")
        self.assertEqual(config.page_path, self.root / "site/index.html")
        self.assertIsNone(config.geocoder_url)

    def test_geocoder_url(self):
        self.settings["geocoder_url"] = "https://example.com/reverse"
        self.write_config()
        self.assertEqual(load_config().geocoder_url, "https://example.com/reverse")
        self.settings["geocoder_url"] = "not-a-url"
        self.write_config()
        with self.assertRaisesRegex(ValueError, "geocoder_url"):
            load_config()

    def test_environment_overrides_yaml(self):
        self.write_config()
        with patch.dict(os.environ, {"GEOINT_PHOTO_DIR": "other/photos"}):
            self.assertEqual(load_config().photo_dir, Path("other/photos").resolve())

    def test_missing_path(self):
        del self.settings["checkpoint_path"]
        self.write_config()
        with self.assertRaisesRegex(ValueError, "checkpoint_path"):
            load_config()
