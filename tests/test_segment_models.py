"""Check SAM selection and download safeguards offline."""

import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from fastapi import HTTPException
from PIL import Image

import segmentation as segment
from segmentation.sam_catalog import MODELS


class SegmentModels(unittest.TestCase):
    """Verifies download consent and selection with temporary files."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        for folder in (
            "vendor/segment-anything/segment_anything",
            "vendor/sam2-deps/hydra",
            "models",
        ):
            (root / folder).mkdir(parents=True)
        for spec in MODELS.values():
            if spec.sam2:
                config = root / "vendor/sam2/sam2" / spec.config
                config.parent.mkdir(parents=True, exist_ok=True)
                config.touch()
        runtime = patch("segmentation.sam_catalog.ROOT", root)
        runtime.start()
        self.addCleanup(runtime.stop)
        downloader = patch("detection.weights.download_verified")
        self.download = downloader.start()
        self.addCleanup(downloader.stop)
        image = Image.new("RGB", (32, 32))
        router = segment.create_router(threading.Lock(), lambda _: image)
        routes = {r.path: r.endpoint for r in router.routes}
        self.image = routes["/api/segment"]
        self.video = routes["/api/segment/video"]
        self.status = routes["/api/segment/status"]
        self.prompts = '{"points":[[5,5]],"labels":[1]}'

    def test_status_and_model_specific_confirmation(self):
        items = {m["id"]: m for m in self.status()["models"]}
        self.assertEqual(set(items), set(MODELS) | {"sam3"})
        large = {"sam-vit-l", "sam-vit-h", "sam2.1-large"}
        self.assertEqual(
            {k for k, m in items.items() if m.get("confirm_download")}, large
        )
        for key in large:
            for confirmation in ("", "sam2.1-small"):
                with self.assertRaises(HTTPException) as err:
                    self.image(None, "auto", "{}", key, "", confirmation)
                self.assertEqual(err.exception.status_code, 409)
        self.download.assert_not_called()

    @patch.object(segment, "predict")
    def test_download_progress_includes_resumed_bytes_only_while_active(
        self, _
    ):
        model = MODELS["sam-vit-l"]
        part = model.path.with_name(model.filename + ".part")
        part.write_bytes(b"partial")

        def transfer(*args):
            self.assertEqual(
                self.status()["download"],
                {"file": model.filename, "received": 7, "total": model.size},
            )

        self.download.side_effect = transfer
        self.assertIsNone(self.status()["download"])
        self.image(None, "auto", "{}", "sam-vit-l", "", "sam-vit-l")
        self.assertIsNone(self.status()["download"])

    @patch.object(segment, "predict")
    def test_each_image_uses_its_own_checkpoint(self, predict):
        for key, spec in MODELS.items():
            self.download.reset_mock()
            self.image(None, "auto", "{}", key, "", key if spec.confirm else "")
            self.download.assert_called_once()
            path, url, size, digest = self.download.call_args.args
            self.assertEqual(
                (path, size, digest), (spec.path, spec.size, spec.sha256)
            )
            self.assertTrue(url.startswith("https://dl.fbaipublicfiles.com/"))
            self.assertTrue(url.endswith("/" + spec.filename))
            self.assertEqual(predict.call_args.args[3], key)
            self.assertEqual(
                predict.call_args.args[4],
                segment.AutoSettings(
                    pred_iou_threshold=0.8 if spec.sam2 else 0.88
                ),
            )

    @patch.object(segment, "predict")
    def test_cache_and_incomplete_file(self, predict):
        model = MODELS["sam-vit-l"]
        model.path.write_bytes(b"incomplete")
        with self.assertRaises(HTTPException):
            self.image(None, "auto", "{}", "sam-vit-l", "", "")
        with patch.object(type(model), "installed", return_value=True):
            self.image(None, "auto", "{}", "sam-vit-l", "", "")
        self.download.assert_not_called()
        predict.assert_called_once()

    @patch.object(segment, "predict")
    def test_download_failure_releases_lock(self, predict):
        self.download.side_effect = HTTPException(503, "download failed")
        with self.assertRaises(HTTPException) as err:
            self.image(None, "auto", "{}", "sam2.1-small", "", "")
        self.assertEqual(err.exception.status_code, 503)
        predict.assert_not_called()
        self.assertEqual(self.status()["progress"], "")
        self.download.side_effect = None
        self.image(None, "auto", "{}", "sam2.1-small", "", "")
        predict.assert_called_once()

    @patch("segmentation.subprocess.run")
    def test_video_confirmation_validation_and_dispatch(self, run):
        def worker(*args, cwd, **kwargs):
            folder = Path(cwd)
            self.assertEqual(
                json.loads((folder / "request.json").read_text())["model"], key
            )
            (folder / "result.json").write_text("[[],[]]")

        run.side_effect = worker
        for key, prompts, code in [
            ("sam2.1-large", self.prompts, 409),
            ("sam2.1-small", "{}", 400),
            ("sam-vit-l", self.prompts, 400),
        ]:
            with self.assertRaises(HTTPException) as err:
                self.video([None, None], key, prompts, "", "locked", 0.5, "")
            self.assertEqual(err.exception.status_code, code)
        self.download.assert_not_called()
        run.assert_not_called()
        for key, model in MODELS.items():
            if model.sam2:
                self.video(
                    [None, None],
                    key,
                    self.prompts,
                    "",
                    "locked",
                    0.5,
                    key if model.confirm else "",
                )
                self.assertEqual(self.download.call_args.args[0], model.path)
        self.assertEqual(run.call_count, 4)
