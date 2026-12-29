"""Check optional detector downloads without network access or real weights."""

import hashlib
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from fastapi import HTTPException

from detection import LEGACY_MODELS, catalog, required_files, weights


class DetectionWeights(unittest.TestCase):
    """Checks weight metadata, transfer integrity and resume behavior."""

    def test_legacy_text_models_use_mobileclip_from_models(self):
        models = Path(__file__).resolve().parents[1] / "models"
        for model in LEGACY_MODELS:
            self.assertEqual(
                required_files(model)["text"],
                [models / f"{model}-seg.pt", models / "mobileclip_blt.pt"],
            )

    @patch("detection.weights.subprocess.run")
    def test_catalog_never_downloads_and_covers_all_checkpoints(self, run):
        files = set()
        for item in catalog():
            if item["id"] in LEGACY_MODELS:
                continue
            modes = required_files(item["id"])
            for mode, paths in modes.items():
                names = {
                    p.name for p in paths if p.suffix in (".pt", ".pth", ".ts")
                }
                files.update(names)
                if mode == "ref":
                    expected = {"wedetect_base_uni.pth"}
                    self.assertEqual(
                        {p.name for p in paths if p.parent.name == "ref-2b"},
                        set(weights.REF_FILES),
                    )
                elif item["language"] == "en":
                    name = item["id"] + (
                        "-seg-pf.pt" if mode == "free" else "-seg.pt"
                    )
                    expected = (
                        {name, "mobileclip2_b.ts"} if mode == "text" else {name}
                    )
                else:
                    expected = {
                        item["id"].replace("-", "_")
                        + ("_uni.pth" if mode == "free" else ".pth")
                    }
                self.assertEqual(names, expected)
        self.assertEqual(files, set(weights.FILES))
        run.assert_not_called()

    @patch("detection.weights.download_verified")
    def test_ref_downloads_only_from_pinned_repository(self, download):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / "ref-2b" / name for name in weights.REF_FILES]
            self.assertEqual(
                weights.missing_bytes(paths),
                sum(size for size, _ in weights.REF_FILES.values()),
            )
            weights.ensure(paths)
            self.assertEqual(download.call_count, len(paths))
            for path in paths:
                download.assert_any_call(
                    path,
                    weights.REF_URL + path.name,
                    *weights.REF_FILES[path.name],
                )

    def test_partial_download_is_verified_before_reuse(self):
        name = "yoloe-26n-seg.pt"
        data = b"checkpoint"
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(
                weights.FILES,
                {name: (len(data), hashlib.sha256(data).hexdigest())},
            ),
        ):
            path = Path(tmp) / name
            part = Path(tmp) / (name + ".part")

            def finish(command, check):
                self.assertIn("-C", command)
                self.assertEqual(command[-1], weights.ULTRALYTICS + name)
                self.assertFalse(path.exists())
                if not part.exists():
                    part.write_bytes(b"check")
                    raise subprocess.CalledProcessError(18, command)
                self.assertEqual(weights.progress()["received"], 5)
                with part.open("ab") as f:
                    f.write(b"point")

            with patch(
                "detection.weights.subprocess.run", side_effect=finish
            ) as run:
                weights.ensure([path])
                self.assertEqual(run.call_count, 2)
                run.reset_mock()
                weights.ensure([path])
                run.assert_not_called()
            self.assertIsNone(weights.progress())
            self.assertEqual(path.read_bytes(), data)
            self.assertFalse(part.exists())

    def test_missing_runtime_and_invalid_digest_do_not_publish_a_weight(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("detection.weights.subprocess.run") as run,
        ):
            path = Path(tmp) / "wedetect_tiny.pth"
            part = path.with_suffix(".pth.part")
            with self.assertRaises(HTTPException) as error:
                weights.ensure([path, Path(tmp) / "config.json"])
            self.assertEqual(error.exception.status_code, 503)
            run.assert_not_called()
            run.side_effect = lambda *args, **kwargs: part.write_bytes(b"bad")
            with patch.dict(
                weights.FILES,
                {path.name: (3, hashlib.sha256(b"abc").hexdigest())},
            ):
                with self.assertRaises(HTTPException) as error:
                    weights.ensure([path])
            self.assertEqual(error.exception.status_code, 502)
            self.assertFalse(path.exists() or part.exists())
            self.assertIsNone(weights.progress())
