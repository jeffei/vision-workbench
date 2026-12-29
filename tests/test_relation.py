"""Offline bundle checks and local server relationship inference."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import requests

import relation

ROOT = Path(__file__).resolve().parents[1]
URL = "http://127.0.0.1:8765/api/relate"
DEMO_ACTIONS = [
    "feeding",
    "leading",
    "pushing",
    "climbing",
    "cutting",
    "petting",
]


class RelationBundle(unittest.TestCase):
    """Verifies local bundle preparation without running the server."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.weights = root / "models/relsgg"
        self.dist = root / "vendor/relate-anything/deploy/dist"
        paths = patch.multiple(relation, ROOT=root, DIST=self.dist, progress="")
        paths.start()
        self.addCleanup(paths.stop)

    def seed_metadata(self, model):
        source = self.dist / model
        source.mkdir(parents=True)
        (source / "relateanything.json").write_text("{}")
        (source / "predicate_bank.npz").write_bytes(b"bank")
        return source

    @patch("relation.subprocess.run")
    def test_download_only_missing_files_under_models(self, run):
        run.side_effect = lambda command, check: Path(command[-1]).write_bytes(
            b"download"
        )
        for item in relation.catalog():
            model = item["id"]
            if item["backend"] == "PyTorch":
                self.assertEqual(
                    relation.checkpoint(model), self.weights / (model + ".pth")
                )
                continue
            with self.subTest(model=model):
                source = self.seed_metadata(model)
                expected = self.weights / model
                bundle = relation.ensure_bundle(model)
                self.assertEqual(bundle, expected)
                run.assert_called_once()
                self.assertEqual(
                    Path(run.call_args.args[0][-1]),
                    expected / "relateanything.onnx.part",
                )
                self.assertEqual(
                    (bundle / "relateanything.json").read_text(), "{}"
                )
                self.assertEqual(
                    (bundle / "predicate_bank.npz").read_bytes(), b"bank"
                )
                self.assertEqual(
                    relation.checkpoint(model).read_bytes(), b"download"
                )
                self.assertFalse((source / "relateanything.onnx").exists())
                (bundle / "predicate_bank.npz").unlink()
                relation.ensure_bundle(model)
                self.assertEqual(
                    (bundle / "predicate_bank.npz").read_bytes(), b"bank"
                )
                run.assert_called_once()
                run.reset_mock()

    @patch("relation.subprocess.run")
    def test_move_legacy_onnx_without_download_or_changes_to_upstream_metadata(
        self, run
    ):
        model = relation.DEFAULT_RELATION_MODEL
        source = self.seed_metadata(model)
        (source / "relateanything.onnx").write_bytes(b"legacy")
        bundle = relation.ensure_bundle(model)
        self.assertEqual(bundle, self.weights / model)
        self.assertEqual(
            (bundle / "relateanything.onnx").read_bytes(), b"legacy"
        )
        self.assertFalse((source / "relateanything.onnx").exists())
        self.assertEqual((source / "relateanything.json").read_text(), "{}")
        self.assertEqual((source / "predicate_bank.npz").read_bytes(), b"bank")
        self.assertTrue(
            next(m["installed"] for m in relation.catalog() if m["id"] == model)
        )
        relation.ensure_bundle(model)
        run.assert_not_called()


class RelationAPI(unittest.TestCase):
    """Checks relation results returned by the running workbench."""

    def request(self, image="horse", **data):
        with (ROOT / "web/assets" / f"relate-{image}.jpg").open("rb") as f:
            return requests.post(URL, files={"file": f}, data=data, timeout=240)

    def test_reject_invalid_configuration(self):
        for data in (
            {"relation_model_id": "../unknown"},
            {"model_id": "unknown"},
            {"model_id": "wedetect-tiny"},
            {"threshold": "nan"},
            {"threshold": "1.1"},
        ):
            self.assertEqual(self.request(**data).status_code, 400)

    def test_catalog_exposes_availability(self):
        data = requests.get(URL + "/models").json()
        self.assertEqual(len(data["models"]), 7)
        self.assertTrue(all(m["supported"] for m in data["models"]))
        self.assertEqual(
            {m["id"] for m in data["models"] if m["backend"] == "PyTorch"},
            {"relsgg-vits16", "relsgg-vitb16"},
        )
        self.assertEqual(sum(m["backend"] == "ONNX" for m in data["models"]), 5)
        self.assertTrue(
            all(
                m["url"].startswith("https://huggingface.co/maelic/")
                for m in data["models"]
            )
        )

    def test_reject_bad_image(self):
        response = requests.post(URL, files={"file": ("bad.jpg", b"invalid")})
        self.assertEqual(response.status_code, 400)

    def test_only_image_required_official_samples(self):
        for image, expected in [
            ("horse", "riding"),
            ("bicycle", "riding"),
            ("tennis", "holding"),
            ("chef", "wearing"),
            ("farmer", "wearing"),
            ("pigeons", "feeding"),
            ("playground", "wearing"),
        ]:
            response = self.request(image)
            self.assertEqual(response.status_code, 200, response.text)
            data = response.json()
            self.assertEqual(data["prompt_mode"], "free")
            self.assertEqual(data["relation_model"], "relsgg-vits16plus")
            self.assertIn(expected, [r["predicate"] for r in data["relations"]])
            self.assertEqual(len(data["predicates"]), 35 + len(DEMO_ACTIONS))
            for r in data["relations"]:
                self.assertTrue(0 <= r["subject"] < len(data["detections"]))
                self.assertTrue(0 <= r["object"] < len(data["detections"]))
                self.assertNotEqual(r["subject"], r["object"])
                self.assertGreaterEqual(r["score"], 0.56)
                self.assertIn(r["predicate"], data["predicates"])

    def test_new_prompt_free_detectors(self):
        catalog = requests.get(
            URL.removesuffix("/relate") + "/health", timeout=10
        ).json()["models"]
        cached = {m["id"] for m in catalog if m["pf_installed"]}
        for detector, label in [
            ("yoloe-26s", "YOLOE-26-S-PF"),
            ("wedetect-base", "WeDetect-Base-Uni"),
        ]:
            with self.subTest(detector=detector):
                if detector not in cached:
                    self.skipTest("Optional detector not cached locally")
                response = self.request("chef", model_id=detector)
                self.assertEqual(response.status_code, 200, response.text[:250])
                data = response.json()
                self.assertEqual(
                    (data["model_id"], data["model"], data["prompt_mode"]),
                    (detector, label, "free"),
                )
                self.assertIn(
                    "wearing", [r["predicate"] for r in data["relations"]]
                )
                for obj in data["detections"]:
                    self.assertEqual(
                        data["classes"][obj["class_id"]], obj["label"]
                    )

    def test_switch_relation_and_detector_models(self):
        for model, detector in [
            ("relsgg-convnext-tiny", "yoloe-11s"),
            ("relsgg-vits16plus", "yoloe-v8s"),
        ]:
            response = self.request(relation_model_id=model, model_id=detector)
            self.assertEqual(response.status_code, 200, response.text)
            data = response.json()
            self.assertEqual(data["relation_model"], model)
            self.assertEqual(data["relation_backend"], "ONNX / CPU")
            self.assertEqual(data["model_id"], detector)
            meta = json.loads(
                (
                    ROOT
                    / "vendor/relate-anything/deploy/dist"
                    / model
                    / "relateanything.json"
                ).read_text()
            )
            self.assertEqual(data["calibration"], meta["calibration"])
            self.assertGreater(len(data["relations"]), 0)

    def test_pytorch_checkpoints_and_switch_back_to_onnx(self):
        for model in ("relsgg-vits16", "relsgg-vitb16", "relsgg-vits16plus"):
            with self.subTest(model=model):
                torch_model = model != "relsgg-vits16plus"
                if (
                    torch_model
                    and not (
                        ROOT / "models/relsgg" / (model + ".pth")
                    ).is_file()
                ):
                    self.skipTest(
                        "Optional PyTorch checkpoint not cached locally"
                    )
                response = self.request(relation_model_id=model)
                self.assertEqual(response.status_code, 200, response.text[:250])
                data = response.json()
                self.assertEqual(data["relation_model"], model)
                self.assertEqual(
                    data["relation_backend"],
                    "PyTorch / CPU" if torch_model else "ONNX / CPU",
                )
                meta = json.loads(
                    (
                        ROOT
                        / "vendor/relate-anything/deploy/dist"
                        / model
                        / "relateanything.json"
                    ).read_text()
                )
                self.assertEqual(data["calibration"], meta["calibration"])
                self.assertEqual(
                    data["predicates"], meta["predicates"] + DEMO_ACTIONS
                )
                self.assertIn(
                    "riding", [r["predicate"] for r in data["relations"]]
                )
                self.assertEqual(
                    data["relations"],
                    [
                        r
                        for r in data["relation_candidates"]
                        if r["score"] >= 0.56
                    ][:24],
                )

    def test_cached_candidates_support_lowering_and_raising_threshold(self):
        high = self.request(threshold="0.95")
        self.assertEqual(high.status_code, 200, high.text)
        data = high.json()
        self.assertEqual(data["relations"], [])
        candidates = data["relation_candidates"]
        self.assertGreater(len(candidates), 24)
        self.assertEqual(len({r["id"] for r in candidates}), len(candidates))
        low = self.request(threshold="0.56")
        self.assertEqual(low.status_code, 200, low.text)
        filtered = [r for r in candidates if r["score"] >= 0.56][
            : data["relation_limit"]
        ]
        actual = low.json()["relations"]
        self.assertEqual(
            [(r["subject"], r["predicate"], r["object"]) for r in filtered],
            [(r["subject"], r["predicate"], r["object"]) for r in actual],
        )
        for cached, fresh in zip(filtered, actual):
            self.assertAlmostEqual(cached["score"], fresh["score"], delta=1e-4)
        self.assertGreater(len(filtered), 0)


if __name__ == "__main__":
    unittest.main()
