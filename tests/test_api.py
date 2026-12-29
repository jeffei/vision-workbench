"""Integration checks against the running local server (start.command)."""

import json
from pathlib import Path
import unittest

import requests

ROOT = Path(__file__).resolve().parents[1]
URL = "http://127.0.0.1:8765"


class DetectionAPI(unittest.TestCase):
    """Exercises local detection endpoints using the bundled examples."""

    def request(self, **data):
        with (ROOT / "web/assets/street.jpg").open("rb") as image:
            return requests.post(
                URL + "/api/detect",
                files={"file": image},
                data=data,
                timeout=120,
            )

    def test_invalid_image(self):
        response = requests.post(
            URL + "/api/detect", files={"file": ("bad.jpg", b"not an image")}
        )
        self.assertEqual(response.status_code, 400)

    def test_empty_classes(self):
        self.assertEqual(self.request(classes=", ,").status_code, 400)

    def test_invalid_threshold(self):
        self.assertEqual(self.request(confidence="1.5").status_code, 400)

    def test_detector_catalog(self):
        items = requests.get(URL + "/api/health", timeout=10).json()["models"]
        catalog = {item["id"]: item for item in items}
        self.assertEqual(
            [
                catalog[k]["label"]
                for k in (
                    "yoloe-v8s",
                    "yoloe-11s",
                    "yoloe-26s",
                    "wedetect-base",
                )
            ],
            ["YOLOE-v8-S", "YOLOE-11-S", "YOLOE-26-S", "WeDetect-Base"],
        )
        self.assertEqual(
            {m["id"] for m in items if m["relate"]},
            set(catalog) - {"wedetect-tiny", "wedetect-ref-2b"},
        )
        self.assertTrue(
            all(m["relate"] == ("free" in m["modes"]) for m in items)
        )
        for size in "nsmlx":
            item = catalog["yoloe-26" + size]
            self.assertEqual(item["label"], "YOLOE-26-" + size.upper())
            self.assertEqual(set(item["modes"]), {"text", "free", "visual"})
            self.assertEqual(set(item["download_bytes"]), set(item["modes"]))
        for size in ("tiny", "base", "large"):
            item = catalog["wedetect-" + size]
            self.assertEqual(item["label"], "WeDetect-" + size.title())
            self.assertEqual(item["language"], "zh")
            self.assertEqual(
                set(item["modes"]),
                {"text"} if size == "tiny" else {"text", "free"},
            )
        self.assertEqual(
            self.request(
                model_id="wedetect-tiny", prompt_mode="free"
            ).status_code,
            400,
        )
        self.assertEqual(
            self.request(
                model_id="wedetect-large", prompt_mode="visual"
            ).status_code,
            400,
        )
        self.assertEqual(
            self.request(
                model_id="wedetect-base", prompt_mode="visual"
            ).status_code,
            400,
        )
        self.assertEqual(self.request(model_id="unknown").status_code, 400)

    def test_ref_requires_one_description(self):
        models = requests.get(URL + "/api/health", timeout=10).json()["models"]
        model = "wedetect-ref-2b"
        self.assertEqual(
            [m["id"] for m in models if "ref" in m["modes"]], [model]
        )
        item = next(m for m in models if m["id"] == model)
        self.assertEqual(item["label"], "WeDetect-Ref-2B")
        self.assertEqual(item["modes"], ["ref"])
        for query in ("", "   ", "a" * 257, "<object>", "<|image_pad|>"):
            self.assertEqual(
                self.request(
                    model_id=model, prompt_mode="ref", query=query
                ).status_code,
                400,
            )
        self.assertEqual(
            self.request(model_id=model, prompt_mode="text").status_code, 400
        )

    def test_ref_localizes_one_expression_including_commas(self):
        models = requests.get(URL + "/api/health", timeout=10).json()["models"]
        if (
            "ref"
            not in next(m for m in models if m["id"] == "wedetect-ref-2b")[
                "ready_modes"
            ]
        ):
            self.skipTest("Optional WeDetect-Ref-2B not cached locally")
        query = "公交车前，穿黑色外套、戴墨镜的男人"
        response = self.request(
            model_id="wedetect-ref-2b", prompt_mode="ref", query=query
        )
        self.assertEqual(response.status_code, 200, response.text[:300])
        data = response.json()
        self.assertEqual(
            (data["model"], data["prompt_mode"], data["classes"]),
            ("WeDetect-Ref-2B", "ref", [query]),
        )
        best = data["detections"][0]
        self.assertEqual((best["label"], best["class_id"]), (query, 0))
        x1, y1, x2, y2 = best["box"]
        self.assertTrue(
            190 < x1 < 265 < x2 < 380 and 350 < y1 < 475 < 800 < y2 <= 1080
        )

    def test_new_detectors(self):
        items = requests.get(URL + "/api/health", timeout=10).json()["models"]
        ready = {m["id"]: m["ready_modes"] for m in items}
        cases = [
            ("yoloe-26s", "text", "person,bus", "bus"),
            ("yoloe-26s", "free", "", "bus"),
            ("yoloe-26s", "visual", "", "object0"),
            ("wedetect-base", "free", "", "公交车"),
            ("wedetect-base", "text", "人，公共汽车,人", "公共汽车"),
        ]
        shape = {
            "kind": "shape",
            "regions": [
                [
                    [245, 410],
                    [305, 410],
                    [337, 565],
                    [312, 850],
                    [252, 850],
                    [228, 550],
                ]
            ],
        }
        for model, mode, text, expected in cases:
            with self.subTest(model=model, mode=mode):
                if mode not in ready[model]:
                    self.skipTest("Optional checkpoint not cached locally")
                response = self.request(
                    model_id=model,
                    prompt_mode=mode,
                    classes=text,
                    visual=json.dumps(shape),
                    confidence="0.25",
                )
                self.assertEqual(response.status_code, 200, response.text[:300])
                data = response.json()
                self.assertEqual(
                    (data["model_id"], data["prompt_mode"]), (model, mode)
                )
                if mode == "text":
                    self.assertEqual(
                        data["classes"],
                        (
                            ["人", "公共汽车"]
                            if model == "wedetect-base"
                            else ["person", "bus"]
                        ),
                    )
                self.assertIn(
                    expected, [item["label"] for item in data["detections"]]
                )
                for item in data["detections"]:
                    self.assertEqual(
                        data["classes"][item["class_id"]], item["label"]
                    )
                    self.assertGreaterEqual(item["confidence"], 0.25)
                    left, top, right, bottom = item["box"]
                    self.assertTrue(0 <= left < right <= data["width"])
                    self.assertTrue(0 <= top < bottom <= data["height"])

    def test_real_detection_and_threshold(self):
        low = self.request(classes="person,bus", confidence="0.25")
        self.assertEqual(low.status_code, 200, low.text)
        result = low.json()
        self.assertEqual((result["width"], result["height"]), (810, 1080))
        self.assertGreater(len(result["detections"]), 0)
        for d in result["detections"]:
            self.assertIn(d["label"], ["person", "bus"])
            self.assertGreaterEqual(d["confidence"], 0.25)
            x1, y1, x2, y2 = d["box"]
            self.assertTrue(0 <= x1 < x2 <= 810)
            self.assertTrue(0 <= y1 < y2 <= 1080)
        default = self.request(classes="person,bus")
        self.assertEqual(default.status_code, 200, default.text)
        self.assertEqual(default.json()["threshold"], 0.60)
        self.assertEqual(
            default.json()["detections"],
            [d for d in result["detections"] if d["confidence"] >= 0.60],
        )
        high = self.request(classes="person,bus", confidence="0.95")
        self.assertEqual(high.status_code, 200, high.text)
        self.assertLessEqual(
            len(high.json()["detections"]), len(result["detections"])
        )

    def test_switch_vocabulary_after_prediction(self):
        for classes in ("person,bus", "car,bicycle,person", "person,bus"):
            response = self.request(classes=classes, confidence="0.25")
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()["classes"], classes.split(","))
            self.assertTrue(
                all(
                    d["label"] in classes.split(",")
                    for d in response.json()["detections"]
                )
            )

    def test_visual_requires_geometry_not_text(self):
        self.assertEqual(
            self.request(prompt_mode="visual", classes="").status_code, 400
        )
        bad = {"kind": "box", "regions": [[0, 0, 900, 100]]}
        self.assertEqual(
            self.request(
                prompt_mode="visual", visual=json.dumps(bad)
            ).status_code,
            400,
        )

    def test_shape_remains_a_mask(self):
        from server import visual_prompts

        prompts = visual_prompts(
            json.dumps(
                {"kind": "shape", "regions": [[[10, 10], [90, 10], [10, 90]]]}
            ),
            (100, 100),
        )
        self.assertNotIn("bboxes", prompts)
        self.assertEqual(prompts["masks"][0, 20, 20], 1)
        self.assertEqual(prompts["masks"][0, 80, 80], 0)

    def test_visual_box_and_shape(self):
        for geometry in (
            {"kind": "box", "regions": [[225, 407, 340, 856]]},
            {
                "kind": "shape",
                "regions": [
                    [
                        [245, 410],
                        [305, 410],
                        [337, 565],
                        [312, 850],
                        [252, 850],
                        [228, 550],
                    ]
                ],
            },
        ):
            response = self.request(
                prompt_mode="visual", classes="", visual=json.dumps(geometry)
            )
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()["prompt_mode"], "visual")
            self.assertGreater(len(response.json()["detections"]), 0)
            self.assertTrue(
                all(
                    d["label"] == "object0"
                    for d in response.json()["detections"]
                )
            )

    def test_visual_cross_image(self):
        with (
            (ROOT / "web/assets/street.jpg").open("rb") as ref,
            (ROOT / "web/assets/sports.jpg").open("rb") as target,
        ):
            response = requests.post(
                URL + "/api/detect",
                files={"file": target, "reference": ref},
                data={
                    "prompt_mode": "visual",
                    "classes": "",
                    "confidence": "0.1",
                    "visual": json.dumps(
                        {"kind": "box", "regions": [[225, 407, 340, 856]]}
                    ),
                },
                timeout=120,
            )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["visual_usage"], "cross-image")
        self.assertEqual(response.json()["width"], 1280)
        self.assertGreater(len(response.json()["detections"]), 0)

    def test_z_prompt_free_then_text(self):
        response = self.request(prompt_mode="free", classes="")
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual(data["model"], "YOLOE-v8-S-PF")
        self.assertEqual(len(data["classes"]), 4585)
        self.assertGreater(len(data["detections"]), 0)
        self.assertTrue(
            all(d["label"] in data["classes"] for d in data["detections"])
        )
        self.assertEqual(self.request(classes="person,bus").status_code, 200)


if __name__ == "__main__":
    unittest.main()
