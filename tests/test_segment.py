"""Check image prompts, worker selection and mask encoding."""

import base64
import io
import json
import sys
import threading
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from fastapi import HTTPException

import segmentation as segment


class SegmentTests(unittest.TestCase):
    """Checks prompt validation and reuse of isolated image workers."""

    def test_sam3_auto_needs_no_text_and_keeps_text_mode_validation(self):
        image = Image.new("RGB", (80, 60))
        router = segment.create_router(threading.Lock(), lambda _: image)
        predict = next(
            r.endpoint for r in router.routes if r.path == "/api/segment"
        )
        with patch.object(segment, "predict_sam3") as worker:
            predict(None, "auto", "{}", "sam3", "")
            worker.assert_called_once_with(
                image, "auto", "", None, segment.AutoSettings()
            )
            predict(None, "text", "{}", "sam3", " truck ")
            worker.assert_called_with(
                image, "text", "truck", None, segment.AutoSettings(), 0.5
            )
            for mode in ["text", "prompt", "video"]:
                with self.assertRaises(HTTPException):
                    predict(None, mode, "{}", "sam3", "")
            self.assertEqual(worker.call_count, 2)

    def test_sam3_score_threshold_by_mode(self):
        image = Image.new("RGB", (80, 60))
        router = segment.create_router(threading.Lock(), lambda _: image)
        predict = next(
            r.endpoint for r in router.routes if r.path == "/api/segment"
        )
        with patch.object(segment, "predict_sam3", return_value={}) as worker:
            for mode, value in [
                ("text", 0),
                ("exemplar", 0.34),
                ("prompt", 0.73),
            ]:
                result = predict(
                    None,
                    mode,
                    '{"box":[0,5,60,50]}',
                    "sam3",
                    "person",
                    score_threshold=value,
                )
                self.assertEqual(worker.call_args.args[-1], value)
                self.assertEqual(result["score_threshold"], value)
            for model, mode in [("sam3", "auto"), ("sam2.1-tiny", "prompt")]:
                with self.assertRaises(HTTPException):
                    predict(None, mode, "{}", model, score_threshold=0.5)

    @patch.object(segment, "_prepare")
    def test_auto_settings(self, _prepare):
        image = Image.new("RGB", (80, 60))
        router = segment.create_router(threading.Lock(), lambda _: image)
        predict = next(
            r.endpoint for r in router.routes if r.path == "/api/segment"
        )
        for model in ("sam-vit-b", "sam2.1-tiny", "sam3"):
            target = "predict_sam3" if model == "sam3" else "predict"
            with patch.object(segment, target, return_value={}) as worker:
                result = predict(
                    None, "auto", "{}", model, "", "", 0.85, 12, 0.76
                )
                self.assertEqual(
                    worker.call_args.args[-1],
                    segment.AutoSettings(0.85, 12, 0.76),
                )
                self.assertEqual(result["stability_threshold"], 0.85)
                self.assertEqual(result["points_per_side"], 12)
                self.assertEqual(result["pred_iou_threshold"], 0.76)

    @patch.object(segment, "predict_sam3")
    def test_sam3_spatial_and_exemplar(self, worker):
        image = Image.new("RGB", (80, 60))
        router = segment.create_router(threading.Lock(), lambda _: image)
        predict = next(
            r.endpoint for r in router.routes if r.path == "/api/segment"
        )
        box = [0, 5, 60, 50]
        points = [[20, 20], [5, 8]]
        both = json.dumps(dict(box=box, points=points, labels=[1, 0]))
        predict(None, "prompt", both, "sam3", "ignored")
        worker.assert_called_with(
            image,
            "prompt",
            "",
            (points, [1, 0], box),
            segment.AutoSettings(),
            0.5,
        )
        self.assertEqual(
            segment.sam3_prompts(worker.call_args.args[3]),
            dict(points=[points], labels=[[1, 0]], bboxes=[box]),
        )
        predict(None, "exemplar", json.dumps(dict(box=box)), "sam3", "")
        self.assertEqual(
            segment.sam3_prompts(worker.call_args.args[3]), dict(bboxes=[box])
        )
        for bad in ("{}", both, '{"box":[0,0,100,100]}'):
            with self.assertRaises(HTTPException) as error:
                predict(None, "exemplar", bad, "sam3", "")
            self.assertEqual(error.exception.status_code, 400)
        self.assertEqual(worker.call_count, 2)

    @patch.object(segment, "_prepare")
    def test_prompt_iou_threshold(self, _prepare):
        image = Image.new("RGB", (80, 60))
        router = segment.create_router(threading.Lock(), lambda _: image)
        endpoint = next(
            r.endpoint for r in router.routes if r.path == "/api/segment"
        )
        for model in ("sam-vit-b", "sam2.1-tiny"):
            for value in (None, 0.67):
                with patch.object(
                    segment, "predict", return_value={}
                ) as worker:
                    result = endpoint(
                        None,
                        "prompt",
                        '{"box":[1,2,40,45]}',
                        model,
                        pred_iou_threshold=value,
                    )
                    self.assertEqual(
                        worker.call_args.args[-1].pred_iou_threshold, value or 0
                    )
                    self.assertEqual(result["pred_iou_threshold"], value or 0)

    @patch.object(segment, "ProcessPoolExecutor")
    def test_sam2_reuses_worker_and_releases_on_switch(self, pool):
        image = Image.new("RGB", (80, 60))
        worker = pool.return_value
        worker.submit.return_value.result.return_value = {"masks": []}
        original = sys.path.copy()
        self.addCleanup(segment._stop_sam2)
        for mode in ("prompt", "auto"):
            segment.predict(image, mode, ([], [], None), "sam2.1-tiny")
            worker.submit.assert_called_with(
                segment._predict_local,
                image,
                mode,
                ([], [], None),
                "sam2.1-tiny",
                segment.AutoSettings(
                    pred_iou_threshold=0.8 if mode == "auto" else 0
                ),
            )
        pool.assert_called_once()
        self.assertEqual(
            pool.call_args.kwargs["mp_context"].get_start_method(), "spawn"
        )
        self.assertEqual(sys.path, original)
        self.assertEqual(segment._active_model, "sam2.1-tiny")
        with patch.object(segment, "_predict_local"):
            segment.predict(image, "auto", ([], [], None))
        worker.shutdown.assert_called_once()
        self.assertIsNone(segment._sam2_worker)
        self.assertIsNone(segment._active_model)

    @patch.object(segment, "ProcessPoolExecutor")
    def test_sam2_crash_allows_retry(self, pool):
        self.addCleanup(segment._stop_sam2)
        worker = pool.return_value
        worker.submit.return_value.result.side_effect = [
            segment.BrokenProcessPool(),
            {"masks": []},
        ]
        args = (
            Image.new("RGB", (80, 60)),
            "auto",
            ([], [], None),
            "sam2.1-tiny",
        )
        with self.assertRaises(HTTPException) as error:
            segment.predict(*args)
        self.assertEqual(error.exception.status_code, 500)
        self.assertIsNone(segment._sam2_worker)
        self.assertEqual(segment.predict(*args)["masks"], [])
        self.assertEqual(pool.call_count, 2)

    def test_point_and_box(self):
        self.assertEqual(
            segment.parse_prompts(
                '{"points":[[20,30]],"labels":[1],"box":[0,0,80,90]}',
                (100, 100),
                "prompt",
            ),
            ([[20, 30]], [1], [0, 0, 80, 90]),
        )

    def test_invalid_geometry(self):
        for value in [
            {},
            {"points": [[100, 20]], "labels": [1]},
            {"points": [[20, 20]], "labels": [2]},
            {"points": [[20, 20]], "labels": []},
            {"box": [50, 0, 20, 10]},
            {"points": [[float("nan"), 10]], "labels": [1]},
            [],
        ]:
            with self.subTest(value=value), self.assertRaises(HTTPException):
                segment.parse_prompts(json.dumps(value), (100, 100), "prompt")

    def test_auto_accepts_no_prompts(self):
        self.assertEqual(
            segment.parse_prompts("{}", (100, 100), "auto"), ([], [], None)
        )

    def test_mask_png_and_geometry(self):
        mask = np.zeros((20, 30), dtype=bool)
        mask[3:10, 5:15] = True
        record = segment.encode_mask(mask, 0.91, 1)
        self.assertEqual(record["box"], [5, 3, 15, 10])
        self.assertEqual(record["area"], 70)
        png = Image.open(io.BytesIO(base64.b64decode(record["png"])))
        self.assertEqual(png.size, (30, 20))
        self.assertEqual(png.getpixel((6, 4)), 255)
        self.assertIsNone(segment.encode_mask(np.zeros_like(mask), 0.1, 2))


if __name__ == "__main__":
    unittest.main()
