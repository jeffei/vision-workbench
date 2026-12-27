from functools import partial
import json
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException
from PIL import Image

import segmentation as segment


class VideoTests(unittest.TestCase):
    def setUp(self):
        self.lock = threading.Lock()
        router = segment.create_router(self.lock, lambda frame: frame)
        endpoint = next(r.endpoint for r in router.routes if r.path == '/api/segment/video')
        self.track = partial(endpoint, strategy='locked', threshold=0.5)
        self.frame = Image.new('RGB', (64, 32))
        self.frames = [self.frame] * 2
        ready = patch.object(segment, 'sam3_ready', return_value=True)
        ready.start()
        self.addCleanup(ready.stop)

    def test_invalid_inputs_never_start_worker(self):
        for frames, model, text in [
            (self.frames, 'sam-vit-b', 'person'),
            ([self.frame], 'sam3', 'person'),
            ([self.frame] * 13, 'sam3', 'person'),
            (self.frames, 'sam3', '  '),
            ([self.frame, Image.new('RGB', (66, 32))], 'sam3', 'person'),
        ]:
            with self.subTest(model=model, count=len(frames)), self.assertRaises(HTTPException) as error:
                self.track(frames, model, '{}', text)
            self.assertEqual(error.exception.status_code, 400)
            self.assertFalse(self.lock.locked())

    def test_invalid_tracking_options(self):
        for options in [dict(strategy='other'), dict(threshold=0), dict(threshold=1), dict(threshold=float('nan'))]:
            with self.subTest(options=options), self.assertRaises(HTTPException) as error:
                self.track(self.frames, 'sam3', '{}', 'person', **options)
            self.assertEqual(error.exception.status_code, 400)

    def test_isolated_frames_and_stable_ids(self):
        def worker(*args, cwd, **kwargs):
            folder = Path(cwd)
            self.assertTrue(self.lock.locked())
            self.assertEqual(sorted(p.name for p in folder.glob('*.jpg')), ['00000.jpg', '00001.jpg'])
            request = json.loads((folder / 'request.json').read_text())
            self.assertEqual((request['text'], request['strategy'], request['threshold']), ('person', 'dynamic', 0.8))
            (folder / 'result.json').write_text('[[{"id":0}],[{"id":0}]]')

        with patch('segmentation.subprocess.run', side_effect=worker) as run:
            result = self.track(self.frames, 'sam3', '{}', ' person ', strategy='dynamic', threshold=0.8)
        self.assertEqual([f[0]['id'] for f in result['frames']], [0, 0])
        self.assertFalse(Path(run.call_args.kwargs['cwd']).exists())
        self.assertFalse(self.lock.locked())

    def test_busy_and_worker_failure(self):
        self.lock.acquire()
        with self.assertRaises(HTTPException) as error:
            self.track(self.frames, 'sam3', '{}', 'person')
        self.assertEqual(error.exception.status_code, 409)
        self.assertTrue(self.lock.locked())
        self.lock.release()
        with patch('segmentation.subprocess.run', side_effect=segment.subprocess.TimeoutExpired('worker', 900)):
            with self.assertRaises(HTTPException) as error:
                self.track(self.frames, 'sam3', '{}', 'person')
        self.assertEqual(error.exception.status_code, 504)
        self.assertFalse(self.lock.locked())


class TrackingStrategyTests(unittest.TestCase):
    def predict(self, strategy, ids):
        import tempfile
        from types import SimpleNamespace
        from unittest.mock import MagicMock

        import torch
        from segmentation.sam_video_infer import sam3_frames

        predictor = MagicMock()
        predictor.return_value = iter([
            SimpleNamespace(boxes=SimpleNamespace(id=frame),
                            masks=SimpleNamespace(data=torch.ones(len(frame), 2, 2)) if frame else None)
            for frame in ids
        ])
        module = SimpleNamespace(SAM3VideoSemanticPredictor=MagicMock(return_value=predictor))
        with tempfile.TemporaryDirectory() as directory, patch.dict('sys.modules', {'ultralytics.models.sam.predict': module, 'cv2': MagicMock()}), \
                patch('torch.set_num_threads'):
            folder = Path(directory)
            for i in range(len(ids)):
                Image.new('RGB', (16, 16)).save(folder / f'{i}.jpg')
            result = list(sam3_frames(folder, 'people in purple', [16, 16], strategy, 0.8))
        self.assertEqual(module.SAM3VideoSemanticPredictor.call_args.kwargs['score_threshold_detection'], 0.8)
        return [[i for i, _ in frame] for frame in result]

    def test_lock_keeps_only_original_ids_even_after_empty_frame(self):
        ids = [[0, 1], [1, 2], [0], [3], [0, 1]]
        self.assertEqual(self.predict('locked', ids), [[0, 1], [1], [0], [], [0, 1]])
        self.assertEqual(self.predict('dynamic', ids), ids)

    def test_original_id_can_return_after_a_long_absence(self):
        self.assertEqual(self.predict('locked', [[0]] + [[2]] * 8 + [[0, 2]]), [[0]] + [[]] * 8 + [[0]])

    def test_no_initial_match_does_not_lock_later_arrivals(self):
        self.assertEqual(self.predict('locked', [[], [3], [3]]), [[], [], []])
