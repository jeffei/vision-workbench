import base64
import io
import json
import threading
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
from fastapi import HTTPException
import segmentation as segment

class SegmentTests(unittest.TestCase):
    def test_sam3_auto_needs_no_text_and_keeps_text_mode_validation(self):
        image = Image.new('RGB', (80, 60))
        router = segment.create_router(threading.Lock(), lambda _: image)
        predict = next(r.endpoint for r in router.routes if r.path == '/api/segment')
        with patch.object(segment, 'predict_sam3') as worker:
            predict(None, 'auto', '{}', 'sam3', '')
            worker.assert_called_once_with(image, 'auto', '')
            predict(None, 'text', '{}', 'sam3', ' truck ')
            worker.assert_called_with(image, 'text', 'truck')
            for mode in ['text', 'prompt', 'video']:
                with self.assertRaises(HTTPException):
                    predict(None, mode, '{}', 'sam3', '')
            self.assertEqual(worker.call_count, 2)

    def test_point_and_box(self):
        self.assertEqual(segment.parse_prompts('{"points":[[20,30]],"labels":[1],"box":[0,0,80,90]}',(100,100),'prompt'), ([[20,30]],[1],[0,0,80,90]))

    def test_invalid_geometry(self):
        for value in [{}, {'points':[[100,20]],'labels':[1]}, {'points':[[20,20]],'labels':[2]}, {'points':[[20,20]],'labels':[]}, {'box':[50,0,20,10]}, {'points':[[float('nan'),10]],'labels':[1]}, []]:
            with self.subTest(value=value), self.assertRaises(HTTPException):
                segment.parse_prompts(json.dumps(value),(100,100),'prompt')

    def test_auto_accepts_no_prompts(self):
        self.assertEqual(segment.parse_prompts('{}',(100,100),'auto'),([],[],None))

    def test_mask_png_and_geometry(self):
        mask=np.zeros((20,30),dtype=bool);mask[3:10,5:15]=True
        record=segment.encode_mask(mask,.91,1)
        self.assertEqual(record['box'],[5,3,15,10]);self.assertEqual(record['area'],70)
        png=Image.open(io.BytesIO(base64.b64decode(record['png'])))
        self.assertEqual(png.size,(30,20));self.assertEqual(png.getpixel((6,4)),255)
        self.assertIsNone(segment.encode_mask(np.zeros_like(mask),.1,2))

if __name__=='__main__':unittest.main()
