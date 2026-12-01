"""Run SAM 3 in its own process so YOLOE keeps its bundled Ultralytics."""
import json
from pathlib import Path
import sys

import torch
from ultralytics.models.sam import SAM3SemanticPredictor

from segment import encode_mask


def main(image_path, text, output_path):
    torch.set_num_threads(4)
    model = Path(__file__).resolve().parent / 'models/sam3.pt'
    predictor = SAM3SemanticPredictor(overrides={
        'model': str(model), 'task': 'segment', 'mode': 'predict', 'device': 'cpu',
        'imgsz': 644, 'conf': 0.5, 'save': False, 'verbose': False,
    })
    predictor.setup_model()
    # Ultralytics resets the CPU thread count while selecting the device.
    torch.set_num_threads(4)
    result = predictor(source=image_path, text=[text])[0]
    masks = []
    if result.masks is not None:
        for mask, score in zip(result.masks.data[:40], result.boxes.conf[:40]):
            record = encode_mask(mask.cpu().numpy(), score, len(masks) + 1)
            if record:
                masks.append(record)
    Path(output_path).write_text(json.dumps({'masks': masks, 'truncated': len(result.boxes) > 40}))


if __name__ == '__main__':
    main(*sys.argv[1:])
