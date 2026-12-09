"""Run SAM 3 in its own process so YOLOE keeps its bundled Ultralytics."""
import json
from pathlib import Path
import sys

import torch
from ultralytics.models.sam import SAM3Predictor, SAM3SemanticPredictor

from segment import encode_mask


class AutomaticSAM3(SAM3Predictor):
    def get_model(self):
        # This runtime expects None (not False) to skip torch.compile on CPU.
        from ultralytics.models.sam.build_sam3 import build_interactive_sam3
        return build_interactive_sam3(self.args.model)

    def inference(self, im, *args, **kwargs):
        # All 8x8 grid prompts share the same uncropped image encoding.
        self.features = self.get_im_features(im)
        return self.generate(im, points_stride=8, points_batch_size=8)


def main(image_path, text, output_path, mode='text'):
    torch.set_num_threads(4)
    model = Path(__file__).resolve().parent / 'models/sam3.pt'
    predictor_class = AutomaticSAM3 if mode == 'auto' else SAM3SemanticPredictor
    predictor = predictor_class(overrides={
        'model': str(model), 'task': 'segment', 'mode': 'predict', 'device': 'cpu',
        'imgsz': 644, 'conf': 0.5, 'save': False, 'verbose': False,
    })
    predictor.setup_model()
    # Ultralytics resets the CPU thread count while selecting the device.
    torch.set_num_threads(4)
    prompts = {} if mode == 'auto' else {'text': [text]}
    result = predictor(source=image_path, **prompts)[0]
    masks = []
    if result.masks is not None:
        for mask, score in zip(result.masks.data[:40], result.boxes.conf[:40]):
            record = encode_mask(mask.cpu().numpy(), score, len(masks) + 1)
            if record:
                masks.append(record)
    Path(output_path).write_text(json.dumps({'masks': masks, 'truncated': len(result.boxes) > 40}))


if __name__ == '__main__':
    main(*sys.argv[1:])
