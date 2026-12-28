"""Run SAM 3 in its own process so YOLOE keeps its bundled Ultralytics."""
import json
from pathlib import Path
import sys

import torch
from ultralytics.models.sam import SAM3Predictor, SAM3SemanticPredictor

from . import SAM3_CHECKPOINT, encode_mask, sam3_prompts


class AutomaticSAM3(SAM3Predictor):
    def inference(self, im, *args, **kwargs):
        # All 8x8 grid prompts share the same uncropped image encoding.
        self.features = self.get_im_features(im)
        return self.generate(im, points_stride=8, points_batch_size=8)


def main(image_path, text, output_path, mode='text'):
    torch.set_num_threads(4)
    predictor_class = {'auto': AutomaticSAM3, 'prompt': SAM3Predictor}.get(mode, SAM3SemanticPredictor)
    predictor = predictor_class(overrides={
        'model': str(SAM3_CHECKPOINT), 'task': 'segment', 'mode': 'predict', 'device': 'cpu',
        'imgsz': 644, 'conf': 0.5, 'save': False, 'verbose': False,
    })
    if mode in ('auto', 'prompt'):
        # The CPU backbone expects compile=None.
        from ultralytics.models.sam.build_sam3 import build_interactive_sam3
        predictor.setup_model(model=build_interactive_sam3(str(SAM3_CHECKPOINT)))
    else:
        predictor.setup_model()
    # Ultralytics resets the CPU thread count while selecting the device.
    torch.set_num_threads(4)
    prompts = {'text': [text]} if mode == 'text' else {}
    if mode in ('prompt', 'exemplar'):
        prompts = sam3_prompts(json.loads(text))
    if mode == 'prompt':
        prompts['multimask_output'] = True
    result = predictor(source=image_path, **prompts)[0]
    masks = []
    if result.masks is not None:
        candidates = zip(result.masks.data[:40], result.boxes.conf[:40])
        if mode == 'prompt':
            candidates = sorted(candidates, key=lambda item: float(item[1]), reverse=True)
        for mask, score in candidates:
            record = encode_mask(mask.cpu().numpy(), score, len(masks) + 1)
            if record:
                masks.append(record)
    Path(output_path).write_text(json.dumps({'masks': masks, 'truncated': len(result.boxes) > 40}))


if __name__ == '__main__':
    main(*sys.argv[1:])
