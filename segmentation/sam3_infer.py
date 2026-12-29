"""Run SAM 3 in its own process so YOLOE keeps its bundled Ultralytics."""

import json
from pathlib import Path
import sys

import torch
from ultralytics.models.sam import SAM3Predictor, SAM3SemanticPredictor

from . import DEFAULT_STABILITY, SAM3_CHECKPOINT, encode_mask, sam3_prompts


class AutomaticSAM3(SAM3Predictor):
    """SAM 3 predictor that shares an image encoding across a grid of points."""

    def inference(self, im, *args, **kwargs):
        # All grid prompts share the same uncropped image encoding.
        self.features = self.get_im_features(im)
        return self.generate(
            im,
            points_stride=self.points_per_side,
            conf_thres=self.args.conf,
            points_batch_size=8,
            stability_score_thresh=self.stability_threshold,
        )


def main(
    image_path,
    text,
    output_path,
    mode="text",
    stability_threshold=DEFAULT_STABILITY,
    points_per_side=8,
    pred_iou_threshold=0.88,
    score_threshold=0.5,
):
    """Runs SAM 3 on one image and writes the encoded masks to disk."""
    torch.set_num_threads(4)
    predictor_class = {"auto": AutomaticSAM3, "prompt": SAM3Predictor}.get(
        mode, SAM3SemanticPredictor
    )
    predictor = predictor_class(
        overrides={
            "model": str(SAM3_CHECKPOINT),
            "task": "segment",
            "mode": "predict",
            "device": "cpu",
            "imgsz": 644,
            # Postprocessing also filters automatic masks using this value.
            "conf": float(
                pred_iou_threshold if mode == "auto" else score_threshold
            ),
            "save": False,
            "verbose": False,
        }
    )
    if mode == "auto":
        predictor.points_per_side = int(points_per_side)
        predictor.stability_threshold = float(stability_threshold)
    if mode in ("auto", "prompt"):
        # The CPU backbone expects compile=None.
        from ultralytics.models.sam.build_sam3 import build_interactive_sam3

        predictor.setup_model(
            model=build_interactive_sam3(str(SAM3_CHECKPOINT))
        )
    else:
        predictor.setup_model()
    # Ultralytics resets the CPU thread count while selecting the device.
    torch.set_num_threads(4)
    prompts = {"text": [text]} if mode == "text" else {}
    if mode in ("prompt", "exemplar"):
        prompts = sam3_prompts(json.loads(text))
    if mode == "prompt":
        prompts["multimask_output"] = True
    result = predictor(source=image_path, **prompts)[0]
    masks = []
    if result.masks is not None:
        candidates = zip(result.masks.data[:40], result.boxes.conf[:40])
        if mode == "prompt":
            candidates = sorted(
                candidates, key=lambda item: float(item[1]), reverse=True
            )
        for mask, score in candidates:
            record = encode_mask(mask.cpu().numpy(), score, len(masks) + 1)
            if record:
                masks.append(record)
    Path(output_path).write_text(
        json.dumps({"masks": masks, "truncated": len(result.boxes) > 40})
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
