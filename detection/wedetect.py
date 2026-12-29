"""WeDetect Chinese class prompts and WeDetect-Uni proposals on CPU."""

from functools import lru_cache
import time

import numpy as np
import torch
from torch.nn.functional import normalize

from . import ROOT, text_encoder_dir

SOURCE = ROOT / "vendor/wedetect"
WEIGHTS = ROOT / "models/wedetect"


@lru_cache(maxsize=1)
def load(variant, free):
    # Release both towers before allocating the next pair.
    """Loads one WeDetect variant, releasing the previous cached model first."""
    load.cache_clear()
    if not free:
        from deploy.test_coco_pytorch import (
            SimpleYOLOWorldDetector,
            load_vision_checkpoint,
        )
        from transformers.modeling_utils import no_init_weights
        from wedetect_anything.models import XLMRobertaLanguageBackbone

        # Map the encoder tensors directly from the verified checkpoint. This
        # avoids duplicating XLM-R or reloading it for each class.
        checkpoint = WEIGHTS / f"wedetect_{variant}.pth"
        model = load_vision_checkpoint(
            SimpleYOLOWorldDetector(variant), checkpoint
        )
        with no_init_weights():
            encoder = XLMRobertaLanguageBackbone(str(text_encoder_dir(variant)))
        state = torch.load(str(checkpoint), map_location="cpu", mmap=True)[
            "state_dict"
        ]
        prefix = "backbone.text_model."
        encoder.load_state_dict(
            {
                k[len(prefix) :]: v
                for k, v in state.items()
                if k.startswith(prefix)
            },
            assign=True,
        )
        return model.eval(), encoder.eval(), model.img_size

    from wedetect_anything import infer_anything

    model, size, meta = load_proposal(variant)
    constants = infer_anything.build_level_constants(meta)
    features = torch.from_numpy(
        np.load(SOURCE / "wedetect_anything/prompt_free.npy")
    )
    labels = list(infer_anything.prompt_free_name)
    return model, (features, labels, constants), size


def load_proposal(variant):
    """Returns the proposal network, input size and calibration."""
    from wedetect_anything import models

    detector = models.SimpleYOLOWorldProposalDetector(variant)
    models.load_proposal_checkpoint(
        detector, WEIGHTS / f"wedetect_{variant}_uni.pth"
    )
    scales, biases = models.get_head_scale_bias(detector)
    model = models.VisionProposalDeployModel(
        detector, img_size=detector.img_size[0]
    )
    return (
        model.eval(),
        detector.img_size,
        dict(grid_size=detector.grid_size, logit_scale_exp=scales, bias=biases),
    )


def match_proposals(model, tensor, features, constants):
    """Scores retained proposals against the vocabulary using per-box scales."""
    from wedetect_anything.infer_anything import proposal_nms

    scores, boxes, embeddings = model(tensor)
    keep, _ = proposal_nms(scores[0].numpy(), boxes[0].numpy(), 0.1, 0.7, 100)
    scales, biases = (torch.from_numpy(a)[keep] for a in constants)
    similarity = embeddings[0, keep] @ features.T
    scores, labels = (
        (similarity * scales[:, None] + biases[:, None]).sigmoid().max(dim=1)
    )
    return boxes[0, keep], scores, labels


def predict(image, names, confidence, prompt_mode, variant):
    """Maps boxes to the source image and filters by confidence."""
    from wedetect_anything.models import letterbox

    model, prompts, size = load(variant, prompt_mode == "free")
    resized, ratio, (dx, dy) = letterbox(image, size)
    tensor = torch.from_numpy(np.array(resized)).permute(2, 0, 1)[None] / 255.0
    start = time.perf_counter()
    if prompt_mode == "text":
        labels = names
        features = normalize(prompts(names), dim=-1)
        model.score_thr = confidence
        result = model.head_predict(
            model.neck(model.backbone(tensor)), features
        )[0]
        boxes, scores, ids = (
            result["bboxes"],
            result["scores"],
            result["labels"],
        )
    else:
        features, labels, constants = prompts
        boxes, scores, ids = match_proposals(model, tensor, features, constants)
    elapsed = (time.perf_counter() - start) * 1000
    boxes = (boxes - torch.tensor([dx, dy, dx, dy])) / ratio
    boxes[:, 0::2].clamp_(0, image.width)
    boxes[:, 1::2].clamp_(0, image.height)
    rows = [
        (i, score, box)
        for i, score, box in zip(ids.tolist(), scores.tolist(), boxes.tolist())
        if score >= confidence and box[2] > box[0] and box[3] > box[1]
    ]
    return labels, sorted(rows, key=lambda row: -row[1]), elapsed
