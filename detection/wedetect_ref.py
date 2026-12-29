"""Score WeDetect-Base-Uni proposals against a single referring expression."""

from functools import lru_cache, partial
import time

import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn
from torchvision.ops import batched_nms
from transformers import AutoProcessor, Qwen3VLConfig
from transformers.modeling_utils import init_empty_weights, no_init_weights
from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
from wedetect_anything.models import letterbox
from wedetect_ref.models.qwen3vl_referring import (
    Qwen3VLGroundingForConditionalGeneration,
)

from . import wedetect, weights


class FloatWeight(nn.Module):
    """Convert one mapped BF16 matrix at a time for Intel CPU kernels."""

    def forward(self, weight):
        return weight.float()


@lru_cache(maxsize=1)
def load():
    """Loads the referring model, its processor and the proposal network."""
    folder = wedetect.WEIGHTS / "ref-2b"
    processor = AutoProcessor.from_pretrained(folder, local_files_only=True)
    config = Qwen3VLConfig.from_pretrained(folder, local_files_only=True)
    config._attn_implementation = "eager"
    with no_init_weights(), init_empty_weights():
        model = Qwen3VLGroundingForConditionalGeneration(config)
    state = {}
    for name in weights.REF_FILES:
        if name.endswith(".safetensors"):
            state.update(load_file(folder / name))
    model.load_state_dict(state, strict=True, assign=True)
    model.model.object_token_id = processor.tokenizer.convert_tokens_to_ids(
        "<object>"
    )
    model.model.generate_coordinate = partial(
        model.model.generate_coordinate, device="cpu"
    )
    # Only a handful of rows of the large token embedding are used per image.
    for layer in list(model.modules()):
        if isinstance(layer, nn.Linear):
            nn.utils.parametrize.register_parametrization(
                layer, "weight", FloatWeight(), unsafe=True
            )
            if layer.bias is not None:
                layer.bias.data = layer.bias.float()
        elif isinstance(layer, nn.Embedding):
            layer.register_forward_hook(
                lambda module, args, output: output.float()
            )
        elif not any(layer.children()):
            layer.float()
    detector, size, _ = wedetect.load_proposal("base")
    return model.eval(), processor, detector, size


def proposals(image, detector, size):
    """Returns candidate boxes for scoring against a referring expression."""
    resized, ratio, (dx, dy) = letterbox(image, size)
    tensor = torch.from_numpy(np.array(resized)).permute(2, 0, 1)[None] / 255.0
    scores, boxes, _ = detector(tensor)
    # Official generate_proposal.py applies NMS per objectness prompt.
    values, indices = scores[0].flatten().topk(30000)
    boxes = boxes[0, indices // scores.shape[-1]]
    keep = batched_nms(boxes, values, indices % scores.shape[-1], 0.7)[:100]
    boxes = (boxes[keep] - torch.tensor([dx, dy, dx, dy])) / ratio
    boxes[:, 0::2].clamp_(0, image.width)
    boxes[:, 1::2].clamp_(0, image.height)
    return boxes.tolist()


def predict(image, names, confidence):
    """Ranks proposals for a single referring expression."""
    model, processor, detector, size = load()
    start = time.perf_counter()
    boxes = proposals(image, detector, size)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {
                    "type": "text",
                    "text": f'Please detect the "{names[0]}" in the image',
                },
            ],
        },
        {
            "role": "assistant",
            "content": [{"type": "text", "text": "<object>" * len(boxes)}],
        },
    ]
    # Limit CPU attention memory. The head maps boxes to this grid.
    height, width = smart_resize(
        image.height,
        image.width,
        factor=32,
        min_pixels=65536,
        max_pixels=262144,
    )
    text = processor.apply_chat_template(messages, tokenize=False)
    inputs = processor(
        text=[text],
        images=[image.resize((width, height))],
        do_resize=False,
        return_tensors="pt",
    )
    token = model.model.object_token_id
    output = model(
        **inputs,
        bboxes=[boxes],
        ori_shapes=[image.size],
        bboxes_id=token,
        use_cache=False,
    )
    scores = (
        output.logits[inputs.input_ids == token].flatten().sigmoid().tolist()
    )
    rows = [
        (0, score, box)
        for score, box in zip(scores, boxes)
        if score >= confidence and box[2] > box[0] and box[3] > box[1]
    ]
    return (
        names,
        sorted(rows, key=lambda row: -row[1]),
        (time.perf_counter() - start) * 1000,
    )
