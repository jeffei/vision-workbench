"""Offline EoMT CPU worker. Input image and output masks share the same field of view."""
import base64
import colorsys
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from .eomt_catalog import SOURCE, TASKS, WEIGHTS

sys.path.insert(0, str(SOURCE))
from models.eomt import EoMT
from models.vit import ViT


def load_network(task):
    delta, base, size, classes, queries, blocks, _ = TASKS[task]
    encoder = ViT(img_size=(size, size), backbone_name=str(WEIGHTS / base))
    net = EoMT(encoder, classes, queries, blocks, masked_attn_enabled=False).eval()
    state = torch.load(WEIGHTS / delta / 'pytorch_model.bin', map_location='cpu', weights_only=True)
    state = state.get('state_dict', state)
    # Upstream adds deltas to backbone parameters and buffers, with task parameters zeroed.
    with torch.no_grad():
        for name, parameter in net.named_parameters():
            if not name.startswith('encoder.'):
                parameter.zero_()
        for name, tensor in net.state_dict().items():
            update = state['network.' + name]
            if update.shape != tensor.shape:
                raise ValueError(f'Invalid delta shape: {name}')
            tensor.add_(update)
    return net


def regions(task, logits, classes):
    probabilities = classes.softmax(-1)
    if task == 'semantic':
        pixels = torch.einsum('qc,qhw->chw', probabilities[:, :-1], logits.sigmoid()).argmax(0)
        for label in pixels.unique().tolist():
            yield label, pixels == label, None
    elif task == 'instance':
        scores = probabilities[:, :-1]
        top, indices = scores.flatten().topk(min(100, scores.numel()))
        for confidence, index in zip(top.tolist(), indices.tolist()):
            if confidence < 0.5:
                break
            query, label = divmod(index, scores.shape[1])
            mask = logits[query] > 0
            if mask.any():
                score = confidence * logits[query][mask].sigmoid().mean().item()
                if score >= 0.5:
                    yield label, mask, score
    else:
        scores, labels = probabilities.max(-1)
        keep = (scores > 0.8) & (labels < classes.shape[-1] - 1)
        masks = logits[keep].sigmoid()
        if not len(masks):
            return
        winners = (scores[keep, None, None] * masks).argmax(0)
        stuff = {}
        for i, label in enumerate(labels[keep].tolist()):
            original = masks[i] >= 0.5
            owned = winners == i
            final = owned & original
            if not final.any() or owned.sum() < 0.8 * original.sum():
                continue
            if label < 80:
                yield label, final, None
            elif label in stuff:
                stuff[label] |= final
            else:
                stuff[label] = final
        for label, mask in stuff.items():
            yield label, mask, None


def predict(image, task, net):
    side = TASKS[task][2]
    scale = side / max(image.size)
    width, height = [max(1, round(length * scale)) for length in image.size]
    resized = image.resize((width, height), Image.Resampling.BILINEAR)
    pixels = torch.from_numpy(np.array(resized)).permute(2, 0, 1).float() / 255
    batch = F.pad(pixels, (0, side - width, 0, side - height))[None]
    masks, classes = net(batch)
    masks = F.interpolate(masks[-1], (side, side), mode='bilinear', align_corners=False)[0, :, :height, :width]
    names = json.loads((Path(__file__).with_name('eomt_data') / ('ade20k.json' if task == 'semantic' else 'coco.json')).read_text())
    records = []
    for label, mask, score in regions(task, masks, classes[-1][0]):
        # One transparent PNG per region preserves overlaps in instance segmentation.
        alpha = Image.fromarray(mask.numpy().astype('uint8') * 255)
        region_id = len(records) + 1
        hue = (label * 0.618034 + (region_id * 0.07 if task != 'semantic' else 0)) % 1
        color = tuple(round(v * 255) for v in colorsys.hsv_to_rgb(hue, 0.73, 0.94))
        overlay = Image.new('RGBA', alpha.size, color + (0,))
        overlay.putalpha(alpha)
        data = io.BytesIO()
        overlay.save(data, format='PNG')
        records.append(dict(id=region_id, label_id=label, label=names[label], color='#%02x%02x%02x' % color,
                            score=score, png=base64.b64encode(data.getvalue()).decode('ascii')))
    return dict(task=task, model=TASKS[task][0], width=image.width, height=image.height,
                mask_width=width, mask_height=height, regions=records)


if __name__ == '__main__':
    task, source, destination = sys.argv[1:]
    torch.set_num_threads(4)
    start = time.perf_counter()
    with torch.inference_mode(), Image.open(source) as image:
        result = predict(image.convert('RGB'), task, load_network(task))
    result['elapsed_ms'] = round((time.perf_counter() - start) * 1000)
    Path(destination).write_text(json.dumps(result))
