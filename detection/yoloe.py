"""YOLOE-v8 and YOLOE-11 use THU-MIG. YOLOE-26 runs in the Ultralytics worker."""
import subprocess
from functools import lru_cache

from fastapi import HTTPException

from . import ROOT

model = None
active_key = None
text_encoder = None
encoder_variant = None


def new_model(model_id, pf=False):
    from ultralytics import YOLOE
    suffix = '-pf' if pf else ''
    path = ROOT / 'models' / f'{model_id}-seg{suffix}.pt'
    if not path.is_file():
        temporary = path.with_suffix('.pt.part')
        url = f'https://huggingface.co/jameslahm/yoloe/resolve/main/{path.name}'
        try:
            subprocess.run(['curl', '-fsSL', '--retry', '2', '--connect-timeout', '15',
                            '--max-time', '300', url, '-o', str(temporary)], check=True)
            temporary.replace(path)
        except (OSError, subprocess.CalledProcessError) as exc:
            raise HTTPException(503, f'{path.name} 下载失败，请检查网络后重试') from exc
    return YOLOE(str(path)).to('cpu')


def text_embeddings(detector, names):
    global text_encoder, encoder_variant
    variant = detector.model.args.get('text_model')
    if text_encoder is not None and encoder_variant == variant:
        detector.model.clip_model = text_encoder
    elif variant == 'mobileclip:blt':
        from .mobileclip_encoder import MobileCLIPBLT
        detector.model.clip_model = MobileCLIPBLT(next(detector.model.parameters()).device)
    embeddings = detector.model.get_text_pe(names, cache_clip_model=True)
    text_encoder = detector.model.clip_model
    encoder_variant = variant
    return embeddings


def prompt_free_model(model_id):
    """Official get_vocab/set_vocab path, with RAM-bounded text encoding."""
    import torch
    names = (ROOT / 'vendor/yoloe/tools/ram_tag_list.txt').read_text().splitlines()
    cache = ROOT / 'models' / f'{model_id}-ram-embeddings.pt'
    base = new_model(model_id)
    if cache.exists():
        saved = torch.load(cache, map_location='cpu', weights_only=True)
        if saved['names'] != names:
            raise RuntimeError('Cached vocabulary differs from the official RAM list')
        embeddings = saved['embeddings']
    else:
        chunks = []
        for i in range(0, len(names), 32):
            chunks.append(text_embeddings(base, names[i:i + 32]))
            print(f'Preparing prompt-free vocabulary: {min(i + 32, len(names))}/{len(names)}', flush=True)
        embeddings = torch.cat(chunks, dim=1)
        temporary = cache.with_suffix('.tmp')
        torch.save({'names': names, 'embeddings': embeddings}, temporary)
        temporary.replace(cache)
    # Equivalent to YOLOEModel.get_vocab after get_text_pe; only encoding is batched.
    base.set_classes(names, embeddings)
    base.model.fuse()
    vocab = torch.nn.ModuleList([head[-1] for head in base.model.model[-1].cv3])
    detector = new_model(model_id, pf=True)
    detector.set_vocab(vocab, names=names)
    detector.model.model[-1].is_fused = True
    detector.model.model[-1].conf = 0.001
    detector.model.model[-1].max_det = 1000
    return detector


def predict_legacy(image, names, confidence, prompt_mode, prompts, reference, model_id):
    global model, active_key
    import torch
    from ultralytics.models.yolo.yoloe.predict_vp import YOLOEVPSegPredictor

    torch.set_num_threads(4)
    options = dict(conf=confidence, imgsz=640, device='cpu', verbose=False)
    key = (model_id, prompt_mode, tuple(names) if prompt_mode == 'text' else ())
    if prompt_mode == 'visual':
        # Fresh unfused head prevents a prior text/PF/cross-image prompt from leaking.
        model = new_model(model_id)
        active_key = None
        kwargs = dict(prompts=prompts, predictor=YOLOEVPSegPredictor)
        if reference is not None:
            model.predict(reference, return_vpe=True, **kwargs, **options)
            model.set_classes(['object0'], model.predictor.vpe)
            model.predictor = None
            kwargs = {}
        prediction = model.predict(image, **kwargs, **options)[0]
    else:
        if model is None or active_key != key:
            active_key = None
            if prompt_mode == 'free':
                model = prompt_free_model(model_id)
            else:
                model = new_model(model_id)
                model.set_classes(names, text_embeddings(model, names))
            active_key = key
        prediction = model.predict(image, **options)[0]
    return unpack(prediction)


def unpack(prediction):
    names = prediction.names
    if isinstance(names, dict):
        names = [names[i] for i in range(len(names))]
    rows = [(int(b.cls.item()), b.conf.item(), b.xyxy[0].tolist()) for b in prediction.boxes]
    return names, rows, prediction.speed['inference']


@lru_cache(maxsize=1)
def load_26(model_id, names, free):
    from ultralytics import YOLOE
    suffix = '-pf' if free else ''
    detector = YOLOE(f'{model_id}-seg{suffix}.pt')
    if names:
        from torch.nn.functional import pad
        from ultralytics.nn.text_model import MobileCLIPTS

        # THU-MIG's CLIP tokenizer trims padding. MobileCLIP2's traced attention
        # mask expects exactly 77 tokens, including for a single short class.
        encoder = MobileCLIPTS('cpu', weight='mobileclip2_b.ts')
        tokens = encoder.tokenize(list(names))
        features = encoder.encode_text(pad(tokens, (0, 77 - tokens.shape[1])))
        detector.set_classes(list(names), detector.model.model[-1].get_tpe(features[None]))
    return detector


def predict_26(image, names, confidence, prompt_mode, prompts, reference, model_id):
    options = dict(conf=confidence, imgsz=640, device='cpu', verbose=False)
    if prompt_mode == 'visual':
        from ultralytics import YOLOE
        from ultralytics.data.augment import LetterBox, LoadVisualPrompt
        import numpy as np
        import torch

        detector = YOLOE(f'{model_id}-seg.pt')
        if 'bboxes' in prompts:
            return unpack(detector.predict(image, visual_prompts=prompts, refer_image=reference, **options)[0])

        # Ultralytics' high-level visual API only accepts boxes. Encode the actual
        # contour as a mask in the same letterboxed coordinates as its reference.
        padded = LetterBox((640, 640))(image=np.asarray(reference or image))
        tensor = torch.from_numpy(padded).permute(2, 0, 1)[None].float() / 255
        mask = LetterBox((640, 640), padding_value=0)(image=prompts['masks'][0])
        visual = LoadVisualPrompt().get_visuals(prompts['cls'], (640, 640), masks=mask[..., 0][None])
        detector.set_classes(['object0'], detector.get_visual_pe(tensor, visual[None]))
    else:
        detector = load_26(model_id, tuple(names), prompt_mode == 'free')
    return unpack(detector.predict(image, **options)[0])
