"""Use the released CPU relation head with the same predicate bank as ONNX."""
import json

import numpy as np
import torch

from deploy.runtime import TorchRelationHead
from relsgg.checkpoint import build_model_from_ckpt
from relsgg.scoring import ScoreContract


class BankRelationHead(TorchRelationHead):
    def __init__(self, path, bundle):
        meta = json.loads((bundle / 'relateanything.json').read_text())
        self._torch = torch
        self.device = 'cpu'
        self.img_size = meta['img_size']
        self.max_boxes = meta['max_boxes']
        self.contract = ScoreContract.from_json(str(bundle / 'calibration.json'))

        # The release includes NumPy metadata. The caller verifies its pinned SHA-256.
        ckpt = torch.load(str(path), map_location='cpu', weights_only=False, mmap=True)
        # DINOv3 in Transformers 4.x has one fewer wrapper around the ViT blocks.
        ckpt['model'] = {k.replace('backbone.model.model.layer.', 'backbone.model.layer.'): v
                         for k, v in ckpt['model'].items()}
        self.model = build_model_from_ckpt(ckpt, strict=True).eval()
        with np.load(bundle / 'predicate_bank.npz', allow_pickle=True) as bank:
            self.bank = {'W': bank['W'], 'alpha': bank['alpha']}
            self.bank_index = {name: i for i, name in enumerate(bank['names'])}
            self.set_predicates(list(bank['default']))
