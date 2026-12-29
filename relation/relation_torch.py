"""Use the released CPU relation head with the same predicate bank as ONNX."""

import json

import numpy as np
import torch

from deploy.runtime import TorchRelationHead
from relsgg.checkpoint import build_model_from_ckpt
from relsgg.scoring import ScoreContract


class BankRelationHead(TorchRelationHead):
    """CPU relation head configured with the released predicate bank."""

    def __init__(self, path, bundle):
        meta = json.loads((bundle / "relateanything.json").read_text())
        self._torch = torch
        self.device = "cpu"
        self.img_size = meta["img_size"]
        self.max_boxes = meta["max_boxes"]
        self.contract = ScoreContract.from_json(
            str(bundle / "calibration.json")
        )

        # The caller verifies the digest before loading NumPy metadata.
        ckpt = torch.load(
            str(path), map_location="cpu", weights_only=False, mmap=True
        )
        # Transformers 4.x wraps DINOv3 blocks in one fewer layer.
        ckpt["model"] = {
            k.replace("backbone.model.model.layer.", "backbone.model.layer."): v
            for k, v in ckpt["model"].items()
        }
        self.model = build_model_from_ckpt(ckpt, strict=True).eval()
        with np.load(bundle / "predicate_bank.npz", allow_pickle=True) as bank:
            self.bank = {"W": bank["W"], "alpha": bank["alpha"]}
            self.bank_index = {name: i for i, name in enumerate(bank["names"])}
            self.set_predicates(list(bank["default"]))
