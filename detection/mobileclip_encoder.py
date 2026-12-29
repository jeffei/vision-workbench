"""Load the original YOLOE text encoder from the workbench model directory."""

import mobileclip
from ultralytics.nn.text_model import MobileCLIP, TextModel

from . import MOBILECLIP_BLT


class MobileCLIPBLT(MobileCLIP):
    """MobileCLIP encoder backed by the local BLT checkpoint."""

    def __init__(self, device):
        # Skip MobileCLIP's relative checkpoint lookup, keeping its tokenizer
        # and encoding methods.
        TextModel.__init__(self)
        self.device = device
        self.model = mobileclip.create_model_and_transforms(
            "mobileclip_b", pretrained=str(MOBILECLIP_BLT), device=device
        )[0]
        self.tokenizer = mobileclip.get_tokenizer("mobileclip_b")
        self.to(device)
        self.eval()
