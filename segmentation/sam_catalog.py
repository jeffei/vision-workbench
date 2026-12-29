"""Official SAM checkpoints shared by image and video inference."""

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Model:
    """Checkpoint metadata and download policy for a SAM image model."""

    name: str
    config: str
    filename: str
    size: int
    sha256: str
    confirm: bool = False

    @property
    def path(self):
        return ROOT / "models" / self.filename

    @property
    def sam2(self):
        return self.config.endswith(".yaml")

    def installed(self):
        """Checks the checkpoint length without loading it into memory."""
        return self.path.is_file() and self.path.stat().st_size == self.size

    def status(self, model_id):
        """Reports runtime readiness and download confirmation requirements."""
        if self.sam2:
            runtime = (ROOT / "vendor/sam2-deps/hydra").is_dir() and (
                ROOT / "vendor/sam2/sam2" / self.config
            ).is_file()
            setup = "setup-sam2.command"
        else:
            runtime = (
                ROOT / "vendor/segment-anything/segment_anything"
            ).is_dir()
            setup = "setup-segment.command"
        missing = not self.installed()
        return {
            "id": model_id,
            "label": self.name,
            "ready": runtime and not missing,
            "download_bytes": self.size if missing else 0,
            "runtime": runtime,
            "confirm_download": missing and self.confirm,
            "note": f"请运行 {setup}",
        }

    def ensure(self, model_id, confirmed):
        """Checks prerequisites and consent before downloading weights."""
        from fastapi import HTTPException
        from detection.weights import download_verified

        state = self.status(model_id)
        if not state["runtime"]:
            raise HTTPException(503, state["note"])
        if state["ready"]:
            return
        if self.confirm and confirmed != model_id:
            raise HTTPException(
                409,
                f"请先确认下载 {self.name} 权重再开始推理。",
            )
        prefix = (
            "segment_anything_2/092824" if self.sam2 else "segment_anything"
        )
        url = f"https://dl.fbaipublicfiles.com/{prefix}/{self.filename}"
        download_verified(self.path, url, self.size, self.sha256)


MODELS = {
    "sam-vit-b": Model(
        "SAM ViT-B",
        "vit_b",
        "sam_vit_b_01ec64.pth",
        375042383,
        "ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912",
    ),
    "sam-vit-l": Model(
        "SAM ViT-L",
        "vit_l",
        "sam_vit_l_0b3195.pth",
        1249524607,
        "3adcc4315b642a4d2101128f611684e8734c41232a17c648ed1693702a49a622",
        True,
    ),
    "sam-vit-h": Model(
        "SAM ViT-H",
        "vit_h",
        "sam_vit_h_4b8939.pth",
        2564550879,
        "a7bf3b02f3ebf1267aba913ff637d9a2d5c33d3173bb679e46d9f338c26f262e",
        True,
    ),
    "sam2.1-tiny": Model(
        "SAM 2.1 Tiny",
        "configs/sam2.1/sam2.1_hiera_t.yaml",
        "sam2.1_hiera_tiny.pt",
        156008466,
        "7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69",
    ),
    "sam2.1-small": Model(
        "SAM 2.1 Small",
        "configs/sam2.1/sam2.1_hiera_s.yaml",
        "sam2.1_hiera_small.pt",
        184416285,
        "6d1aa6f30de5c92224f8172114de081d104bbd23dd9dc5c58996f0cad5dc4d38",
    ),
    "sam2.1-base-plus": Model(
        "SAM 2.1 Base+",
        "configs/sam2.1/sam2.1_hiera_b+.yaml",
        "sam2.1_hiera_base_plus.pt",
        323606802,
        "a2345aede8715ab1d5d31b4a509fb160c5a4af1970f199d9054ccfb746c004c5",
    ),
    "sam2.1-large": Model(
        "SAM 2.1 Large",
        "configs/sam2.1/sam2.1_hiera_l.yaml",
        "sam2.1_hiera_large.pt",
        898083611,
        "2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318",
        True,
    ),
}
