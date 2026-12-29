"""Run EoMT checks with the isolated .venv-eomt interpreter."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

try:
    from segmentation import eomt_infer as worker
except ModuleNotFoundError as exc:
    if exc.name not in {
        "models",
        "models.eomt",
        "torch",
        "timm",
        "transformers",
        "numpy",
        "PIL",
    }:
        raise
    worker = None


@unittest.skipUnless(worker, "requires isolated EoMT worker environment")
class EomtTests(unittest.TestCase):
    """Exercises the EoMT worker when its runtime is available."""

    def test_overlapping_instances_remain_independent(self):
        torch = worker.torch
        masks = torch.tensor([[[6.0, 6.0, -6.0]], [[-6.0, 6.0, 6.0]]])
        classes = torch.tensor([[9.0, -9.0], [9.0, -9.0]])
        items = list(worker.regions("instance", masks, classes))
        self.assertEqual(len(items), 2)
        self.assertTrue((items[0][1] & items[1][1]).any())

    def test_panoptic_merges_stuff_but_separates_people(self):
        torch = worker.torch
        masks = 20 * torch.eye(4).reshape(4, 1, 4) - 10
        classes = torch.full((4, 134), -10.0)
        classes[[0, 1], 0] = 10
        classes[[2, 3], 80] = 10
        items = list(worker.regions("panoptic", masks, classes))
        self.assertEqual(
            [(i, int(m.sum())) for i, m, _ in items], [(0, 1), (0, 1), (80, 2)]
        )
        empty = list(
            worker.regions("panoptic", masks, torch.zeros_like(classes))
        )
        self.assertFalse(empty)

    def test_score_and_overlap_filters(self):
        torch = worker.torch
        masks = torch.tensor([[[5.0, 5.0, 5.0]], [[-5.0, 9.0, 9.0]]])
        classes = torch.tensor([[2.0, 0.0], [6.0, 0.0]])

        def count(task, **settings):
            return len(list(worker.regions(task, masks, classes, **settings)))

        self.assertEqual(count("instance"), 2)
        self.assertEqual(count("instance", score_threshold=0.95), 1)
        self.assertEqual(count("panoptic"), 1)
        self.assertEqual(count("panoptic", overlap_threshold=0.3), 2)
        self.assertEqual(
            count("panoptic", overlap_threshold=0.3, score_threshold=0.95), 1
        )

    def test_semantic_covers_every_pixel_once(self):
        torch = worker.torch
        masks = torch.tensor([[[7.0, -7.0]], [[-7.0, 7.0]]])
        classes = torch.tensor([[8.0, -8.0, -8.0], [-8.0, 8.0, -8.0]])
        items = list(worker.regions("semantic", masks, classes))
        self.assertEqual(
            [(i, m.tolist()) for i, m, _ in items],
            [(0, [[True, False]]), (1, [[False, True]])],
        )

    def test_upstream_cpu_forward_and_delta_loading(self):
        from unittest.mock import patch
        from transformers import DINOv3ViTConfig, DINOv3ViTModel

        torch = worker.torch
        torch.set_num_threads(2)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            cfg = DINOv3ViTConfig(
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
            )
            DINOv3ViTModel(cfg).save_pretrained(root / "base")
            encoder = worker.ViT((32, 32), backbone_name=str(root / "base"))
            network = worker.EoMT(encoder, 2, 3, 1, masked_attn_enabled=False)
            state = {
                "network." + k: torch.zeros_like(v)
                for k, v in network.state_dict().items()
            }
            state["network.class_head.bias"][0] = 3
            (root / "delta").mkdir()
            torch.save(state, root / "delta/pytorch_model.bin")
            spec = ("delta", "base", 32, 2, 3, 1, 0)
            with (
                patch.object(worker, "WEIGHTS", root),
                patch.dict(worker.TASKS, semantic=spec),
                torch.inference_mode(),
            ):
                network = worker.load_network("semantic")
                self.assertEqual(
                    network.class_head.bias.tolist(), [3.0, 0.0, 0.0]
                )
                image = worker.Image.new("RGB", (37, 21))
                result = worker.predict(image, "semantic", network)
                self.assertEqual(
                    (result["mask_width"], result["mask_height"]), (32, 18)
                )
                self.assertEqual(
                    [r["label_id"] for r in result["regions"]], [0]
                )
