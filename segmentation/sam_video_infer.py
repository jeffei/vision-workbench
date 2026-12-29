"""Run stateful video predictors outside the image model process."""

import json
from pathlib import Path
import sys

import torch

from . import ROOT, MODELS, SAM3_CHECKPOINT, encode_mask, sam3_prompts


def sam2_frames(folder, prompts, model):
    """Yields object IDs and masks propagated from the first frame's prompts."""
    sys.path[:0] = [str(ROOT / "vendor/sam2-deps"), str(ROOT / "vendor/sam2")]
    from sam2.build_sam import build_sam2_video_predictor

    predictor = build_sam2_video_predictor(
        model.config, str(model.path), device="cpu", apply_postprocessing=False
    )
    state = predictor.init_state(video_path=str(folder))
    points, labels, box = prompts
    predictor.add_new_points_or_box(
        state,
        frame_idx=0,
        obj_id=1,
        points=points or None,
        labels=labels or None,
        box=box,
    )
    for _, ids, logits in predictor.propagate_in_video(state):
        yield [
            (obj_id, mask[0].cpu().numpy() > 0)
            for obj_id, mask in zip(ids, logits)
        ]


def sam3_frames(
    folder, text, size, strategy, threshold, prompt_mode="text", prompts=None
):
    """Yields object IDs and masks for each sampled SAM 3 video frame."""
    import cv2
    from ultralytics.models.sam.predict import SAM3VideoSemanticPredictor

    # The tracker needs a video source to retain state between frames.
    source = str(folder / "clip.avi")
    writer = cv2.VideoWriter(source, cv2.VideoWriter_fourcc(*"MJPG"), 2, size)
    try:
        for path in sorted(folder.glob("*.jpg")):
            writer.write(cv2.imread(str(path)))
    finally:
        writer.release()
    overrides = {
        "model": str(SAM3_CHECKPOINT),
        "task": "segment",
        "mode": "predict",
        "device": "cpu",
        "imgsz": 392,
        "conf": threshold,
        "save": False,
        "verbose": False,
    }
    inputs = (
        {"text": [text]} if prompt_mode == "text" else sam3_prompts(prompts)
    )
    if prompt_mode == "prompt":
        from ultralytics.models.sam.build_sam3 import build_interactive_sam3
        from ultralytics.models.sam.predict import SAM3VideoPredictor

        predictor = SAM3VideoPredictor(overrides=overrides)
        model = build_interactive_sam3(str(SAM3_CHECKPOINT))
        model.set_binarize(True)
        predictor.setup_model(model=model)
        torch.set_num_threads(4)
        for result in predictor(source=source, stream=True, **inputs):
            yield (
                []
                if result.masks is None
                else [(1, result.masks.data[0].cpu().numpy() > 0)]
            )
        return

    predictor = SAM3VideoSemanticPredictor(
        score_threshold_detection=threshold, overrides=overrides
    )
    predictor.setup_model()
    torch.set_num_threads(4)
    stream = predictor(source=source, stream=True, **inputs)
    locked_ids = None
    for index, result in enumerate(stream):
        if index == 0 and strategy == "locked":
            # Only objects from frame zero can continue as tracks.
            predictor.new_det_thresh = float("inf")
            if result.masks is None or not len(result.masks.data):
                yield from ([] for _ in folder.glob("*.jpg"))
                return
            # The tracker bypasses new_det_thresh when all tracks disappear.
            locked_ids = set(map(int, result.boxes.id))
        if result.masks is None:
            yield []
            continue
        yield [
            (int(i), mask.cpu().numpy() > 0)
            for i, mask in zip(result.boxes.id, result.masks.data)
            if locked_ids is None or int(i) in locked_ids
        ]


def main(folder):
    """Reads a video job and writes the encoded masks in frame order."""
    request = json.loads((folder / "request.json").read_text())
    with torch.inference_mode():
        if request["model"] == "sam3":
            frames = sam3_frames(
                folder,
                request["text"],
                request["size"],
                request["strategy"],
                request["threshold"],
                request.get("prompt_mode", "text"),
                request.get("prompts"),
            )
        else:
            frames = sam2_frames(
                folder, request["prompts"], MODELS[request["model"]]
            )
        output = []
        for objects in frames:
            masks = []
            for obj_id, mask in objects:
                record = encode_mask(mask, 0, obj_id)
                if record:
                    masks.append(
                        {key: record[key] for key in ("id", "box", "png")}
                    )
            output.append(masks)
        (folder / "result.json").write_text(json.dumps(output))


if __name__ == "__main__":
    torch.set_num_threads(4)
    main(Path.cwd())
