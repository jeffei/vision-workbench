# Vision Workbench

A local visual workspace for object detection, visual relationship analysis, image segmentation, and annotation export. It brings **YOLOE**, **RelateAnything**, **Segment Anything (SAM)**, **SAM 2**, and **SAM 3** into a browser-based interface backed by a local FastAPI service.

Images are processed on the local machine. Model files are downloaded separately when needed; the application does not send images to external inference APIs.

## Workspaces

| Workspace | Capabilities | Models |
| --- | --- | --- |
| Detect Anything | Text prompts, visual prompts, prompt-free detection, image and sampled-video analysis | YOLOE v8 / 11, S / M / L |
| Relate Anything | Automatic entity discovery, subject–predicate–object relationships, manual review and evidence export | YOLOE + RelSGG ONNX |
| Segment Anything | Foreground/background points, box prompts, automatic masks, text-prompted instance masks, transparent cutouts | SAM ViT-B / SAM 2.1 Hiera Tiny / SAM 3 |

Detection exports include annotated PNG, JSON, and YOLO / COCO bounding-box datasets. Relationship exports include the image, selected relationship visualization, predictions, and review decisions. Segmentation exports include mask PNG, transparent cutout PNG, and JSON containing masks and prompts.

Confidence controls filter cached detection or relationship candidates without rerunning inference. Segmentation supports a full-image mask overview and interactive region highlighting. Each workspace offers an enlarged, read-only snapshot of the current image and its result overlays. Use the “放大查看” button above the image; close with Escape, the close button, or the backdrop. The interface currently uses Chinese labels.

## Model catalog

### Object detection

Detect Anything offers six [YOLOE](https://github.com/THU-MIG/yoloe) variants. The selected prompt mode determines which checkpoint the backend loads. Relate Anything also uses the prompt-free checkpoint to find entities before predicting their relationships.

| Model ID | Text and visual prompts | Prompt-free detection |
| --- | --- | --- |
| `yoloe-v8s` (default) | [yoloe-v8s-seg.pt](https://huggingface.co/jameslahm/yoloe/blob/main/yoloe-v8s-seg.pt) | [yoloe-v8s-seg-pf.pt](https://huggingface.co/jameslahm/yoloe/blob/main/yoloe-v8s-seg-pf.pt) |
| `yoloe-v8m` | [yoloe-v8m-seg.pt](https://huggingface.co/jameslahm/yoloe/blob/main/yoloe-v8m-seg.pt) | [yoloe-v8m-seg-pf.pt](https://huggingface.co/jameslahm/yoloe/blob/main/yoloe-v8m-seg-pf.pt) |
| `yoloe-v8l` | [yoloe-v8l-seg.pt](https://huggingface.co/jameslahm/yoloe/blob/main/yoloe-v8l-seg.pt) | [yoloe-v8l-seg-pf.pt](https://huggingface.co/jameslahm/yoloe/blob/main/yoloe-v8l-seg-pf.pt) |
| `yoloe-11s` | [yoloe-11s-seg.pt](https://huggingface.co/jameslahm/yoloe/blob/main/yoloe-11s-seg.pt) | [yoloe-11s-seg-pf.pt](https://huggingface.co/jameslahm/yoloe/blob/main/yoloe-11s-seg-pf.pt) |
| `yoloe-11m` | [yoloe-11m-seg.pt](https://huggingface.co/jameslahm/yoloe/blob/main/yoloe-11m-seg.pt) | [yoloe-11m-seg-pf.pt](https://huggingface.co/jameslahm/yoloe/blob/main/yoloe-11m-seg-pf.pt) |
| `yoloe-11l` | [yoloe-11l-seg.pt](https://huggingface.co/jameslahm/yoloe/blob/main/yoloe-11l-seg.pt) | [yoloe-11l-seg-pf.pt](https://huggingface.co/jameslahm/yoloe/blob/main/yoloe-11l-seg-pf.pt) |

YOLOE uses Apple's **MobileCLIP-B (LT)** text encoder to turn class names into embeddings. The setup script downloads `mobileclip_blt.pt`. [Official MobileCLIP repository](https://github.com/apple/ml-mobileclip)

### Visual relationship analysis

After YOLOE detects entities, the selected RelSGG model scores subject–predicate–object relationships. Five models are enabled in the workbench's ONNX runtime. [Official RelateAnything repository](https://github.com/Maelic/RelateAnything)

| Model ID | Backbone | Official model card |
| --- | --- | --- |
| `relsgg-vits16plus` (default) | ViT-S/16+ | [Model card](https://huggingface.co/maelic/relsgg-vits16plus) |
| `relsgg-convnext-tiny` | ConvNeXt-Tiny | [Model card](https://huggingface.co/maelic/relsgg-convnext-tiny) |
| `relsgg-convnext-small` | ConvNeXt-Small | [Model card](https://huggingface.co/maelic/relsgg-convnext-small) |
| `relsgg-convnext-base` | ConvNeXt-Base | [Model card](https://huggingface.co/maelic/relsgg-convnext-base) |
| `relsgg-convnext-large` | ConvNeXt-Large | [Model card](https://huggingface.co/maelic/relsgg-convnext-large) |

Two additional entries appear in the catalog with local ONNX inference disabled: [relsgg-vits16](https://huggingface.co/maelic/relsgg-vits16) and [relsgg-vitb16](https://huggingface.co/maelic/relsgg-vitb16).

### Image segmentation

| Model ID | Model and checkpoint | Modes available in this workbench | Official sources |
| --- | --- | --- | --- |
| `sam-vit-b` (default) | SAM ViT-B · `sam_vit_b_01ec64.pth` | Positive and negative points, box prompts, automatic masks | [Meta repository and checkpoints](https://github.com/facebookresearch/segment-anything#model-checkpoints) |
| `sam2.1-tiny` | SAM 2.1 Hiera Tiny · `sam2.1_hiera_tiny.pt` | Positive and negative points, box prompts, automatic masks | [Meta repository](https://github.com/facebookresearch/sam2) · [Model card](https://huggingface.co/facebook/sam2.1-hiera-tiny) |
| `sam3` | SAM 3 · `sam3.pt` | English text prompts for matching instances in a still image | [Meta repository](https://github.com/facebookresearch/sam3) · [Gated checkpoint](https://huggingface.co/facebook/sam3) |

## Potential business applications

These are directions for further development, not validated industry solutions:

| Business scenario | How these capabilities could help | Additional work required |
| --- | --- | --- |
| Dataset preparation | Generate candidate boxes and masks, review results, export training annotations | Annotation QA, dataset versioning, strict train/validation splits |
| Retail and merchandising | Explore product discovery, shelf imagery, and person–object interactions | Domain data, small-object evaluation, product identity matching |
| Industrial and facility inspection | Locate equipment and isolate regions for inspection | Defect-specific models, acceptance criteria, field validation |
| Warehousing and logistics | Identify packages, handling equipment, and candidate handling relationships | Tracking, business-system integration, site-specific evaluation |
| Property and campus operations | Review images of shared spaces and identify objects or interactions | Camera integration, temporal rules, access controls, privacy safeguards |
| E-commerce and content production | Create product cutouts and editable region masks | Batch processing, edge-quality review, content-management integration |

A detected helmet, person, or relationship does not by itself establish a safety violation. Operational decisions require validated rules, context, and human review.

## Quick start

### 1. Clone with dependencies

Third-party source repositories are pinned as **Git submodules**. The main repository stores their URLs and commit references instead of copying their source trees.

```sh
git clone --recurse-submodules https://github.com/jeffei/vision-workbench.git
cd vision-workbench
```

For an existing checkout:

```sh
git submodule update --init --recursive
```

GitHub's source ZIP does not contain submodule contents. Use Git to obtain a working checkout. Submodules reduce duplication in this repository; they still download their upstream files locally.

### 2. Install

The provided `.command` scripts target **macOS with zsh**. The previously validated environment is Intel macOS, Python 3.9.6, PyTorch 2.2.2, and CPU inference. Other platforms and fresh installations have not been fully validated. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and a compatible Python interpreter first.

```sh
./setup.command          # Base environment, YOLOE and MobileCLIP weights
./setup-relate.command   # Optional: default relationship model
./setup-segment.command  # Optional: SAM ViT-B weights
./setup-sam2.command     # Optional: SAM 2.1 Tiny weights and dependencies
./setup-sam3.command     # Optional: isolated SAM 3 CPU runtime
```

Allow several GB of disk space for the Python environment and model weights. Additional YOLOE and supported RelSGG models download on first use. Prompt-free detection builds and caches embeddings for the upstream 4,585-class RAM vocabulary.

SAM 2's upstream requirements are newer than this project's validated legacy environment. Its CPU image path has been tested locally with Python 3.9 / PyTorch 2.2.2; this does not establish compatibility for video, training, or CUDA extensions. The SAM 2 setup script installs auxiliary dependencies under `vendor/sam2-deps/` without upgrading PyTorch.

For SAM 3, place the authorized [Meta checkpoint](https://huggingface.co/facebook/sam3) at `models/sam3.pt`. Select SAM 3 in Segment Anything, load the truck example, enter `truck`, and start segmentation. The CPU worker uses Ultralytics 8.4.50 with the project’s PyTorch 2.2.2, OpenCLIP tokenizer, 644-pixel inference size, and a 0.5 confidence threshold. Each request starts a fresh worker and includes model load time.

### 3. Run

```sh
./start.command
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765). Keep the terminal running; press Ctrl+C to stop. The server binds to localhost by default.

## Usage notes and limitations

- Import a local image or use a bundled example. Detection also accepts browser-decodable video; H.264 MP4 is recommended.
- Video analysis samples frames at 0.5-second intervals and waits for inference. It is not real-time streaming or multi-object tracking.
- Text prompts use English class names. Visual prompts support boxes and freehand regions on the current image or a separate reference image.
- Relationship analysis operates on images, considers at most 32 detected entities, and displays at most 24 relationships after filtering. Predicate names remain in the model's original vocabulary.
- Segmentation accepts images up to 20 MB; the browser resizes to a maximum side of 1,600 pixels. Automatic segmentation uses a CPU-oriented grid and retains at most 40 masks. Masks do not automatically receive semantic labels.
- Models share an inference lock. First model loading, vocabulary preparation, and CPU segmentation may take time.
- Predictions are candidate annotations, not ground truth. Review them before training or business use.
- Export results before switching inputs or refreshing the page. Review decisions are not persisted across sessions.
- This is a local demo, without production authentication, camera/RTSP ingestion, alert rules, or production deployment infrastructure.

## Repository layout

```text
server.py                  FastAPI entry point and YOLOE detection
relation.py                RelSGG model management and relationship inference
segment.py                 SAM / SAM 2 / SAM 3 image segmentation
sam3_infer.py              Isolated SAM 3 text-prompt worker
web/                       Browser interface, exports, and example images
tests/                     Frontend regression and Python tests
vendor/yoloe/              YOLOE submodule, including its bundled dependencies
vendor/relate-anything/    RelateAnything submodule
vendor/segment-anything/    SAM submodule
vendor/sam2/                SAM 2 submodule
setup*.command             Installation scripts
start.command              Local launcher
```

Model weights, local environments, generated results, and downloaded SAM 2 and SAM 3 dependencies are excluded from the main repository. Local example images are retained to support the UI and tests. See [third-party notices](THIRD_PARTY_NOTICES.md) for sources and licenses.

## Development and verification

Checks that do not load large models:

```sh
node --test tests/*.cjs
.venv/bin/python -m unittest discover -s tests -p test_segment.py
```

Integration tests require a running local server and prepared model weights. They can trigger additional downloads and lengthy CPU inference:

```sh
.venv/bin/python -m unittest discover -s tests -p test_api.py
.venv/bin/python -m unittest discover -s tests -p test_relation.py
```

Submodules are pinned for reproducibility. After pulling changes to this project, run `git submodule update --init --recursive`. Upgrade dependency commits deliberately and rerun validation; do not automatically follow upstream branch tips.

If upgrading from the earlier `upstream/` layout, refresh the editable Python installations after updating the submodules:

```sh
uv pip install --python .venv/bin/python --no-deps --no-build-isolation -e ./vendor/yoloe -e ./vendor/yoloe/third_party/CLIP -e ./vendor/yoloe/third_party/ml-mobileclip
```

## Acknowledgements and licensing

Built on [YOLOE](https://github.com/THU-MIG/yoloe), [RelateAnything](https://github.com/Maelic/RelateAnything), [SAM](https://github.com/facebookresearch/segment-anything), [SAM 2](https://github.com/facebookresearch/sam2), and [SAM 3](https://github.com/facebookresearch/sam3), with CLIP, MobileCLIP, and JSZip.

Third-party code, model weights, and example images remain subject to their respective licenses and terms. Using submodules does not change those obligations. See each upstream repository and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
