# Vision Workbench

A local visual workspace for object detection, visual relationship analysis, image segmentation, video object tracking, and annotation export. It brings **YOLOE**, **RelateAnything**, **Segment Anything (SAM)**, **SAM 2**, **SAM 3**, and **DINOv3 with EoMT** into a browser-based interface backed by a local FastAPI service.

Images and sampled video frames are processed locally. The application downloads model files separately and runs inference on your machine.

## Workspaces

| Workspace | Capabilities | Models |
| --- | --- | --- |
| Detect Anything | Text prompts, visual prompts, prompt-free detection, image and sampled-video analysis | YOLOE v8 / 11, S / M / L |
| Relate Anything | Automatic entity discovery, subject–predicate–object relationships, manual review and evidence export | YOLOE + RelSGG ONNX |
| Segment Anything | Foreground/background points, box prompts, automatic masks, text-prompted instance masks, video tracking, transparent cutouts, panoptic, semantic and instance segmentation | SAM ViT-B / SAM 2.1 Hiera Tiny / SAM 3 / DINOv3 + EoMT |

Detection exports include annotated PNG, JSON, and YOLO / COCO bounding-box datasets. Relationship exports include the image, selected relationship visualization, predictions, and review decisions. Still-image segmentation exports include mask PNG, transparent cutout PNG, and JSON containing masks and prompts.

Confidence controls filter cached detection or relationship candidates without rerunning inference. Segmentation supports a full-image mask overview and interactive region highlighting. Each workspace offers an enlarged, read-only snapshot of the current image and its result overlays. Use the “放大查看” button above the image; close with Escape, the close button, or the backdrop. The interface currently uses Chinese labels.

### DINOv3 segmentation

Open **Segment Anything**, select **DINOv3 · EoMT** under 分割模型, then select the task under 分割模式. The shared viewer keeps the current image when switching models. Its API is `POST /api/eomt` (multipart fields `file` and `task`), with installation status at `GET /api/eomt/status`. The response includes the original dimensions, mask dimensions, category IDs and labels, and a transparent PNG for each region. Instance masks can overlap. The viewer aligns them with the original image and supports selecting individual regions.

| Task | Official EoMT checkpoint | Output |
| --- | --- | --- |
| `panoptic` | COCO EoMT-S, 640 px | 133 categories, individual objects and merged background classes |
| `semantic` | ADE20K EoMT-L, 512 px | 150 classes, one category per pixel |
| `instance` | COCO EoMT-L, 640 px | Individual masks for 80 object categories, score ≥ 0.5 |

This CPU implementation fits the long image edge to the model size and pads the short edge. It returns masks at the unpadded inference resolution. Semantic mode uses a single pass rather than the upstream multi-crop benchmark protocol.

Run `./setup-eomt.command` to install the pinned [EoMT inference source](https://github.com/tue-mps/eomt/tree/aa017c34afbe023de9462b17ae6067b52fef9867), a separate Python 3.11 environment and the [official task deltas](https://github.com/tue-mps/eomt/blob/master/model_zoo/dinov3.md). Obtain access to both Meta backbones ([Small](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m), [Large](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m)). The downloader uses your local Hugging Face CLI login or `HF_TOKEN`. Alternatively, put each authorized `config.json` and `model.safetensors` in `models/eomt/<backbone-repository-name>/` before running setup. The worker loads weights locally. COCO labels follow [Hugging Face label-files](https://huggingface.co/datasets/huggingface/label-files/blob/main/coco-panoptic-id2label.json), and ADE20K names follow the [150-class config](https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512/blob/main/config.json).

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

### Image segmentation and video tracking

| Model ID | Model and checkpoint | Modes available in this workbench | Official sources |
| --- | --- | --- | --- |
| `sam-vit-b` (default) | SAM ViT-B · `sam_vit_b_01ec64.pth` | Positive and negative points, box prompts, automatic masks | [Meta repository and checkpoints](https://github.com/facebookresearch/segment-anything#model-checkpoints) |
| `sam2.1-tiny` | SAM 2.1 Hiera Tiny · `sam2.1_hiera_tiny.pt` | Positive and negative points, box prompts, automatic masks, single-target video tracking | [Meta repository](https://github.com/facebookresearch/sam2) · [Model card](https://huggingface.co/facebook/sam2.1-hiera-tiny) |
| `sam3` | SAM 3 · `sam3.pt` | Automatic image masks, English text prompts and multi-object video tracking | [Meta repository](https://github.com/facebookresearch/sam3) · [Gated checkpoint](https://huggingface.co/facebook/sam3) |

### Try the same image across models

Open [Segment Anything](http://127.0.0.1:8765/segment.html) after starting the server. Select `truck.jpg` under **官方示例** and switch models without reloading the image.

- For a specific region, choose SAM ViT-B or SAM 2.1 Tiny and click or draw a box. With SAM 3, choose **概念分割** and enter `truck`.
- For an overview, choose **自动分割 · 整张图像** with any SAM model. Select a mask to highlight it and enable PNG and JSON export. Automatic masks may overlap and have no category names.
- For category labels, select **DINOv3 · EoMT** and choose a [segmentation task](#dinov3-segmentation).

### Track objects in a video

Choose **视频跟踪分割** with SAM 2.1 Tiny or SAM 3. Load `bedroom.mp4` or `dancers.mp4`, or import a browser-decodable video. The bundled clips are silent previews sampled from official examples. See [sample sources](THIRD_PARTY_NOTICES.md).

| Model and strategy | How to start | What happens later |
| --- | --- | --- |
| SAM 2.1 Tiny · 首帧锁定跟踪 | On the first frame, combine positive points (保留目标点), negative points (排除区域点) and one box (矩形框) to describe a single target | Follows that target only. The cyan mask and outline mark the selected region. |
| SAM 3 · 首帧锁定跟踪 (default) | Enter an English description such as `people in purple` | Keeps only IDs matched in the first frame. An ID can reappear after an absence. |
| SAM 3 · 动态概念跟踪 | Enter a concept such as `person` | Searches each frame and can assign IDs to people who enter later. |

Click **开始跟踪** to run inference. Play the result or use the frame slider to inspect individual masks. At 0% overlay opacity, only the ID labels remain visible. Changing the SAM 3 detection threshold (0.05–0.95, default 0.50) requires another run. Higher thresholds can reduce false matches but may miss targets.

The browser samples the first six seconds at two frames per second, with a maximum long edge of 640 pixels. Only sampled images go to the local server. SAM 3 uses the Ultralytics semantic video tracker at 392 pixels. CPU inference can take several minutes. Fast movement and occlusion can cause missed targets or ID changes.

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
./setup-eomt.command     # Optional: DINOv3 + EoMT (requires backbone access)
```

Allow several GB of disk space for the Python environment and model weights. Additional YOLOE and supported RelSGG models download on first use. Prompt-free detection builds and caches embeddings for the upstream 4,585-class RAM vocabulary.

SAM 2's upstream requirements are newer than this project's validated legacy environment. The CPU image and short-video paths have been tested locally with Python 3.9 / PyTorch 2.2.2. Training and CUDA extensions are untested. The SAM 2 setup script installs auxiliary dependencies under `vendor/sam2-deps/` without upgrading PyTorch.

For SAM 3, place the authorized [Meta checkpoint](https://huggingface.co/facebook/sam3) at `models/sam3.pt`. Select SAM 3 in Segment Anything, load the truck example, enter `truck`, and start segmentation. Choose **自动分割 · 整张图像** to run the SAM 3 interactive predictor with an 8 × 8 grid of points and no text. It returns up to 40 unlabeled masks, which can overlap or omit small objects. The image CPU worker uses Ultralytics 8.4.50 with the project’s PyTorch 2.2.2, OpenCLIP tokenizer, 644-pixel inference size, and a 0.5 confidence threshold. Each request starts a fresh worker and includes model load time.

### 3. Run

```sh
./start.command
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765). Keep the terminal running; press Ctrl+C to stop. The server binds to localhost by default.

## Usage notes and limitations

- Import a local image or use a bundled example. Detect Anything and the SAM 2 and SAM 3 video modes also accept browser-decodable video such as H.264 MP4.
- Detect Anything samples frames at 0.5-second intervals and waits for inference. It is not real-time streaming or multi-object tracking.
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
segment.py                 SAM image and video routes
sam_video_infer.py         Isolated SAM 2 and SAM 3 video tracking
sam3_infer.py              Isolated SAM 3 text and automatic mask worker
eomt_api.py                DINOv3 task routes and installation status
eomt_catalog.py            Backbone and task checkpoint definitions
eomt_infer.py              Isolated EoMT inference worker
eomt_data/                 COCO and ADE20K category labels
web/                       Browser interface, exports, and example images and clips
tests/                     Frontend regression and Python tests
vendor/yoloe/              YOLOE submodule, including its bundled dependencies
vendor/relate-anything/    RelateAnything submodule
vendor/segment-anything/    SAM submodule
vendor/sam2/                SAM 2 submodule
setup*.command             Installation scripts
start.command              Local launcher
```

Model weights, local environments, generated results, and downloaded SAM 2, SAM 3 and EoMT dependencies are excluded from the main repository. Local example images and video previews are retained to support the UI and tests. See [third-party notices](THIRD_PARTY_NOTICES.md) for sources and licenses.

## Development and verification

Checks that do not load large models:

```sh
node --test tests/*.cjs
.venv/bin/python -m unittest discover -s tests -p 'test_segment*.py'
# After running setup-eomt.command
.venv-eomt/bin/python -m unittest discover -s tests -p test_eomt.py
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

Built on [YOLOE](https://github.com/THU-MIG/yoloe), [RelateAnything](https://github.com/Maelic/RelateAnything), [SAM](https://github.com/facebookresearch/segment-anything), [SAM 2](https://github.com/facebookresearch/sam2), [SAM 3](https://github.com/facebookresearch/sam3), [DINOv3](https://github.com/facebookresearch/dinov3), and [EoMT](https://github.com/tue-mps/eomt), with CLIP, MobileCLIP, and JSZip.

Third-party code, model weights, and example media remain subject to their respective licenses and terms. Using submodules does not change those obligations. See each upstream repository and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
