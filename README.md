# Vision Workbench

A local visual workspace for object detection, visual relationship analysis, image segmentation, video object tracking, and annotation export. It brings **YOLOE-v8/11/26**, **WeDetect**, **RelateAnything**, **Segment Anything (SAM)**, **SAM 2**, **SAM 3**, and **DINOv3 with EoMT** into a browser-based interface backed by a local FastAPI service.

Images and sampled video frames are processed locally. The application downloads model files separately and runs inference on your machine.

## Workspaces

| Workspace | Capabilities | Models |
| --- | --- | --- |
| Detect Anything | Class names, visual prompts, referring expressions and prompt-free detection on images and sampled video frames | YOLOE-v8 and YOLOE-11 (S/M/L), YOLOE-26 (N/S/M/L/X), WeDetect (Tiny/Base/Large), WeDetect-Ref-2B |
| Relate Anything | Automatic entity discovery, subject–predicate–object relationships, manual review and evidence export | YOLOE-v8/11/26 or WeDetect-Uni + RelSGG (ONNX or PyTorch) |
| Segment Anything | Foreground/background points, box prompts, automatic masks, text and visual exemplar prompts, video tracking, transparent cutouts, panoptic, semantic and instance segmentation | SAM ViT-B/L/H / SAM 2.1 Tiny/Small/Base+/Large / SAM 3 / DINOv3 + EoMT |

Detection exports include annotated PNG, JSON, and YOLO / COCO bounding-box datasets. Relationship exports include the image, selected relationship visualization, predictions, and review decisions. Still-image segmentation exports include mask PNG, transparent cutout PNG, and JSON containing masks and prompts. The result list can be sorted by descending area or score (estimated IoU or confidence). Unscored tasks offer model order instead of score. Sorting keeps mask IDs, selection and exports unchanged. The overlay draws larger regions first so small masks remain visible. JSON uses the same IDs and colors, with `source_id` retaining the original model result ID. Point and box prompts initially select the highest-scoring candidate even when it is smaller.

Confidence controls filter cached detection or relationship candidates without rerunning inference. Segmentation supports a full-image mask overview and interactive region highlighting. Each workspace offers an enlarged, read-only snapshot of the current image and its result overlays. Use the “放大查看” button above the image; close with Escape, the close button, or the backdrop. The interface currently uses Chinese labels.

### DINOv3 segmentation

Open **Segment Anything**, select **DINOv3 · EoMT** under 分割模型, then select the task under 分割模式. The shared viewer keeps the current image when switching models. Its API is `POST /api/eomt` (multipart fields `file` and `task`), with installation status at `GET /api/eomt/status`. The response includes the original dimensions, mask dimensions, category IDs and labels, and a transparent PNG for each region. Instance masks can overlap. The viewer aligns them with the original image and supports selecting individual regions.

| Task | Official EoMT checkpoint | Output |
| --- | --- | --- |
| `panoptic` | COCO EoMT-S, 640 px | 133 categories, individual objects and merged background classes |
| `semantic` | ADE20K EoMT-L, 512 px | 150 classes, one category per pixel |
| `instance` | COCO EoMT-L, 640 px | Individual masks for 80 object categories, adjustable minimum score (default 0.5) |

This CPU implementation fits the long image edge to the model size and pads the short edge. It returns masks at the unpadded inference resolution. Semantic mode uses a single pass rather than the upstream multi-crop benchmark protocol.

Run `./setup-eomt.command` to install the pinned [EoMT inference source](https://github.com/tue-mps/eomt/tree/aa017c34afbe023de9462b17ae6067b52fef9867), a separate Python 3.11 environment and the [official task deltas](https://github.com/tue-mps/eomt/blob/master/model_zoo/dinov3.md). Obtain access to both Meta backbones ([Small](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m), [Large](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m)). The downloader uses your local Hugging Face CLI login or `HF_TOKEN`. Alternatively, put each authorized `config.json` and `model.safetensors` in `models/eomt/<backbone-repository-name>/` before running setup. The worker loads weights locally. COCO labels follow [Hugging Face label-files](https://huggingface.co/datasets/huggingface/label-files/blob/main/coco-panoptic-id2label.json), and ADE20K names follow the [150-class config](https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512/blob/main/config.json).

## Model catalog

### Object detection

Detect Anything defaults to **YOLOE-v8-S**. The original [THU-MIG YOLOE-v8 and YOLOE-11](https://github.com/THU-MIG/yoloe) models are available in both detection and relationship analysis. Run `./setup-detection.command` once to enable YOLOE-26 and WeDetect.

- **[YOLOE-26](https://docs.ultralytics.com/models/yoloe/)** (N/S/M/L/X) accepts English class names, boxes and hand-drawn contours. Text and visual prompts share a checkpoint. Text also uses the shared `mobileclip2_b.ts` encoder. Prompt-free detection uses a separate PF checkpoint.
- **[WeDetect](https://github.com/WeChatCV/WeDetect)** (Tiny/Base/Large) takes Chinese names such as `人，公共汽车`. Base and Large also support [WeDetect-Anything](https://github.com/WeChatCV/WeDetect/tree/main/wedetect_anything), which matches Uni proposals against 4,585 Chinese entries. Tiny only supports text. The interface remembers separate English and Chinese inputs when switching detectors.
- **[WeDetect-Ref-2B](https://huggingface.co/fushh7/WeDetect-Ref-2B)** accepts one Chinese or English description. WeDetect-Base-Uni proposes up to 100 regions, then the Ref model scores each region against the description. This mode is available only in Detect Anything.

All detectors return boxes in original image coordinates. The model name in the results, JSON and training archive identifies the actual variant, including the `-PF` or `-Uni` suffix. Export before switching detectors or prompt modes because either change clears the current annotations.

| Model ID | Prompted checkpoint | Prompt-free detection |
| --- | --- | --- |
| `yoloe-v8s` (default) | [yoloe-v8s-seg.pt](https://huggingface.co/jameslahm/yoloe/blob/main/yoloe-v8s-seg.pt) | [yoloe-v8s-seg-pf.pt](https://huggingface.co/jameslahm/yoloe/blob/main/yoloe-v8s-seg-pf.pt) |
| `yoloe-v8m` | [yoloe-v8m-seg.pt](https://huggingface.co/jameslahm/yoloe/blob/main/yoloe-v8m-seg.pt) | [yoloe-v8m-seg-pf.pt](https://huggingface.co/jameslahm/yoloe/blob/main/yoloe-v8m-seg-pf.pt) |
| `yoloe-v8l` | [yoloe-v8l-seg.pt](https://huggingface.co/jameslahm/yoloe/blob/main/yoloe-v8l-seg.pt) | [yoloe-v8l-seg-pf.pt](https://huggingface.co/jameslahm/yoloe/blob/main/yoloe-v8l-seg-pf.pt) |
| `yoloe-11s` | [yoloe-11s-seg.pt](https://huggingface.co/jameslahm/yoloe/blob/main/yoloe-11s-seg.pt) | [yoloe-11s-seg-pf.pt](https://huggingface.co/jameslahm/yoloe/blob/main/yoloe-11s-seg-pf.pt) |
| `yoloe-11m` | [yoloe-11m-seg.pt](https://huggingface.co/jameslahm/yoloe/blob/main/yoloe-11m-seg.pt) | [yoloe-11m-seg-pf.pt](https://huggingface.co/jameslahm/yoloe/blob/main/yoloe-11m-seg-pf.pt) |
| `yoloe-11l` | [yoloe-11l-seg.pt](https://huggingface.co/jameslahm/yoloe/blob/main/yoloe-11l-seg.pt) | [yoloe-11l-seg-pf.pt](https://huggingface.co/jameslahm/yoloe/blob/main/yoloe-11l-seg-pf.pt) |
| `yoloe-26n` | [yoloe-26n-seg.pt](https://github.com/ultralytics/assets/releases/download/v8.4.0/yoloe-26n-seg.pt) | [yoloe-26n-seg-pf.pt](https://github.com/ultralytics/assets/releases/download/v8.4.0/yoloe-26n-seg-pf.pt) |
| `yoloe-26s` | [yoloe-26s-seg.pt](https://github.com/ultralytics/assets/releases/download/v8.4.0/yoloe-26s-seg.pt) | [yoloe-26s-seg-pf.pt](https://github.com/ultralytics/assets/releases/download/v8.4.0/yoloe-26s-seg-pf.pt) |
| `yoloe-26m` | [yoloe-26m-seg.pt](https://github.com/ultralytics/assets/releases/download/v8.4.0/yoloe-26m-seg.pt) | [yoloe-26m-seg-pf.pt](https://github.com/ultralytics/assets/releases/download/v8.4.0/yoloe-26m-seg-pf.pt) |
| `yoloe-26l` | [yoloe-26l-seg.pt](https://github.com/ultralytics/assets/releases/download/v8.4.0/yoloe-26l-seg.pt) | [yoloe-26l-seg-pf.pt](https://github.com/ultralytics/assets/releases/download/v8.4.0/yoloe-26l-seg-pf.pt) |
| `yoloe-26x` | [yoloe-26x-seg.pt](https://github.com/ultralytics/assets/releases/download/v8.4.0/yoloe-26x-seg.pt) | [yoloe-26x-seg-pf.pt](https://github.com/ultralytics/assets/releases/download/v8.4.0/yoloe-26x-seg-pf.pt) |
| `wedetect-tiny` | [wedetect_tiny.pth](https://huggingface.co/fushh7/WeDetect/blob/main/wedetect_tiny.pth) (text only) | — |
| `wedetect-base` | [wedetect_base.pth](https://huggingface.co/fushh7/WeDetect/blob/main/wedetect_base.pth) (text only) | [wedetect_base_uni.pth](https://huggingface.co/fushh7/WeDetect/blob/main/wedetect_base_uni.pth) |
| `wedetect-large` | [wedetect_large.pth](https://huggingface.co/fushh7/WeDetect/blob/main/wedetect_large.pth) (text only) | [wedetect_large_uni.pth](https://huggingface.co/fushh7/WeDetect/blob/main/wedetect_large_uni.pth) |
| `wedetect-ref-2b` | [WeDetect-Ref-2B](https://huggingface.co/fushh7/WeDetect-Ref-2B/tree/d79695fa03293cd815a6c52343d41a6fb29e65e1) + [WeDetect-Base-Uni](https://huggingface.co/fushh7/WeDetect/blob/main/wedetect_base_uni.pth) | — |

YOLOE-v8 and YOLOE-11 use Apple's **MobileCLIP-B (LT)** text encoder to turn class names into embeddings. The workbench loads `models/mobileclip_blt.pt` directly, independent of the server's working directory. [Official MobileCLIP repository](https://github.com/apple/ml-mobileclip)

#### Locating an object by description

1. Run `./setup-detection.command` once, including when upgrading an existing WeDetect installation. Select **WeDetect-Ref-2B** in Detect Anything. The prompt mode switches to **指代表达**.
2. Choose `bus.jpg` and try `公交车前，穿黑色外套、戴墨镜的男人`, or choose `bedroom.jpg` and try `the alarm clock on the right side of the bed`. Each bundled example supplies an editable description.
3. Click **开始检测**. The workbench uses the [official threshold-based scoring path](https://github.com/WeChatCV/WeDetect/blob/42c34c6742a22f26280bb0e59f95a701baee1a32/infer_wedetect_ref.py). Multiple boxes can match one description, including parts of the same object. On the bus example, try a threshold of **0.60** to isolate the highest-scoring person. JSON and dataset exports retain the whole description as one label.

For harder examples, select one of the five filenames in the table below. Each pairs an original COCO image with the English expression from the [authors' RefCOCOg validation annotations](https://huggingface.co/datasets/fushh7/eval_refcoco/blob/e985a601e6889b60dad0e112fc350c4c8f9799b2/refcocog_validation.json). The note below the image gives a Chinese summary and a suggested threshold. Selecting an example keeps the current model and slider value.

| Example | Target | Reference box (XYXY, pixels) | Suggested threshold | Top box IoU |
| --- | --- | --- | ---: | ---: |
| `backpack.jpg` | The blue backpack worn by the cyclist in a green hoodie | 525.00, 189.44, 640.00, 405.90 | 0.25 | 0.872 |
| `zebras.jpg` | The grazing zebra on the right with no animal beside it | 447.64, 194.16, 632.09, 366.74 | 0.25 | 0.914 |
| `skaters.jpg` | The skater using a phone and holding a skateboard | 353.60, 151.34, 592.91, 524.00 | 0.70 | 0.892 |
| `giraffes.jpg` | The giraffe with two others on its left and one on its right | 412.70, 66.06, 503.70, 344.84 | 0.30 | 0.978 |
| `bears.jpg` | The small bear with a pink bow on the larger bear's lap | 211.50, 164.72, 312.73, 307.05 | 0.60 | 0.900 |

IoU measures overlap between the highest-scoring prediction and the reference box. These are local CPU results on selected examples. See [image credits, usage restrictions and annotation IDs](THIRD_PARTY_NOTICES.md#保留图片) before reusing the images.

The first run downloads about **5.39 GB** to `models/wedetect/ref-2b/` and reuses `models/wedetect/wedetect_base_uni.pth` (another 434 MB if missing). The CPU worker reads memory-mapped weights and converts linear layers to FP32 as needed. It limits the Ref image input to about 262,144 pixels to bound memory use, which can affect small targets. Expect tens of seconds per image on an Intel Mac.

The multipart API accepts one `query` of up to 256 characters. Commas are part of the description.

```sh
curl -sS http://127.0.0.1:8765/api/detect \
  -F file=@web/assets/street.jpg -F model_id=wedetect-ref-2b \
  -F prompt_mode=ref -F 'query=公交车前，穿黑色外套、戴墨镜的男人' -F confidence=0.60
```

### Visual relationship analysis

Relate Anything accepts the 13 detectors that support automatic entity discovery. Choose any YOLOE-v8/11/26 prompt-free model or WeDetect-Base-Uni / Large-Uni independently of the relationship model. WeDetect-Tiny requires text and remains available in Detect Anything. Both pages share the detector cache. A first analysis downloads only the selected detector's prompt-free weights and the selected relationship model if missing.

The [official online demo](https://maelic.github.io/RelateAnythingProject/demo/) supplies four additional scenes. Try `pigeons.jpg` to inspect feeding relationships or `chef.jpg` with WeDetect-Base-Uni to compare utensils and gloves. For every image, the workbench combines the 35 default predicates with the six [project demo actions](https://maelic.github.io/RelateAnythingProject/js/site.js) available in all seven local banks (`feeding`, `leading`, `pushing`, `climbing`, `cutting`, `petting`). The full list is returned in `predicates`. The default relationship threshold remains 0.56.

The selected RelSGG model scores subject–predicate–object relationships. Five models use ONNX Runtime. ViT-S/16 and ViT-B/16 load the official PyTorch checkpoints directly in an isolated CPU worker. All seven use their own predicate banks and confidence calibration. [Official RelateAnything repository](https://github.com/Maelic/RelateAnything)

| Model ID | Backbone | Official model card |
| --- | --- | --- |
| `relsgg-vits16` | ViT-S/16 | [Model card](https://huggingface.co/maelic/relsgg-vits16) |
| `relsgg-vits16plus` (default) | ViT-S/16+ | [Model card](https://huggingface.co/maelic/relsgg-vits16plus) |
| `relsgg-vitb16` | ViT-B/16 | [Model card](https://huggingface.co/maelic/relsgg-vitb16) |
| `relsgg-convnext-tiny` | ConvNeXt-Tiny | [Model card](https://huggingface.co/maelic/relsgg-convnext-tiny) |
| `relsgg-convnext-small` | ConvNeXt-Small | [Model card](https://huggingface.co/maelic/relsgg-convnext-small) |
| `relsgg-convnext-base` | ConvNeXt-Base | [Model card](https://huggingface.co/maelic/relsgg-convnext-base) |
| `relsgg-convnext-large` | ConvNeXt-Large | [Model card](https://huggingface.co/maelic/relsgg-convnext-large) |

Run `./setup-relate.command` to install the default model and the isolated Transformers dependencies. Selecting a PyTorch model for analysis downloads its `model.pth` on first use (229 MB for ViT-S/16, 499 MB for ViT-B/16). The worker verifies the pinned SHA-256 before loading a cached checkpoint from `models/relsgg/`. The model selector and exported `relation_backend` field identify the runtime.

### Image segmentation and video tracking

| Model ID | Model and checkpoint | Modes available in this workbench | Official sources |
| --- | --- | --- | --- |
| `sam-vit-b` (default) | SAM ViT-B · `sam_vit_b_01ec64.pth` | Positive and negative points, box prompts, automatic masks | [Meta repository and checkpoints](https://github.com/facebookresearch/segment-anything#model-checkpoints) |
| `sam-vit-l` | SAM ViT-L · `sam_vit_l_0b3195.pth` | Points, boxes and automatic masks | [Meta SAM](https://github.com/facebookresearch/segment-anything#model-checkpoints) |
| `sam-vit-h` | SAM ViT-H · `sam_vit_h_4b8939.pth` | Points, boxes and automatic masks | [Meta SAM](https://github.com/facebookresearch/segment-anything#model-checkpoints) |
| `sam2.1-tiny` | SAM 2.1 Tiny · `sam2.1_hiera_tiny.pt` | Points, boxes, automatic masks and single-target video tracking | [Meta model card](https://huggingface.co/facebook/sam2.1-hiera-tiny) |
| `sam2.1-small` | SAM 2.1 Small · `sam2.1_hiera_small.pt` | Points, boxes, automatic masks and single-target video tracking | [Meta model card](https://huggingface.co/facebook/sam2.1-hiera-small) |
| `sam2.1-base-plus` | SAM 2.1 Base+ · `sam2.1_hiera_base_plus.pt` | Points, boxes, automatic masks and single-target video tracking | [Meta model card](https://huggingface.co/facebook/sam2.1-hiera-base-plus) |
| `sam2.1-large` | SAM 2.1 Large · `sam2.1_hiera_large.pt` | Points, boxes, automatic masks and single-target video tracking | [Meta model card](https://huggingface.co/facebook/sam2.1-hiera-large) |
| `sam3` | SAM 3 · `sam3.pt` | Automatic masks, interactive points and boxes, text and visual exemplars, single- and multi-object tracking | [Meta repository](https://github.com/facebookresearch/sam3) · [Gated checkpoint](https://huggingface.co/facebook/sam3) |

SAM and SAM 2.1 download only the selected checkpoint on the first valid inference request. Downloads resume from `.part` files and must pass size and SHA-256 checks before use. Missing ViT-L (1.25 GB), ViT-H (2.56 GB) and SAM 2.1 Large (898 MB) require confirmation when you start segmentation or tracking. Canceling keeps the selected model and prompts without submitting a request. During a transfer the viewer shows the filename, percentage and total size, then the verification stage. For these downloads, API clients must send `confirm_download` equal to the selected `model_id` on `/api/segment` or `/api/segment/video`. Check `/api/segment/status` for `download_bytes` and `confirm_download` before submitting.

### Try the same image across models

Open [Segment Anything](http://127.0.0.1:8765/segment.html) after starting the server. The page opens with **SAM ViT-B**, **自动分割 · 整张图像** and `truck.jpg`. Choose any of the 18 images under **官方示例** and switch models without reloading the image. The [sample sources](THIRD_PARTY_NOTICES.md) include SAM, SAM 2, SAM 3, Ultralytics and DINOv3. The caption below the preview identifies the source independently of the selected model.

For a tested starting point, select an example, click **载入推荐配置** under the preview and then **开始分割**. Try `cups.jpg` for SAM 2.1 Tiny with the default automatic grid, `dogs.jpg` for SAM ViT-B with a box around the black dog, or `court.jpg`, `dancers.jpg` and `zidane.jpg` for SAM 3 with the text prompt `person`. The presets supply editable inputs. All masks are computed locally when you run segmentation.

- For a specific region, select **提示分割** on any SAM model and click or draw a box. Combine positive and negative points with one optional box for the same target.
- With SAM 3, select **概念分割 · 文本提示 / 视觉示例**. In **分割配置**, choose **文本提示** and compare `truck` with `wheel`, or choose **视觉示例** and draw one box around an example. The latter searches the entire image for similar instances. Try `court.jpg` and draw a tight box around the leftmost player, including the shoes and as little background as possible.
- For an overview, choose **自动分割 · 整张图像** with any SAM model. Select a mask to highlight it and enable PNG and JSON export. Automatic masks may overlap and have no category names. In **分割配置**, adjust the grid density and quality filters, then click **开始分割** to apply them. Settings are kept separately for each model until the page reloads. **恢复默认** resets the current model. Automatic results and exported JSON include the three applied values.

  | Control | Optional form field | Range | Default |
  |---|---|---|---|
  | 采样密度 | `points_per_side` | 1–32 per side | 8 (64 points) |
  | 预测 IoU 阈值 | `pred_iou_threshold` | 0–1 | 0.80 for SAM 2.1, 0.88 for SAM and SAM 3 |
  | 稳定性筛选阈值 | `stability_threshold` | 0–1 | 0.95 |

- For category labels, select **DINOv3 · EoMT** and choose a [segmentation task](#dinov3-segmentation).

### Read scores and adjust filters

The first card in the sidebar shows the active checkpoint name without its extension. **叠加透明度** stays in the header across models and modes. It changes the preview immediately without running inference.

| Image mode | Score shown in **分割结果** | Controls in **分割配置** |
|---|---|---|
| SAM, SAM 2.1 and SAM 3 · automatic | Estimated IoU | Sampling density, predicted IoU and stability (see above) |
| SAM, SAM 2.1 and SAM 3 · point or box | Estimated IoU for up to three candidate masks | Point and box tools only |
| SAM 3 · text or visual example | Detection confidence | `score_threshold` (0.50), saved separately for each prompt type |
| EoMT · instance | Instance confidence | `score_threshold` (0.50) |
| EoMT · panoptic | No per-region score | Class confidence (0.80) and overlap threshold (0.80) |
| EoMT · semantic | No per-region score | Every pixel receives a class |

Estimated IoU describes predicted mask quality. SAM 3 concept segmentation returns a confidence score for each match. A high score for `person` on `court.jpg` says little about how precisely the mask follows the player’s outline. The concept result contains no separate IoU estimate.

Use the menu in **分割结果** to sort by descending area or score. Tasks without scores offer model order and area. Sorting preserves each mask’s ID, preview color and selection. After changing a filter, click **开始分割** to apply it. **恢复默认** resets the current configuration.

### Track objects in a video

Choose **视频跟踪分割** with any SAM 2.1 model or SAM 3. Load `bedroom.mp4` or `dancers.mp4`, or import a browser-decodable video. The bundled clips are silent previews sampled from official examples. See [sample sources](THIRD_PARTY_NOTICES.md).

| Model and strategy | How to start | What happens later |
| --- | --- | --- |
| SAM 2.1 · 首帧锁定跟踪 | On the first frame, combine positive points (保留目标点), negative points (排除区域点) and one box (矩形框) to describe a single target | Follows that target only. The cyan mask and outline mark the selected region. |
| SAM 3 · 点选 / 框选 | Mark a single object on the first frame using points and/or a box | Tracks that instance with ID 1. |
| SAM 3 · 示例框 | Draw one box around a representative object | Locks the matching IDs detected on the first frame. |
| SAM 3 · 文本描述 + 首帧锁定跟踪 (default) | Enter an English description such as `people in purple` | Keeps only IDs matched in the first frame. An ID can reappear after an absence. |
| SAM 3 · 文本描述 + 动态概念跟踪 | Enter a concept such as `person` | Searches each frame and can assign IDs to people who enter later. |

Click **开始跟踪** to run inference. Play the result or use the frame slider to inspect individual masks. At 0% overlay opacity, only the ID labels remain visible. For SAM 3 text and example-box tracking, changing the detection threshold in **跟踪配置** (0.05–0.95, default 0.50) requires another run. Higher thresholds can reduce false matches but may miss targets.

The browser samples the first six seconds at two frames per second, with a maximum long edge of 640 pixels. Only sampled images go to the local server. SAM 3 uses the Ultralytics interactive or semantic video tracker at 392 pixels. The video API accepts `prompt_mode=text` (default), `prompt` or `exemplar`. Only text supports the dynamic strategy. For spatial prompts, submit `prompts` as JSON with first-frame pixel coordinates. CPU inference can take several minutes. Fast movement and occlusion can cause missed targets or ID changes.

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

The provided `.command` scripts target **macOS with zsh**. The previously validated environment is Intel macOS, Python 3.9.6, PyTorch 2.2.2, and CPU inference. Other platforms and fresh installations have not been fully validated. Install [uv](https://docs.astral.sh/uv/getting-started/installation/), a compatible Python interpreter and Node.js 22.13+ with npm first.

```sh
./setup.command          # React build, base environment, YOLOE-v8-S and MobileCLIP weights
./setup-detection.command # Optional YOLOE-26, WeDetect and WeDetect-Ref-2B runtimes
./setup-relate.command   # Optional: default relationship model
./setup-segment.command  # Optional: SAM ViT-B/L/H runtime
./setup-sam2.command     # Optional: SAM 2.1 runtime for all four sizes
./setup-sam3.command     # Optional: isolated SAM 3 CPU runtime
./setup-eomt.command     # Optional: DINOv3 + EoMT (requires backbone access)
```

Run `./setup.command` first, then install only the modules you need. All installers live in the project root. Most modules share the base `.venv` interpreter and PyTorch. Detection, RelSGG, SAM 2 and SAM 3 keep version-specific packages in separate directories under `vendor/`. DINOv3 + EoMT uses its own Python 3.11 environment in `.venv-eomt`.

Each setup script checks its runtime in a fresh process. To recheck installed modules without downloading weights or reinstalling packages, run one of these commands from the project root.

```sh
.venv/bin/python check_deps.py sam2          # SAM 2 image and video APIs
.venv/bin/python check_deps.py detection ref # YOLOE-26, WeDetect and WeDetect-Ref
.venv/bin/python check_deps.py               # All runtimes, including optional ones
```

The available checks are `base`, `detection`, `ref`, `relate`, `segment`, `sam2`, `sam3` and `eomt`. Missing runtimes, incorrect pinned versions or package locations, failed imports and TorchVision NMS failures return a nonzero exit code. Third-party dependency declarations can include features outside the inference paths and produce warnings. These checks do not validate weights or run full model inference.

Allow several GB of disk space for the Python environment and model weights. Additional YOLOE-v8, YOLOE-11 and supported RelSGG models download on first use. The original YOLOE variants build and cache embeddings for the upstream 4,585-class RAM vocabulary.

The optional detection installer puts dependencies under `vendor/detect-deps/` and pinned WeDetect code, tokenizers and vocabulary under `vendor/wedetect/`. WeDetect-Ref-2B uses Transformers 4.57.1 in `vendor/wedetect-ref-deps/` to keep Qwen3-VL separate from the other detectors. The CPU worker loads the selected model on first use.

Selecting a YOLOE-26 or WeDetect model shows the required download size. Starting detection downloads only the missing files for that mode. Interrupted transfers resume on retry. Downloads are checked against the SHA-256 digests in `detection/weights.py` before being moved into `models/`. The WeDetect-Large text checkpoint is about 3.2 GB and uses 1280 × 1280 input. Check `/api/health` for `modes`, `ready_modes`, `download_bytes` and active transfer progress.

SAM 2's upstream requirements are newer than this project's validated legacy environment. The CPU image and short-video paths have been tested locally with Python 3.9 / PyTorch 2.2.2. Training and CUDA extensions are untested. The SAM 2 setup script installs auxiliary dependencies under `vendor/sam2-deps/` without upgrading PyTorch. A dedicated SAM 2 image process caches the predictor and image encoding across prompts. Running image inference with any SAM ViT model or SAM 3 releases this process. Video tracking runs separately.

For SAM 3, place the authorized [Meta checkpoint](https://huggingface.co/facebook/sam3) at `models/sam3.pt`. Select SAM 3 in Segment Anything, choose **概念分割 · 文本提示 / 视觉示例** and **文本提示**, load `truck.jpg`, enter `truck`, and start segmentation. Choose **自动分割 · 整张图像** to run the SAM 3 interactive predictor with a configurable grid of points (8 × 8 by default) and no text. It returns up to 40 unlabeled masks, which can overlap or omit small objects. The image CPU worker uses Ultralytics 8.4.50 with the project’s PyTorch 2.2.2, OpenCLIP tokenizer, 644-pixel inference size, and a configurable detection threshold (default 0.5) for concept prompts. Each request starts a fresh worker and includes model load time.

### 3. Run

```sh
./start.command
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765). Keep the terminal running; press Ctrl+C to stop. The server binds to localhost by default.

### React frontend

Use Node.js 22.13+ and npm. A fresh `./setup.command` installs the locked npm dependencies and builds the frontend. For an existing Python installation, run the following once from the repository root.

```sh
npm ci
npm run build
```

FastAPI serves the generated `web/dist/app.js` at the same origin as the API. No separate frontend server is needed. During development, run `npm run watch` alongside FastAPI and reload the browser after edits. Rebuild before distributing the `web/` directory.

- `frontend/main.jsx` mounts the React tree. Detection and relationship review stay mounted when switching tabs at `/` and `/#relate`. Segmentation uses `/segment.html`, including the `?model=sam3` and `?model=eomt` shortcuts.
- `frontend/detect/` contains the detection form, scene presets, reference editor, drawing algorithms, results and dataset exports.
- `frontend/relate/` handles relationship analysis, review decisions and evidence packages.
- `frontend/segment/` contains model and mode configuration, image masks, video tracking and shared point/box prompts.
- `frontend/shared/` provides common controls, request and media helpers. Existing styles and sample files remain in `web/`.

## Code style

Follow the [Google style guides](https://google.github.io/styleguide/) for
project code. Use two spaces for JavaScript, JSX, HTML and CSS, four spaces for
Python, and aim for 80 columns. Keep API field names, model identifiers and
external interfaces stable. Preserve worker-local imports for isolated model
dependencies and the order of CSS overrides.

Before committing, run `./format.command` from the repository root or double-click
it in Finder. It formats the frontend and Python code without staging files.
Review the diff before staging changes.

Use the commands below to format or check one part of the project. The Python commands
use pinned tools through `uvx` in isolation from the inference environment.

| Scope | Format files | Check without writing |
| --- | --- | --- |
| React, browser tests, HTML and CSS | `npm run format` | `npm run lint` |
| Python services, workers and tests | `npm run format:python` | `npm run lint:python` |

ESLint, Stylelint, Prettier, Black and Pylint check the configured rules.
Review naming, documentation and model-specific behavior manually. Keep
third-party code, model files and generated bundles outside formatting runs.

## Usage notes and limitations

- Import a local image or use a bundled example. Detect Anything and the SAM 2 and SAM 3 video modes also accept browser-decodable video such as H.264 MP4.
- Detect Anything samples frames at 0.5-second intervals and waits for inference. It is not real-time streaming or multi-object tracking.
- Selecting an **官方示例** immediately shows the image or video. Start detection, relationship analysis or segmentation separately. Try finding riders behind foliage in `elephants.jpg`. For small objects, lower the threshold toward 0.05 to inspect more candidates. The bilingual prompts are editable suggestions. [Image sources](THIRD_PARTY_NOTICES.md)
- Use English class names for YOLOE, Chinese class names for WeDetect, or one Chinese or English description for WeDetect-Ref-2B. YOLOE visual prompts support boxes and freehand regions on the current image or a separate reference image.
- Relationship analysis operates on images, considers at most 32 detected entities, and displays at most 24 relationships after filtering. Predicate names remain in the model's original vocabulary.
- Segmentation accepts images up to 20 MB; the browser resizes to a maximum side of 1,600 pixels. Automatic segmentation uses a CPU-oriented grid and retains at most 40 masks. Masks do not automatically receive semantic labels.
- Models share an inference lock. First model loading, vocabulary preparation, and CPU segmentation may take time.
- Predictions are candidate annotations, not ground truth. Review them before training or business use.
- Export results before switching inputs or refreshing the page. Review decisions are not persisted across sessions.
- This is a local demo, without production authentication, camera/RTSP ingestion, alert rules, or production deployment infrastructure.

## Repository layout

```text
server.py                  FastAPI entry point, upload validation and request routing
detection/                 Detector catalog, YOLOE and WeDetect inference
relation/                  RelSGG catalog, ONNX inference and isolated PyTorch backend
segmentation/              SAM image and video routes, DINOv3 + EoMT routes and workers
segmentation/eomt_data/    COCO and ADE20K category labels
models/                    Local model weights and generated embeddings (ignored by Git)
frontend/                  React workspaces, shared components and canvas algorithms
web/                       HTML entries, CSS, JSZip, examples and local build output
tests/                     Frontend regression and Python tests
vendor/yoloe/              YOLOE submodule, including its bundled dependencies
vendor/relate-anything/    RelateAnything submodule
vendor/segment-anything/   SAM submodule
vendor/sam2/               SAM 2 submodule
setup*.command             Base and optional module installers
check_deps.py              Per-module runtime compatibility checks
start.command              Local launcher
```

Keep `vendor/` after setup. YOLOE, CLIP and MobileCLIP use editable installs from `vendor/yoloe/`. RelateAnything, SAM and SAM 2 import code directly from their submodules. The optional installers also put WeDetect and EoMT code and isolated Python packages under `vendor/`. These files are used during inference and model integration tests.

RelSGG stores ONNX graphs, matching JSON metadata and predicate banks under `models/relsgg/<model-id>/`. PyTorch checkpoints use `models/relsgg/<model-id>.pth`. On first use, an older ONNX graph in `vendor/relate-anything/deploy/dist/<model-id>/` moves to the new location without a download. The submodule keeps its original metadata and banks. New downloads and temporary files go to `models/`.

Model weights, local environments, generated results and optional runtime installs are excluded from the main repository. Local example images and video previews are retained to support the UI and tests. See [third-party notices](THIRD_PARTY_NOTICES.md) for sources and licenses.

## Development and verification

Checks that do not load large models:

```sh
npm test  # Builds React and runs unit and browser tests using installed Google Chrome
.venv/bin/python -m unittest tests.test_check_deps tests.test_detection_weights tests.test_relation.RelationBundle
.venv/bin/python -m unittest discover -s tests -p 'test_segment*.py'
# After running setup-eomt.command
.venv-eomt/bin/python -m unittest discover -s tests -p test_eomt.py
```

Integration tests require a running local server and prepared model weights. They can trigger additional downloads and lengthy CPU inference:

```sh
.venv/bin/python -m unittest discover -s tests -p test_api.py
.venv/bin/python -m unittest discover -s tests -p test_relation.py
```

Submodules are pinned for reproducibility. After pulling changes to this project, run `git submodule update --init --recursive` and restart any running server so it uses the current worker paths. Upgrade dependency commits deliberately and rerun validation; do not automatically follow upstream branch tips.

If upgrading from the earlier `upstream/` layout, refresh the editable Python installations after updating the submodules:

```sh
uv pip install --python .venv/bin/python --no-deps --no-build-isolation -e ./vendor/yoloe -e ./vendor/yoloe/third_party/CLIP -e ./vendor/yoloe/third_party/ml-mobileclip
```

## Acknowledgements and licensing

Built on [THU-MIG YOLOE](https://github.com/THU-MIG/yoloe), [Ultralytics YOLOE-26](https://github.com/ultralytics/ultralytics), [WeDetect](https://github.com/WeChatCV/WeDetect), [RelateAnything](https://github.com/Maelic/RelateAnything), [SAM](https://github.com/facebookresearch/segment-anything), [SAM 2](https://github.com/facebookresearch/sam2), [SAM 3](https://github.com/facebookresearch/sam3), [DINOv3](https://github.com/facebookresearch/dinov3), and [EoMT](https://github.com/tue-mps/eomt), with CLIP, MobileCLIP, and JSZip.

Third-party code, model weights, and example media remain subject to their respective licenses and terms. Using submodules does not change those obligations. See each upstream repository and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
