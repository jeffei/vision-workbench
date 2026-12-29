# 第三方源码与示例资产

保留的第三方文件沿用各自许可证；本文件不重新授权第三方代码、图片或模型。模型按需下载，不随 Git 仓库分发。以下来源依据本地代码、许可证及原有项目记录整理。

| 内容 | 来源与本地许可证 |
| --- | --- |
| YOLOE-v8 / YOLOE-11 | https://github.com/THU-MIG/yoloe；`vendor/yoloe/LICENSE`，固定子模块提交 `40cd606cabdbe2b566d6f14a6b162c89206e9a1b` |
| YOLOE-26 N/S/M/L/X 与对应 PF 版本 | [Ultralytics 8.4.262](https://github.com/ultralytics/ultralytics/tree/v8.4.262)，[检测权重和 MobileCLIP2 文本编码器](https://github.com/ultralytics/assets/releases/tag/v8.4.0) |
| WeDetect Tiny/Base/Large 与 Base-Uni、Large-Uni | [WeChatCV 源码、分词器与中文词表](https://github.com/WeChatCV/WeDetect/tree/42c34c6742a22f26280bb0e59f95a701baee1a32)，[官方模型](https://huggingface.co/fushh7/WeDetect/tree/3b9d0670cbf300d0b48f900ae87a6c4785d88939)。按需下载到本地，使用范围请核对上游授权。 |
| WeDetect-Ref-2B | [WeChatCV 指代表达推理代码](https://github.com/WeChatCV/WeDetect/blob/42c34c6742a22f26280bb0e59f95a701baee1a32/wedetect_ref/models/qwen3vl_referring.py)、[官方权重与分词器](https://huggingface.co/fushh7/WeDetect-Ref-2B/tree/d79695fa03293cd815a6c52343d41a6fb29e65e1)。与 WeDetect-Base-Uni 共用候选框模型。 |
| CLIP | `vendor/yoloe/third_party/CLIP/LICENSE` |
| MobileCLIP | `vendor/yoloe/third_party/ml-mobileclip/LICENSE`、`LICENSE_weights_data` |
| RelateAnything | https://github.com/Maelic/RelateAnything；`vendor/relate-anything/LICENSE`、`NOTICE`、`THIRD_PARTY_NOTICES.md`；固定子模块提交 `fc626d0d58113efcc8b08252c168a7ad529a171f` |
| Segment Anything | https://github.com/facebookresearch/segment-anything；提交 `dca509fe793f601edb92606367a655c15ac00fdf`；`vendor/segment-anything/LICENSE` |
| SAM 2 | https://github.com/facebookresearch/sam2；提交 `2b90b9f5ceec907a1c18123530e92e794ad901a4`；`vendor/sam2/LICENSE` |
| SAM 3 | [Meta 权重与许可证](https://huggingface.co/facebook/sam3)；CPU 推理采用 [Ultralytics 8.4.50](https://github.com/ultralytics/ultralytics/tree/v8.4.50)，兼容性改动见 `segmentation/sam3-cpu.patch` |
| EoMT / DINOv3 | [EoMT 源码和许可证](https://github.com/tue-mps/eomt/tree/aa017c34afbe023de9462b17ae6067b52fef9867)，安装时保留在 `vendor/eomt/LICENSE`。[Meta DINOv3 基座许可](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md) |
| JSZip | `web/vendor/JSZip-LICENSE.md` |

## 保留图片

- `street.jpg`、`sports.jpg`：分别与本地上游 `ultralytics/assets/bus.jpg`、`zidane.jpg` 字节一致；供默认检测及跨图提示测试使用。
- `detect/horses.jpg` 和 `detect/elephants.jpg` 是 [YOLOE-26 官方测试](https://github.com/ultralytics/ultralytics/blob/a90fb454a43f1855860acf3b73a3f127f0f766f4/tests/test_python.py#L2286-L2316)使用的 [COCO8-seg 验证集](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco8-seg.zip)中的 `000000000049.jpg` 和 `000000000061.jpg`。
- `detect/bedroom.jpeg` 来自 [WeDetect 官方演示](https://github.com/WeChatCV/WeDetect/blob/42c34c6742a22f26280bb0e59f95a701baee1a32/assets/demo.jpeg)。`detect/snowboard.jpg` 对应 [WeDetect-Anything 官方示例](https://github.com/WeChatCV/WeDetect/tree/42c34c6742a22f26280bb0e59f95a701baee1a32/wedetect_anything/examples)中的 `1.jpg`。
- `detect/boats.jpg` 和 `detect/airport.jpg` 来自 [Ultralytics 官方图片库](https://github.com/ultralytics/assets/tree/f995045dbd767ab365739c10406bfacbe32b71e5/im)。以上检测示例的中英文提示词由本项目提供。
- 以下示例使用 [WeDetect-Ref 评测说明](https://github.com/WeChatCV/WeDetect/tree/42c34c6742a22f26280bb0e59f95a701baee1a32/wedetect_ref)链接的 [RefCOCOg 验证集](https://huggingface.co/datasets/fushh7/eval_refcoco/blob/e985a601e6889b60dad0e112fc350c4c8f9799b2/refcocog_validation.json)。英文指代表达取自各条记录的 `conversations[1].value`，中文提示和阈值建议由本项目提供。图片来自 [COCO train2014](https://cocodataset.org/#download)，只修改了文件名。每张图片沿用原作者标注的许可。
  - `detect/backpack.jpg` · `refcocog_val_57` · COCO 411238 · [Road sharing — Gavin Anderson](https://www.flickr.com/photos/andersondotcom/4472138085/) · [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/)
  - `detect/zebras.jpg` · `refcocog_val_629` · COCO 292271 · [Zebra at Leipzig Zoo — Alistair Young](https://www.flickr.com/photos/ajy/3889833692/) · [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/)
  - `detect/skaters.jpg` · `refcocog_val_1972` · COCO 275917 · [IMG_1111 — tgidenver](https://www.flickr.com/photos/tgidenver/3869276354/) · [CC BY-NC-ND 2.0](https://creativecommons.org/licenses/by-nc-nd/2.0/)
  - `detect/giraffes.jpg` · `refcocog_val_2343` · COCO 171484 · [Untitled — Connie Smith](https://www.flickr.com/photos/coco_7/6655669745/) · [CC BY-NC-ND 2.0](https://creativecommons.org/licenses/by-nc-nd/2.0/)
  - `detect/bears.jpg` · `refcocog_val_919` · COCO 81372 · [Kyoto-Ours en peluche-Teddy Bears — Annie Guilloret](https://www.flickr.com/photos/nahemaparis/7353830546/) · [CC BY-NC-ND 2.0](https://creativecommons.org/licenses/by-nc-nd/2.0/)
- `relate-{horse,bicycle,skateboard,tennis,frisbee,catlaptop}.jpg`：来自 RelateAnything 的 `assets/reel/images/`，供关系页面示例使用。
- 以下四张图片取自 [RelateAnything 官方在线演示](https://maelic.github.io/RelateAnythingProject/demo/)，保留原始内容，仅在本地文件名前加 `relate-`。署名和许可来自[官方图片清单](https://maelic.github.io/RelateAnythingProject/demo/assets/samples/credits.json)。
  - [`relate-chef.jpg`](https://maelic.github.io/RelateAnythingProject/demo/assets/samples/chef.jpg) · [Shixart1985](<https://commons.wikimedia.org/wiki/File:A_skilled_chef_in_gloves_focuses_on_cooking_at_an_outdoor_gathering,_surrounded_by_fresh_ingredients_and_kitchen_tools.jpg>) · [CC BY 2.0](https://creativecommons.org/licenses/by/2.0)
  - [`relate-farmer.jpg`](https://maelic.github.io/RelateAnythingProject/demo/assets/samples/farmer.jpg) · [Wokshots](<https://commons.wikimedia.org/wiki/File:A_local_farmer_working_with_his_animals_and_cart_Wokshots.jpg>) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0)
  - [`relate-pigeons.jpg`](https://maelic.github.io/RelateAnythingProject/demo/assets/samples/pigeons.jpg) · [Sardaka](<https://commons.wikimedia.org/wiki/File:(1)Man_feeding_pigeons.jpg>) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0)
  - [`relate-playground.jpg`](https://maelic.github.io/RelateAnythingProject/demo/assets/samples/playground.jpg) · [Peachyeung316](<https://commons.wikimedia.org/wiki/File:Some_children_enjoying_a_swing_moment_in_the_playground.jpg>) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0)
- `sam-{truck,groceries,dog}.jpg`：来自 SAM 的 `notebooks/images/`，供点、框和自动分割示例使用。

- `sam-dogs.jpg` 来自 [SAM 官方网页演示 dogs.jpg](https://github.com/facebookresearch/segment-anything/blob/dca509fe793f601edb92606367a655c15ac00fdf/demo/src/assets/data/dogs.jpg)。`truck.jpg` 和 `groceries.jpg` 也收录于 [SAM 2 官方 Notebook](https://github.com/facebookresearch/sam2/tree/2b90b9f5ceec907a1c18123530e92e794ad901a4/notebooks/images) 和 SAM 3 官方示例。
- `sam-puppy.jpg`、`sam-cups.jpg`、`sam-blocks.jpg`、`sam-coffee.jpg`、`sam-juggle.jpg` 分别取自 [SAM 2 官方 Demo 视频库](https://github.com/facebookresearch/sam2/tree/2b90b9f5ceec907a1c18123530e92e794ad901a4/demo/data/gallery) 中 `01_dog.mp4`、`02_cups.mp4`、`03_blocks.mp4`、`04_coffee.mp4`、`05_default_juggle.mp4` 的首帧，按原尺寸保存为 JPEG。
- `sam-zidane.jpg` 来自 [Ultralytics 官方图片库](https://github.com/ultralytics/ultralytics/blob/v8.4.50/ultralytics/assets/zidane.jpg)，用于 [Ultralytics SAM 3 测试](https://github.com/ultralytics/ultralytics/blob/main/docs/en/models/sam-3.md)。上述各示例的推荐模型、提示框和文本由本项目设置。
- `sam-cars.jpg` 来自 [SAM 2 官方示例 cars.jpg](https://github.com/facebookresearch/sam2/blob/2b90b9f5ceec907a1c18123530e92e794ad901a4/notebooks/images/cars.jpg)。 `sam-bedroom.jpg` 是同一仓库 [SAM 2 视频示例的第一帧](https://github.com/facebookresearch/sam2/blob/2b90b9f5ceec907a1c18123530e92e794ad901a4/notebooks/videos/bedroom/00000.jpg)。
- DINOv3 的四张示例保留了官方 JPEG 原始内容。`pca_dog.jpg` 和 `foreground_cat.jpg` 分别对应 [PCA](https://github.com/facebookresearch/dinov3/blob/main/notebooks/pca.ipynb) 和[前景分割](https://github.com/facebookresearch/dinov3/blob/main/notebooks/foreground_segmentation.ipynb) Notebook 引用的 `test_image.jpg`。`image_left.jpg` 和 `image_right.jpg` 来自[稠密与稀疏匹配 Notebook](https://github.com/facebookresearch/dinov3/blob/main/notebooks/dense_sparse_matching.ipynb)。

- 视频示例 `web/assets/bedroom.mp4` 取自 [SAM 2 官方 bedroom.mp4](https://github.com/facebookresearch/sam2/blob/2b90b9f5ceec907a1c18123530e92e794ad901a4/notebooks/videos/bedroom.mp4)，`web/assets/dancers.mp4` 取自 [SAM 3 官方序列 0001](https://github.com/facebookresearch/sam3/tree/31cb7e624e4fe95301b1be1d4e809111593d2e45/assets/videos/0001)。两者均从第 0 帧起每隔 15 帧取一帧，取 12 帧缩放至 640 × 360，按 2 fps 编码成无声 H.264 预览。
- SAM 3 的[官方示例素材](https://github.com/facebookresearch/sam3/tree/31cb7e624e4fe95301b1be1d4e809111593d2e45/assets)中，`images/test_image.jpg` 保存为 `sam-court.jpg`，`videos/0001/0.jpg` 保存为 `sam-dancers.jpg`，用于单帧演示。`images/groceries.jpg` 和 `images/truck.jpg` 与项目已有文件相同。

主仓库仅保留页面和测试实际使用的图片；子模块仍保留上游完整目录，不复制进主仓库历史。图片来源说明不等同于独立的商业素材授权；权利范围以原始来源为准。
