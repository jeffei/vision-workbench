# 第三方源码与示例资产

保留的第三方文件沿用各自许可证；本文件不重新授权第三方代码、图片或模型。模型按需下载，不随 Git 仓库分发。以下来源依据本地代码、许可证及原有项目记录整理。

| 内容 | 来源与本地许可证 |
| --- | --- |
| YOLOE / Ultralytics | https://github.com/THU-MIG/yoloe；`vendor/yoloe/LICENSE`，固定子模块提交 `40cd606cabdbe2b566d6f14a6b162c89206e9a1b` |
| CLIP | `vendor/yoloe/third_party/CLIP/LICENSE` |
| MobileCLIP | `vendor/yoloe/third_party/ml-mobileclip/LICENSE`、`LICENSE_weights_data` |
| RelateAnything | https://github.com/Maelic/RelateAnything；`vendor/relate-anything/LICENSE`、`NOTICE`、`THIRD_PARTY_NOTICES.md`；固定子模块提交 `fc626d0d58113efcc8b08252c168a7ad529a171f` |
| Segment Anything | https://github.com/facebookresearch/segment-anything；提交 `dca509fe793f601edb92606367a655c15ac00fdf`；`vendor/segment-anything/LICENSE` |
| SAM 2 | https://github.com/facebookresearch/sam2；提交 `2b90b9f5ceec907a1c18123530e92e794ad901a4`；`vendor/sam2/LICENSE` |
| SAM 3 | [Meta 权重与许可证](https://huggingface.co/facebook/sam3)；CPU 推理采用 [Ultralytics 8.4.50](https://github.com/ultralytics/ultralytics/tree/v8.4.50)，兼容性改动见 `sam3-cpu.patch` |
| EoMT / DINOv3 | [EoMT 源码和许可证](https://github.com/tue-mps/eomt/tree/aa017c34afbe023de9462b17ae6067b52fef9867)，安装时保留在 `vendor/eomt/LICENSE`。[Meta DINOv3 基座许可](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md) |
| JSZip | `web/vendor/JSZip-LICENSE.md` |

## 保留图片

- `street.jpg`、`sports.jpg`：分别与本地上游 `ultralytics/assets/bus.jpg`、`zidane.jpg` 字节一致；供默认检测及跨图提示测试使用。
- `relate-{horse,bicycle,skateboard,tennis,frisbee,catlaptop}.jpg`：来自 RelateAnything 的 `assets/reel/images/`，供关系页面示例使用。
- `sam-{truck,groceries,dog}.jpg`：来自 SAM 的 `notebooks/images/`，供点、框和自动分割示例使用。

- `sam-cars.jpg` 来自 [SAM 2 官方示例 cars.jpg](https://github.com/facebookresearch/sam2/blob/2b90b9f5ceec907a1c18123530e92e794ad901a4/notebooks/images/cars.jpg)。 `sam-bedroom.jpg` 是同一仓库 [SAM 2 视频示例的第一帧](https://github.com/facebookresearch/sam2/blob/2b90b9f5ceec907a1c18123530e92e794ad901a4/notebooks/videos/bedroom/00000.jpg)。
- DINOv3 的四张示例保留了官方 JPEG 原始内容。`pca_dog.jpg` 和 `foreground_cat.jpg` 分别对应 [PCA](https://github.com/facebookresearch/dinov3/blob/main/notebooks/pca.ipynb) 和[前景分割](https://github.com/facebookresearch/dinov3/blob/main/notebooks/foreground_segmentation.ipynb) Notebook 引用的 `test_image.jpg`。`image_left.jpg` 和 `image_right.jpg` 来自[稠密与稀疏匹配 Notebook](https://github.com/facebookresearch/dinov3/blob/main/notebooks/dense_sparse_matching.ipynb)。

- 视频示例 `web/assets/bedroom.mp4` 取自 [SAM 2 官方 bedroom.mp4](https://github.com/facebookresearch/sam2/blob/2b90b9f5ceec907a1c18123530e92e794ad901a4/notebooks/videos/bedroom.mp4)，`web/assets/dancers.mp4` 取自 [SAM 3 官方序列 0001](https://github.com/facebookresearch/sam3/tree/31cb7e624e4fe95301b1be1d4e809111593d2e45/assets/videos/0001)。两者均从第 0 帧起每隔 15 帧取一帧，取 12 帧缩放至 640 × 360，按 2 fps 编码成无声 H.264 预览。
- SAM 3 的[官方示例素材](https://github.com/facebookresearch/sam3/tree/31cb7e624e4fe95301b1be1d4e809111593d2e45/assets)中，`images/test_image.jpg` 保存为 `sam-court.jpg`，`videos/0001/0.jpg` 保存为 `sam-dancers.jpg`，用于单帧演示。`images/groceries.jpg` 和 `images/truck.jpg` 与项目已有文件相同。

主仓库仅保留页面和测试实际使用的图片；子模块仍保留上游完整目录，不复制进主仓库历史。图片来源说明不等同于独立的商业素材授权；权利范围以原始来源为准。
