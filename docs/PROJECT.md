# 项目结构与发布范围

这是本地 CPU 视觉演示工作台，三个模块共用 FastAPI 服务与推理锁。

| 路径 | 职责 |
| --- | --- |
| `server.py` | 服务入口、文件校验与接口编排 |
| `detection/` | 检测模型目录、YOLOE-v8 / YOLOE-11 / YOLOE-26 / WeDetect 推理与统一输出 |
| `detection/weights.py` | 首次检测时按需下载官方权重，支持断点续传和 SHA-256 校验 |
| `setup-detection.command` | 可选安装 YOLOE-26 和 WeDetect 的隔离依赖、分词器及词表 |
| `relation/__init__.py` | RelSGG 模型下载、ONNX 和 PyTorch 后端切换、关系推理与筛选 |
| `relation/relation_torch.py` | 加载 ViT-S/16、ViT-B/16 的 PyTorch 权重，复用对应词表和校准参数 |
| `segmentation/__init__.py` | SAM 图片分割、视频跟踪接口与子进程调度 |
| `segmentation/sam_catalog.py` | SAM 与 SAM 2.1 的七种模型配置、下载大小、SHA-256 和大权重确认规则 |
| `segmentation/sam3_infer.py`、`segmentation/sam_video_infer.py` | SAM 3 图片分割及 SAM 2.1、SAM 3 视频跟踪 |
| `segmentation/eomt_*.py`、`segmentation/eomt_data/` | DINOv3 + EoMT 接口、任务配置、推理和类别标签 |
| `models/` | 本地模型权重和词表向量缓存，不随 Git 发布 |
| `web/` | 原生 HTML / CSS / JavaScript 界面及导出逻辑 |
| `web/assets/` | 检测、关系识别与分割示例图片和视频 |
| `web/vendor/` | JSZip 与许可证 |
| `tests/` | 前端行为、后端单元测试及模型接口集成测试 |
| `vendor/yoloe/` | YOLOE 及其第三方依赖源码、配置、词表与许可证 |
| `vendor/` | RelateAnything、SAM、SAM 2 运行源码及许可证 |
| `check_deps.py` | 安装时按模块检查关键依赖版本、隔离目录、推理接口和 TorchVision 算子，报告第三方依赖声明差异 |
| `setup*.command` / `start.command` | 安装与本地启动 |

## 运行时依赖与发布范围

主仓库通过 [.gitmodules](../.gitmodules) 和四个固定提交引用第三方仓库。运行真实推理和模型接口测试时，Python 仍会读取这些目录。保留 `vendor/`，可避免重新下载模型或破坏已安装的环境。

| 功能 | 运行时读取的文件 |
| --- | --- |
| 目标检测 | `requirements.txt` 以可编辑模式安装 `vendor/yoloe/` 及其 CLIP、MobileCLIP。无提示检测读取 `tools/ram_tag_list.txt`。YOLOE-26 和 WeDetect 使用 `vendor/detect-deps/`、`vendor/wedetect/` 或 `vendor/wedetect-ref-deps/`。 |
| 关系识别 | 复用检测模块。从 `vendor/relate-anything/deploy/` 导入推理和后处理代码。ONNX 权重、配套 JSON 和词表放在 `models/relsgg/<模型 ID>/`。PyTorch 权重放在 `models/relsgg/<模型 ID>.pth`，隔离依赖位于 `vendor/relate-deps/`。 |
| 分割与跟踪 | 主进程从 `vendor/segment-anything/` 导入 SAM。SAM 2 图片推理由独立子进程加载 `vendor/sam2/`，同图连续提示复用编码，视频跟踪另启子进程。SAM 2、SAM 3 的独立依赖放在 `vendor/sam2-deps/`、`vendor/sam3-deps/`。EoMT 使用 `vendor/eomt/` 和 `.venv-eomt/`。 |

模型权重、虚拟环境和可选安装包均留在本地。安装脚本与各模型的授权要求见 [README](../README.md#quick-start)。

关系模型首次使用时会将旧版 `vendor/relate-anything/deploy/dist/<模型 ID>/relateanything.onnx` 移到对应模型目录，复用已有权重。子模块自带的词表和元数据保留原件，模型目录缺少配套文件时优先从子模块复制。新权重及下载临时文件写入 `models/`。

YOLOE-v8 和 YOLOE-11 通过 `detection/mobileclip_encoder.py` 直接加载 `models/mobileclip_blt.pt`。升级时，`setup.command` 会迁移旧版根目录中的权重文件，并移除旧安装脚本创建的兼容链接。

此前清理的历史产物和旧预测结果保存在项目同级的 `yoloe-cleanup-backup-20261107-000046/`，其中 `manifest.json` 记录原路径和字节数。备份不属于仓库。

## 验证

不加载大模型的回归检查：

```sh
node --test tests/*.cjs
.venv/bin/python -m unittest tests.test_detection_weights tests.test_relation.RelationBundle
.venv/bin/python -m unittest discover -s tests -p 'test_segment*.py'
# 安装 EoMT 独立环境后运行
.venv-eomt/bin/python -m unittest discover -s tests -p test_eomt.py
```

模型接口集成检查需先准备权重并在另一个终端运行 `./start.command`，测试可能触发额外下载与较长的 CPU 推理：

```sh
.venv/bin/python -m unittest discover -s tests -p test_api.py
.venv/bin/python -m unittest discover -s tests -p test_relation.py
```

前端测试和模拟下载测试可以离线运行。真实接口测试需要模型源码和权重，部分可选模型缺失时对应测试会跳过。

## 获取与更新

远程仓库：https://github.com/jeffei/vision-workbench

```sh
git clone --recurse-submodules https://github.com/jeffei/vision-workbench.git
cd vision-workbench
# 每次拉取主仓库更新后，同步其锁定的子模块版本：
git submodule update --init --recursive
```

更新代码后请重启运行中的服务，使分割子进程使用新的模块路径。不要将整个工作目录直接压缩上传，否则会包含本地权重和环境。GitHub 页面上的子模块目录链接会指向各上游的固定提交。模型及安装依赖仍由安装脚本准备。
