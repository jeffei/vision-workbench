const sam = 'SAM · 官方 Notebook';
const gallery = 'SAM 2 · 官方演示视频首帧';
const matching = 'DINOv3 · 稠密与稀疏匹配';
const people = {model: 'sam3', label: 'SAM 3 · 文本 person', text: 'person'};
const tinyAuto = {model: 'sam2.1-tiny', label: 'SAM 2.1 Tiny · 默认整图'};
function tinyBox(target, box) {
  return {model: 'sam2.1-tiny', label: 'SAM 2.1 Tiny · 框选' + target, box};
}

// Source describes the original asset. Presets are local, opt-in demonstrations.
export const imageExamples = {
  truck: {source: 'SAM / SAM 2 / SAM 3 · 官方示例', words: ['truck', 'wheel']},
  groceries: {source: 'SAM / SAM 2 / SAM 3 · 官方示例', words: ['paper bag']},
  dog: {source: sam, words: ['dog']},
  dogs: {
    source: 'SAM · 官方网页演示',
    words: ['dog', 'stick'],
    preset: {
      model: 'sam-vit-b',
      label: 'SAM ViT-B · 框选黑狗',
      box: [510, 250, 770, 597],
    },
  },
  cars: {source: 'SAM 2 · 官方 Notebook', words: ['car', 'wheel']},
  cups: {source: gallery, words: ['red cup', 'yellow ball'], preset: tinyAuto},
  blocks: {
    source: gallery,
    words: ['wooden block', 'hand'],
    preset: tinyBox('下方积木', [550, 440, 647, 556]),
  },
  coffee: {
    source: gallery,
    words: ['blue cup', 'kettle'],
    preset: tinyBox('蓝杯', [794, 390, 1000, 625]),
  },
  juggle: {
    source: gallery,
    words: ['person', 'ball'],
    preset: tinyBox('人物', [595, 30, 835, 686]),
  },
  puppy: {
    source: gallery,
    words: ['dog', 'person'],
    preset: tinyBox('小狗', [490, 365, 721, 553]),
  },
  bedroom: {source: 'SAM 2 · 官方视频首帧', words: ['person', 'bed']},
  court: {
    source: 'SAM 3 · 官方图片示例',
    words: ['person', 'shoe'],
    preset: people,
  },
  dancers: {
    source: 'SAM 3 · 官方视频首帧',
    words: ['person', 'white shirt'],
    preset: people,
  },
  zidane: {
    source: 'Ultralytics · SAM 3 测试图',
    words: ['person', 'tie'],
    preset: people,
  },
  pca_dog: {source: 'DINOv3 · PCA', words: ['dog'], file: 'pca_dog.jpg'},
  foreground_cat: {
    source: 'DINOv3 · 前景分割',
    words: ['cat'],
    file: 'foreground_cat.jpg',
  },
  image_left: {source: matching, words: ['cow'], file: 'image_left.jpg'},
  image_right: {source: matching, words: ['donkey'], file: 'image_right.jpg'},
};

export const tasks = {
  panoptic: '同时标记场景区域和各个物体实例，使用 COCO 133 类。',
  semantic: '按 ADE20K 的 150 个类别逐像素分类，同一类别共用一种颜色。',
  instance: '分别提取 COCO 80 类目标中的每个实例，按实例置信度筛选结果。',
};

export const help = {
  ...tasks,
  text: '输入英文目标描述，点击「开始分割」。每个掩膜对应一个匹配实例。',
  exemplar:
    '模型会在整张图像中寻找与示例相似的目标。若只想分割框内目标，请选择「提示分割」。',
  auto: '自动扫描整张图像生成多个区域。提高采样密度有助于发现小目标；显示所有返回的掩膜，点击右侧结果呼吸高亮；最多保留 40 个区域。',
  prompt:
    '添加前景点或矩形框确定目标，背景点用于排除误选区域。调整提示后重新分割。',
};

export const modes = {
  auto: '自动分割 · 整张图像',
  prompt: '提示分割 · 点选 / 框选',
  concept: '概念分割 · 文本提示 / 视觉示例',
  video: '视频跟踪分割',
  panoptic: '全景分割 · COCO',
  semantic: '语义分割 · ADE20K',
  instance: '实例分割 · COCO',
};

export function allowedModes(model) {
  if (model === 'eomt') {
    return Object.keys(tasks);
  }
  if (model === 'sam3') {
    return ['concept', 'auto', 'prompt', 'video'];
  }
  return model.startsWith('sam2.1-')
    ? ['prompt', 'auto', 'video']
    : ['prompt', 'auto'];
}

export function modelForm(model, confirmed) {
  const form = new FormData();
  form.append('model_id', model);
  if (confirmed) {
    form.append('confirm_download', model);
  }
  return form;
}

export function imageDefaults(model, mode) {
  if (model === 'eomt') {
    if (mode === 'panoptic') {
      return {score_threshold: 0.8, overlap_threshold: 0.8};
    }
    return mode === 'instance' ? {score_threshold: 0.5} : {};
  }
  if (mode === 'auto') {
    return {
      points_per_side: 8,
      pred_iou_threshold: model.startsWith('sam2.') ? 0.8 : 0.88,
      stability_threshold: 0.95,
    };
  }
  return model === 'sam3' && ['text', 'exemplar'].includes(mode)
    ? {score_threshold: 0.5}
    : {};
}
