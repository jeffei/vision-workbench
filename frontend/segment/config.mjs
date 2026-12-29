export const conceptExamples = {
  truck: ['truck', 'wheel'],
  groceries: ['paper bag'],
  dog: ['dog'],
  cars: ['car', 'wheel'],
  court: ['person', 'shoe'],
  dancers: ['person', 'white shirt'],
  bedroom: ['person', 'bed'],
  pca_dog: ['dog'],
  foreground_cat: ['cat'],
  image_left: ['cow'],
  image_right: ['donkey'],
};
export const tasks = {
  panoptic: '同时标记场景区域和各个物体实例，使用 COCO 133 类。',
  semantic: '按 ADE20K 的 150 个类别逐像素分类，同一类别共用一种颜色。',
  instance: '分别提取 COCO 80 类目标中的每个实例，显示置信度达到 0.5 的结果。',
};

export const help = {
  ...tasks,
  text: '输入英文目标描述，点击「开始分割」。每个掩膜对应一个匹配实例。',
  exemplar: '模型会在整张图像中寻找与示例相似的目标。若只想分割框内目标，请选择「提示分割」。',
  auto: '自动扫描整张图像生成多个区域。使用稀疏采样以适配 CPU，可能遗漏小目标；显示所有返回的掩膜，点击右侧结果呼吸高亮；最多保留 40 个区域。',
  prompt: '添加前景点或矩形框确定目标，背景点用于排除误选区域。调整提示后重新分割。',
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
  if (model === 'eomt') return Object.keys(tasks);
  if (model === 'sam3') return ['concept', 'auto', 'prompt', 'video'];
  return model.startsWith('sam2.1-') ? ['prompt', 'auto', 'video'] : ['prompt', 'auto'];
}

export function modelForm(model, confirmed) {
  const form = new FormData();
  form.append('model_id', model);
  if (confirmed) form.append('confirm_download', model);
  return form;
}
