const $ = id => document.getElementById(id);
const palette = ['#50e5c2','#58bdff','#d39aff','#f5cf70','#fa86a2','#9bde73'];
const scenes = {
  'bus.jpg': {group:'Ultralytics', recommended:'YOLOE-26-S', image:'/assets/street.jpg',
    ref:'公交车前，穿黑色外套、戴墨镜的男人', en:'person, bus, car, bicycle, traffic light', zh:'人，公共汽车，汽车，自行车，交通灯'},
  'zidane.jpg': {group:'Ultralytics', recommended:'YOLOE-26-S', image:'/assets/sports.jpg',
    ref:'伸出手臂指向右边的人', en:'person, tie', zh:'人，领带'},
  'horses.jpg': {group:'YOLOE-26 · COCO8-seg', recommended:'YOLOE-26-S', note:'留意远处的观众和前景花盆',
    ref:'骑着黑马的人', en:'person, horse, potted plant', zh:'人，马，盆栽'},
  'elephants.jpg': {group:'YOLOE-26 · COCO8-seg', recommended:'WeDetect-Base', note:'树叶遮挡了大象，试试文本提示',
    ref:'左边驮着游客的大象', en:'elephant, person', zh:'大象，人'},
  'bedroom.jpg': {image:'/assets/detect/bedroom.jpeg', group:'WeDetect', recommended:'WeDetect-Base', note:'找找床边的鞋和闹钟',
    ref:'the alarm clock on the right side of the bed',
    en:'bed, shoe, clock, pillow, lamp, picture, vase, chair, curtain', zh:'床，鞋，闹钟，枕头，台灯，装饰画，花瓶，椅子，窗帘'},
  'snowboard.jpg': {group:'WeDetect', recommended:'WeDetect-Base', note:'区分护目镜、头盔和手套',
    ref:'滑雪者戴着的护目镜', en:'snowboard, helmet, goggles, glove, snowboard boot, person', zh:'滑雪板，头盔，护目镜，手套，滑雪靴，人'},
  'boats.jpg': {group:'Ultralytics · 俯视小目标', recommended:'WeDetect-Base', note:'漏检时可将置信度阈值降至 0.05',
    ref:'停在左侧红色屋顶旁的船', en:'boat, ship, yacht', zh:'船，游艇，帆船'},
  'airport.jpg': {group:'Ultralytics · 俯视小目标', recommended:'WeDetect-Base', note:'漏检时可将置信度阈值降至 0.05',
    ref:'停在航站楼最左侧的飞机', en:'airplane, truck, car, bus', zh:'飞机，卡车，汽车，公共汽车'},
  'backpack.jpg': {group:'WeDetect-Ref · RefCOCOg', recommended:'WeDetect-Ref-2B', note:'穿深绿色连帽衫的骑行者背着的蓝色双肩包 · Ref 建议阈值 0.25',
    ref:'the all blue backpack that the man with a dark green textured hoodie is wearing',
    en:'person, backpack, bicycle, helmet, bus', zh:'人，双肩包，自行车，头盔，公交车'},
  'zebras.jpg': {group:'WeDetect-Ref · RefCOCOg', recommended:'WeDetect-Ref-2B', note:'右侧正在低头吃草、身边没有其他动物的斑马 · Ref 建议阈值 0.25',
    ref:'the zebra eating grass on the right that is not next to any animals',
    en:'zebra, grass, tree', zh:'斑马，草地，树'},
  'skaters.jpg': {group:'WeDetect-Ref · RefCOCOg', recommended:'WeDetect-Ref-2B', note:'戴绿帽、穿白衣，拿着滑板看手机的男子 · Ref 建议阈值 0.70',
    ref:'the man in the green hat and white shirt using his phone and holding a skateboard',
    en:'person, skateboard, cell phone, hat', zh:'人，滑板，手机，帽子'},
  'giraffes.jpg': {group:'WeDetect-Ref · RefCOCOg', recommended:'WeDetect-Ref-2B', note:'找出左边有两只、右边有一只的长颈鹿 · Ref 建议阈值 0.30',
    ref:'the giraffe standing to the right of two giraffes and to the left of one giraffe',
    en:'giraffe, building, fence', zh:'长颈鹿，建筑，围栏'},
  'bears.jpg': {group:'WeDetect-Ref · RefCOCOg', recommended:'WeDetect-Ref-2B', note:'坐在大熊腿上、系着粉色蝴蝶结的小熊 · Ref 建议阈值 0.60',
    ref:'a small blonde teddy bear with a pink bow sitting in the lap of a larger teddy bear',
    en:'teddy bear, bench, hat, bow', zh:'泰迪熊，长椅，帽子，蝴蝶结'},
};
let scene = 'bus.jpg', source = null, result = null, busy = false, running = false, isVideo = false;
let sourceVersion = 0;
let frames = 0, objectUrl = null, timer = null, toastTimer = null, revision = 0;
const video = $('video'), canvas = $('canvas'), ctx = canvas.getContext('2d');
const capture = document.createElement('canvas');
let promptMode='free', drawingTool='box', regions=[], draft=null, referenceImage=null, referenceExternal=false;
let importedReference=null, importedReferenceFile=null, referenceLoad=0;
let modelCatalog=[], trainingNames=[], trainingFrames=new Map();
let detectionCandidates=null;
let language='en', classInputs={};

function selectedModel(){
  return modelCatalog.find(item=>item.id===$('model-select').value);
}

function fileSize(bytes){
  return bytes>=1e9 ? `${(bytes/1e9).toFixed(2)} GB` : `${Math.ceil(bytes/1e6)} MB`;
}

function updateModelState(){
  const selected=selectedModel();
  if(!selected)return;
  const available=selected.ready_modes.includes(promptMode);
  const bytes=selected.download_bytes?.[promptMode];
  $('model-state').textContent=available?'权重已就绪 · 本机 CPU':
    bytes?`首次检测下载约 ${fileSize(bytes)}`:
    selected.auto_download?'首次检测将下载官方权重':'请运行 setup-detection.command';
  const suffix=promptMode==='free'?(language==='zh'?'-Uni':'-PF'):'';
  $('scenario-name').textContent=selected.label+suffix;
  $('scenario-description').textContent={free:language==='zh'?'无提示 · 中文词表':'无提示 · 英文词表',
    text:language==='zh'?'文本提示 · 中文类别':'文本提示 · 英文类别',visual:'视觉提示 · 矩形框或手绘轮廓',
    ref:'指代表达 · WeDetect-Base-Uni 候选框'}[promptMode];
}

function changeDetector(){
  const selected=selectedModel();
  const ref=selected.modes.includes('ref');
  if(!ref){
    classInputs[language]=$('classes').value;
    language=selected.language;
    $('classes').value=classInputs[language]??scenes[scene][language];
    $('classes-hint').textContent=language==='zh'?'中文名称，以逗号分隔':'英文名称，以逗号分隔';
    updatePromptTags();
  }
  const menu=$('prompt-select');
  for(const item of menu.options){
    item.disabled=item.hidden=!selected.modes.includes(item.value);
    if(item.value==='text')item.textContent=language==='zh'?'中文文本提示':'文本提示';
  }
  $('prompt-hint').textContent=ref?'用一句中英文描述定位目标':language==='en'?'选择模型理解目标的方式':
    selected.modes.includes('free')?'支持中文类别和无提示检测':'仅支持中文文本提示';
  $('free-description').textContent=language==='zh' && selected.modes.includes('free')?
    `使用 ${selected.label}-Uni 提取候选框，再匹配内置中文词表。`:
    '使用官方 Prompt-Free 权重与内置词表识别画面中的目标，无需输入名称或画框。';
  setPromptMode(selected.modes.includes(promptMode)?promptMode:selected.modes[0]);
}

function updateTrainingCount(){
  $('training-count').textContent=`${trainingFrames.size} 张图像`;
  $('export-training').disabled=!trainingFrames.size;
}

function clearTraining(){trainingFrames.clear();trainingNames=[];updateTrainingCount();}

function recordTraining(image,data){
  const seconds=isVideo?video.currentTime:null;
  trainingNames=data.classes;
  trainingFrames.set(seconds??0,{image,filename:$('filename').textContent,seconds,width:data.width,height:data.height,
    detections:data.detections,mode:data.prompt_mode||'text',model:data.model,threshold:data.threshold});
  updateTrainingCount();
}

function updateRegions(){ $('region-status').textContent=regions.length?`已标注 ${regions.length} 个区域 · 同一目标类${drawingTool==='shape'?' · 拖动圆点调整轮廓':''}`:'尚未标注目标'; if(drawingTool==='shape')$('region-status').textContent+=' · 按住鼠标描画，松开自动闭合；也可逐点点击'; }

let dragVertex=null;
function resetRegions(){ regions=[];draft=null;dragVertex=null;updateRegions(); }

async function useCurrentReference(){
  if(!source)return;
  referenceExternal=false;$('reference-source').value='current';$('upload-reference').classList.add('hidden');resetRegions();
  if(isVideo){const frame=document.createElement('canvas');frame.width=video.videoWidth;frame.height=video.videoHeight;frame.getContext('2d').drawImage(video,0,0);const im=new Image();await new Promise(resolve=>{im.onload=resolve;im.src=frame.toDataURL('image/png');});referenceImage=im;}
  else referenceImage=source;
  $('reference-note').textContent=isVideo?'视频参考帧：以当前帧的标注寻找后续帧中的相似目标。':'同图检测：在当前素材中寻找相似目标。';paint();
}

function setPromptMode(mode){
  if(busy){$('prompt-select').value=promptMode;return;}stop();revision++;promptMode=mode;draft=null;dragVertex=null;
  $('prompt-select').value=mode;
  const sidebar=document.querySelector('#see-view aside');
  const parameters=sidebar.querySelector('.parameters');
  if(mode==='free')sidebar.append(parameters);else sidebar.prepend(parameters);
  for(const value of ['text','visual','free','ref'])$(value+'-settings').classList.toggle('hidden',value!==mode);
  $('prompt-mode-label').textContent={text:'TEXT PROMPT',visual:'VISUAL PROMPT',free:'PROMPT-FREE',ref:'REFERRING EXPRESSION'}[mode];
  $('reference-panel').classList.toggle('hidden',mode!=='visual');updateModelState();clearTraining();clearResults();
  if(mode==='visual'&&!referenceImage&&!referenceExternal)useCurrentReference();else paint();
}

function paintReference(){
  if(promptMode!=='visual')return;
  $('reference-preview').classList.toggle('has-image',Boolean(referenceImage));
  $('upload-reference').classList.toggle('hidden',!referenceExternal);
  $('upload-reference').textContent=referenceImage?'更换参考图片':'选择参考图片';
  $('enlarge-reference').disabled=!referenceImage;
  for(const target of [$('ref-thumb'),$('ref-editor')]){
    if(target.id==='ref-editor'&&!$('ref-dialog').open)continue;
    if(!referenceImage){target.getContext('2d').clearRect(0,0,target.width,target.height);continue;}
    target.width=referenceImage.naturalWidth;target.height=referenceImage.naturalHeight;
    const ctx=target.getContext('2d');ctx.drawImage(referenceImage,0,0);
    drawRegions(ctx,target.width);
  }
}

function drawRegions(c, width){
  c.save();
  const scale = width / 800;
  regions.forEach((r, idx) => {
    c.strokeStyle = '#ffd47a';
    c.fillStyle = '#ffd47a33';
    c.lineWidth = Math.max(2, 2 * scale);
    if(!Array.isArray(r[0])){
      const [x1, y1, x2, y2] = r;
      c.fillRect(x1, y1, x2 - x1, y2 - y1);
      c.strokeRect(x1, y1, x2 - x1, y2 - y1);
    } else {
      c.beginPath();
      r.forEach(([x, y], i) => i === 0 ? c.moveTo(x, y) : c.lineTo(x, y));
      c.closePath();
      c.fill();
      c.stroke();
      r.forEach(([x, y]) => {
        c.fillStyle = '#fff';
        c.beginPath();
        c.arc(x, y, Math.max(4, 4 * scale), 0, Math.PI * 2);
        c.fill();
      });
    }
  });
  if(draft){
    c.strokeStyle = '#50e5c2';
    c.fillStyle = '#50e5c233';
    c.lineWidth = Math.max(2, 2 * scale);
    if(drawingTool === 'box'){
      const [x1, y1, x2, y2] = draft;
      c.fillRect(x1, y1, x2 - x1, y2 - y1);
      c.strokeRect(x1, y1, x2 - x1, y2 - y1);
    } else {
      c.beginPath();
      draft.forEach(([x, y], i) => i === 0 ? c.moveTo(x, y) : c.lineTo(x, y));
      if(draft.length>=3){c.closePath();c.fill();}
      c.stroke();
    }
  }
  c.restore();
}

function clearResults(){
  result = null;
  detectionCandidates = null;
  frames = 0;
  $('frame-count').textContent = '0 帧已分析';
  $('mode').textContent = '等待检测';
  $('count').textContent = '—';
  $('categories').textContent = '—';
  $('latency').textContent = '—';
  $('result-origin').textContent = '等待真实推理';
  $('bars').innerHTML = '<p class="empty">点击「开始检测」分析当前画面</p>';
  $('log').innerHTML = '<div class="log-empty">检测完成后，在这里查看目标明细</div>';
  paint();
}

function stop(){
  if(busy && promptMode==='ref') revision++;
  running = false;
  busy = false;
  $('ref-query').readOnly = false;
  $('detect-example').disabled = $('model-select').disabled = false;
  if(isVideo){ video.pause(); }
  $('run').classList.remove('running');
  $('run').querySelector('span').textContent = '开始检测';
  if($('mode').textContent==='正在检测...')$('mode').textContent = '等待检测';
  $('loading').classList.add('hidden');
}

async function loadScene(s){
  if(busy){ showToast('请在本次检测完成后加载示例'); return; }
  const version = ++sourceVersion;
  const cfg = scenes[s];
  const im = new Image();
  im.src = cfg.image || '/assets/detect/' + s;
  try {
    await im.decode();
  } catch {
    if(version === sourceVersion) showToast('示例图片加载失败，请重试');
    return;
  }
  if(version !== sourceVersion) return;
  stop();
  if(objectUrl){ URL.revokeObjectURL(objectUrl); objectUrl = null; }
  $('file').value = '';
  scene = s;
  isVideo = false;
  source = im;
  video.hidden = true;
  canvas.hidden = false;
  canvas.width = im.naturalWidth;
  canvas.height = im.naturalHeight;
  $('media-kind').textContent = '图片';
  $('filename').textContent = s;
  $('source-note').textContent = cfg.note ? `${cfg.group} · ${cfg.note}` : 'Ultralytics 官方示例';
  $('resolution').textContent = `${im.naturalWidth} × ${im.naturalHeight}`;
  classInputs = {};
  $('classes').value = cfg[language];
  $('ref-query').value = cfg.ref;
  updatePromptTags();
  clearTraining();
  if(!referenceExternal) useCurrentReference();
  clearResults();
}

function updatePromptTags(){
  const tags = $('prompt-tags');
  tags.innerHTML = '';
  $('classes').value.split(/[,，]/).map(s => s.trim()).filter(Boolean).forEach(name => {
    const span = document.createElement('span');
    span.textContent = name;
    tags.appendChild(span);
  });
}

function showToast(msg){
  const t = $('toast');
  t.textContent = msg;
  t.classList.remove('hidden');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.add('hidden'), 3000);
}

function classColor(id){
  return palette[id % palette.length];
}

function paint(){
  paintReference();
  if(!source) return;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(source, 0, 0, canvas.width, canvas.height);

  if(!result || !$('boxes').checked) return;
  const dets = result.detections || [];
  const scale = Math.max(1, canvas.width / (canvas.clientWidth || canvas.width),
    canvas.height / (canvas.clientHeight || canvas.height));
  ctx.font = `bold ${12 * scale}px sans-serif`;
  dets.forEach(d => {
    const [x1, y1, x2, y2] = d.box;
    const color = classColor(d.class_id);
    ctx.strokeStyle = color;
    ctx.fillStyle = color + '22';
    ctx.lineWidth = 2;
    ctx.fillRect(x1, y1, x2 - x1, y2 - y1);
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
  });

  // Keep every box, giving higher-confidence labels first choice of space.
  const labels = [];
  const visual = result.prompt_mode === 'visual';
  const height = 18 * scale;
  for(const d of [...dets].sort((a,b)=>b.confidence-a.confidence)){
    const [x1, y1, x2, y2] = d.box;
    const name = result.prompt_mode==='ref' && d.label.length>20 ? d.label.slice(0,20)+'…' : d.label;
    const score = `${(d.confidence * 100).toFixed(0)}%`;
    const full = `${name} ${score}`;
    // Visual prompts share one class. Try other corners, then just the score.
    for(const label of visual ? [full,score] : [full]){
      const width = ctx.measureText(label).width + 8 * scale;
      if(visual && width > canvas.width)continue;
      const left = Math.max(0, Math.min(x1, canvas.width - width));
      const above = Math.max(0, y1 - height);
      const positions = [[left,above]];
      if(visual){
        const right = Math.max(0, x2 - width);
        const below = Math.min(y2, canvas.height - height);
        positions.push([right,above], [left,below], [right,below]);
      }
      const position = positions.find(([x,y])=>!labels.some(r=>
        x<r.right && x+width>r.x && y<r.bottom && y+height>r.y));
      if(!position)continue;
      const [x,y] = position;
      labels.push({x,y,right:x+width,bottom:y+height});
      ctx.fillStyle = classColor(d.class_id);
      ctx.fillRect(x, y, width, height);
      ctx.fillStyle = '#080d13';
      ctx.fillText(label, x + 4 * scale, y + 13 * scale);
      break;
    }
  }
}

function applyVisualLabel(data){
  if(data.prompt_mode!=='visual'&&data.mode!=='visual')return;
  const name=$('visual-label').value.trim()||'object0';
  data.classes=[name];
  data.detections.forEach(d=>{d.label=name;});
}

function updateVisualLabel(){
  for(const frame of trainingFrames.values())applyVisualLabel(frame);
  if([...trainingFrames.values()].some(frame=>frame.mode==='visual'))trainingNames=[$('visual-label').value.trim()||'object0'];
  if(detectionCandidates)applyVisualLabel(detectionCandidates);
  if(result&&result.prompt_mode==='visual')renderDetections(detectionCandidates||result,false);
}

function filterDetections(data){
  const threshold=Number($('confidence').value);
  return {...data, inference_threshold:data.inference_threshold??data.threshold,
    threshold, detections:data.detections.filter(d=>d.confidence>=threshold)};
}

function updateConfidence(){
  $('confidence-value').textContent=Number($('confidence').value).toFixed(2);
  if(detectionCandidates)renderDetections(detectionCandidates,false);
}

function renderDetections(data, countFrame=true){
  applyVisualLabel(data);
  if(countFrame)detectionCandidates=data;
  data=filterDetections(data);
  result = data;
  const dets = data.detections || [];
  $('count').textContent = dets.length;
  $('latency').textContent = data.inference_ms;
  $('scenario-name').textContent = data.model;
  $('result-origin').textContent = `模型推理耗时 ${data.inference_ms} ms · ${data.model}`;
  $('frame-count').textContent = `${countFrame?++frames:frames} 帧已分析`;

  // 类别分布
  const counts = Object.create(null);
  dets.forEach(d => {
    counts[d.label] ??= {count:0, color:classColor(d.class_id)};
    counts[d.label].count++;
  });
  const classes = Object.keys(counts);
  $('categories').textContent = classes.length;
  const bars = $('bars');
  bars.innerHTML = '';
  if(!classes.length){
    bars.innerHTML = '<p class="empty">未识别到任何目标</p>';
  } else {
    const maxVal = Math.max(...classes.map(name => counts[name].count));
    classes.forEach(name => {
      const {count:val, color} = counts[name];
      const div = document.createElement('div');
      div.className = 'bar-row';
      const pct = (val / maxVal * 100).toFixed(0);
      div.innerHTML = `<span class="bar-label"></span><div class="bar-track"><div class="bar-fill" style="width:${pct}%;background:${color}"></div></div><span class="bar-val">${val}</span>`;
      div.querySelector('.bar-label').textContent=name;
      bars.appendChild(div);
    });
  }

  // 记录列表
  const log = $('log');
  log.innerHTML = '';
  if(!dets.length){
    log.innerHTML = '<div class="log-empty">当前画面未检测到目标</div>';
  } else {
    dets.forEach(d => {
      const row = document.createElement('div');
      row.className = 'log-row';
      row.innerHTML = `<span><b></b></span><span>${(d.confidence*100).toFixed(1)}%</span><span class="subtle">[${d.box.map(Math.round).join(', ')}]</span><span class="tag">检出</span>`;
      row.querySelector('b').textContent=d.label;
      log.appendChild(row);
    });
  }
  paint();
}

async function detectCurrentFrame(){
  if(!source) return;
  if(promptMode==='ref'&&!$('ref-query').value.trim()){showToast('请先输入目标描述');return;}
  if(promptMode==='text'&&!$('classes').value.replace(/[,，]/g,'').trim()){showToast('请先输入目标类别');return;}
  if(promptMode==='visual'&&(!referenceImage||!regions.length)){showToast('请先选择参考图并标注目标');return;}
  const requestRevision=revision;
  $('ref-query').readOnly = promptMode==='ref';
  busy = true;
  $('detect-example').disabled = $('model-select').disabled = true;
  $('loading').classList.remove('hidden');
  $('mode').textContent = '正在检测...';

  const formData = new FormData();
  let imageBlob = null;
  if(isVideo){
    capture.width = video.videoWidth;
    capture.height = video.videoHeight;
    capture.getContext('2d').drawImage(video, 0, 0);
    imageBlob = await new Promise(r => capture.toBlob(r, 'image/jpeg', 0.9));
  } else if($('file').files[0]){
    imageBlob = $('file').files[0];
  } else {
    imageBlob = await fetch(source.src).then(r => r.blob());
  }

  if(!imageBlob){
    busy = false;
    $('detect-example').disabled = $('model-select').disabled = false;
    $('loading').classList.add('hidden');
    showToast('请先导入图片或视频');
    return;
  }

  formData.append('file', imageBlob, 'frame.jpg');
  if(promptMode==='ref')formData.append('query', $('ref-query').value.trim());
  else formData.append('classes', $('classes').value);
  // Cache candidates down to the slider minimum; display filtering stays local.
  formData.append('confidence', '0.05');
  formData.append('prompt_mode', promptMode);
  formData.append('model_id', $('model-select').value);

  if(promptMode === 'visual'){
    formData.append('visual', JSON.stringify({kind: drawingTool, regions}));
    if(referenceExternal && importedReferenceFile){
      formData.append('reference', importedReferenceFile);
    }
  }

  const bytes=selectedModel()?.download_bytes?.[promptMode];
  const title=$('loading').querySelector('b'), hint=$('loading').querySelector('small');
  title.textContent=bytes?'正在下载模型权重':'正在理解画面';
  hint.textContent=bytes?`约 ${fileSize(bytes)} · 下载并校验后自动检测`:
    promptMode==='ref'?'正在匹配目标描述，本机 CPU 推理可能需要数十秒':'首次加载模型或构建无提示词表可能需要较长时间';
  const progress=bytes && setInterval(async ()=>{
    const state=await fetch('/api/health').then(r=>r.json()).catch(()=>null);
    if(!state || !busy || requestRevision!==revision)return;
    const d=state.download;
    if(d){
      title.textContent=d.received===d.total?'正在校验权重':'正在下载模型权重';
      hint.textContent=`${d.file} · ${Math.floor(100*d.received/d.total)}% / ${fileSize(d.total)}`;
    }else if(state.models.find(m=>m.id===formData.get('model_id')).ready_modes.includes(promptMode)){
      title.textContent='正在理解画面';
      hint.textContent='权重已就绪，正在本机加载模型并检测';
    }
  },1000);
  try {
    const res = await fetch('/api/detect', {method: 'POST', body: formData});
    if(!res.ok){
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `HTTP ${res.status}`);
    }
    const data = await res.json();
    if(requestRevision!==revision)return;
    renderDetections(data);
    recordTraining(imageBlob, data);
    $('mode').textContent = '检测完成';
  } catch(e){
    console.error(e);
    showToast(`检测失败: ${e.message}`);
    $('mode').textContent = '检测异常';
  } finally {
    if(progress){
      clearInterval(progress);
      const state=await fetch('/api/health').then(r=>r.json()).catch(()=>null);
      if(state){
        modelCatalog=state.models;
        updateModelState();
      }
    }
    busy = false;
    $('detect-example').disabled = $('model-select').disabled = false;
    $('loading').classList.add('hidden');
  }
}

async function loop(){
  if(!running || !isVideo) return;
  if(video.paused || video.ended){ stop(); return; }
  await detectCurrentFrame();
  if(!running) return;
  video.currentTime = Math.min(video.duration, video.currentTime + 0.5);
  if(video.currentTime >= video.duration){ stop(); showToast('视频分析完毕'); return; }
  video.onseeked = () => {
    video.onseeked = null;
    loop();
  };
}

function toggleRun(){
  if(running){ stop(); return; }
  if(!source){ showToast('请先选择场景或导入素材'); return; }
  running = true;
  $('run').classList.add('running');
  $('run').querySelector('span').textContent = '停止检测';
  if(isVideo){
    video.play().catch(() => {});
    loop();
  } else {
    detectCurrentFrame().finally(() => stop());
  }
}

// Simplify both halves of a closed stroke, preserving its major corners.
function simplifyContour(points, tolerance){
  function distance(p,a,b){
    const dx=b[0]-a[0],dy=b[1]-a[1];
    const t=dx||dy?Math.max(0,Math.min(1,((p[0]-a[0])*dx+(p[1]-a[1])*dy)/(dx*dx+dy*dy))):0;
    return Math.hypot(p[0]-a[0]-t*dx,p[1]-a[1]-t*dy);
  }
  function simplify(line){
    let farthest=0,index=0;
    for(let i=1;i<line.length-1;i++){
      const d=distance(line[i],line[0],line[line.length-1]);
      if(d>farthest){farthest=d;index=i;}
    }
    if(farthest<=tolerance)return [line[0],line[line.length-1]];
    return [...simplify(line.slice(0,index+1)).slice(0,-1),...simplify(line.slice(index))];
  }
  const ring=points.slice();
  if(ring.length>3&&distance(ring[ring.length-1],ring[0],ring[0])<tolerance)ring.pop();
  let split=1;
  for(let i=2;i<ring.length;i++){
    if(distance(ring[i],ring[0],ring[0])>distance(ring[split],ring[0],ring[0]))split=i;
  }
  const result=[...simplify(ring.slice(0,split+1)).slice(0,-1),...simplify([...ring.slice(split),ring[0]]).slice(0,-1)];
  // Keep at least three points even for very small strokes.
  if(result.length<3){
    let third=ring.findIndex((_,i)=>i!==0&&i!==split);
    for(let i=1;i<ring.length;i++){
      if(i!==split&&distance(ring[i],ring[0],ring[split])>distance(ring[third],ring[0],ring[split]))third=i;
    }
    return [0,split,third].sort((a,b)=>a-b).map(i=>ring[i]);
  }
  return result;
}

// 坐标按 object-fit: contain 的实际图像区域换算，排除画布留白。
function setupDrawing(el){
  let start=null, pointer=null, tracing=false, draftLength=0;
  function position(e, clamp=false){
    const r=el.getBoundingClientRect();
    const scale=Math.min(r.width/el.width,r.height/el.height);
    const x=(e.clientX-r.left-(r.width-el.width*scale)/2)/scale;
    const y=(e.clientY-r.top-(r.height-el.height*scale)/2)/scale;
    if(!clamp&&(x<0||y<0||x>el.width||y>el.height))return null;
    return {point:[Math.max(0,Math.min(el.width,x)),Math.max(0,Math.min(el.height,y))],radius:10/scale};
  }
  function finishShape(){
    if(!draft||draft.length<3)return;
    regions.push(draft);draft=null;updateRegions();paintReference();
  }
  el.addEventListener('pointerdown', e=>{
    if(promptMode!=='visual'||!referenceImage||e.button!==0||pointer!==null)return;
    const pos=position(e);if(!pos)return;
    const [x,y]=pos.point;
    tracing=false;draftLength=draft?draft.length:0;
    if(drawingTool==='shape'){
      if(!draft){
        for(let i=regions.length-1;i>=0;i--){
          if(!Array.isArray(regions[i][0]))continue;
          const vertex=regions[i].findIndex(p=>Math.hypot(p[0]-x,p[1]-y)<=pos.radius);
          if(vertex!==-1){dragVertex={region:i,vertex};break;}
        }
      }
      if(!dragVertex){
        if(draft&&draft.length>=3&&Math.hypot(draft[0][0]-x,draft[0][1]-y)<=pos.radius){finishShape();return;}
        if(e.detail===2){finishShape();return;}
        if(!draft)draft=[];
        draft.push([x,y]);
      }
    }else{start=[x,y];draft=[x,y,x,y];}
    pointer=e.pointerId;el.setPointerCapture(pointer);paintReference();
  });
  el.addEventListener('pointermove', e=>{
    if(e.pointerId!==pointer)return;
    const {point:[x,y],radius}=position(e,true);
    if(dragVertex)regions[dragVertex.region][dragVertex.vertex]=[x,y];
    else if(start)draft=[Math.min(start[0],x),Math.min(start[1],y),Math.max(start[0],x),Math.max(start[1],y)];
    else if(drawingTool==='shape'&&draft){
      const last=draft[draft.length-1];
      // Sample every six screen pixels to keep the contour easy to edit.
      if(Math.hypot(x-last[0],y-last[1])<radius*0.6)return;
      draft.push([x,y]);tracing=true;
    }else return;
    paintReference();
  });
  function release(e){
    if(e.pointerId!==pointer)return;
    if(start&&draft){
      if(e.type!=='pointercancel'&&draft[2]-draft[0]>5&&draft[3]-draft[1]>5)regions.push(draft);
      draft=null;
    }
    if(drawingTool==='shape'&&!dragVertex&&draft){
      if(e.type==='pointercancel'){draft=draftLength?draft.slice(0,draftLength):null;}
      else if(tracing){
        const {point,radius}=position(e,true);
        const last=draft[draft.length-1];
        if(Math.hypot(point[0]-last[0],point[1]-last[1])>radius*0.2)draft.push(point);
        if(draft.length>=3){draft=simplifyContour(draft,radius*0.8);finishShape();}else draft=null;
      }
    }
    start=null;dragVertex=null;pointer=null;tracing=false;
    if(el.hasPointerCapture(e.pointerId))el.releasePointerCapture(e.pointerId);
    updateRegions();paintReference();
  }
  el.addEventListener('pointerup',release);
  el.addEventListener('pointercancel',release);
  el.addEventListener('dblclick',()=>{if(drawingTool==='shape')finishShape();});
}

function populateModelSelect(select, models, label = model => model.label) {
  const previous = select.value;
  const groups = new Map();
  for (const model of models) {
    let family;
    if (model.id.startsWith('relsgg-')) {
      family = model.id.startsWith('relsgg-vit') ? 'RelSGG · ViT' : 'RelSGG · ConvNeXt';
    } else {
      family = model.label.slice(0, model.label.lastIndexOf('-'));
    }
    if (!groups.has(family)) {
      const group = document.createElement('optgroup');
      group.label = family;
      groups.set(family, group);
    }
    groups.get(family).append(new Option(label(model), model.id));
  }
  select.replaceChildren(...groups.values());
  if (models.some(model => model.id === previous)) select.value = previous;
}

window.addEventListener('DOMContentLoaded', async () => {
  // 模型状态与拉取
  fetch('/api/health').then(r => r.json()).then(data => {
    modelCatalog = data.models || [];
    populateModelSelect($('model-select'), modelCatalog);
    $('connection').innerHTML = '<i></i>已连接';
    changeDetector();
  }).catch(() => {
    $('connection').innerHTML = '<i style="background:#fa86a2"></i>未连接';
  });

  $('model-select').addEventListener('change', changeDetector);
  for(const [name, cfg] of Object.entries(scenes)){
    $('detect-example').add(new Option(`${name}(${cfg.recommended})`, name));
  }
  $('detect-example').addEventListener('change', e => loadScene(e.target.value));
  $('prompt-select').addEventListener('change', e => setPromptMode(e.target.value));

  $('confidence').addEventListener('input', updateConfidence);
  updateConfidence();
  $('classes').addEventListener('input', updatePromptTags);
  $('ref-query').addEventListener('input', () => {
    if(detectionCandidates){clearTraining();clearResults();}
  });
  $('visual-label').addEventListener('input', updateVisualLabel);

  $('run').addEventListener('click', toggleRun);
  $('upload').addEventListener('click', () => $('file').click());
  $('file').addEventListener('change', e => {
    const file = e.target.files[0];
    if(!file) return;
    const version = ++sourceVersion;
    if(objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = URL.createObjectURL(file);
    $('detect-example').selectedIndex = -1;
    $('ref-query').value = '';
    $('filename').textContent = file.name;
    $('source-note').textContent = '客户本地素材';
    stop();
    clearTraining();
    clearResults();

    if(file.type.startsWith('video/')){
      isVideo = true;
      video.src = objectUrl;
      video.hidden = false;
      canvas.hidden = false;
      $('media-kind').textContent = '视频';
      video.onloadedmetadata = () => {
        if(version !== sourceVersion) return;
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
        $('resolution').textContent = `${video.videoWidth} × ${video.videoHeight}`;
        source = video;
        if(!referenceExternal)useCurrentReference();
      };
    } else {
      isVideo = false;
      video.hidden = true;
      canvas.hidden = false;
      $('media-kind').textContent = '图片';
      const im = new Image();
      im.onload = () => {
        if(version !== sourceVersion) return;
        canvas.width = im.naturalWidth;
        canvas.height = im.naturalHeight;
        $('resolution').textContent = `${im.naturalWidth} × ${im.naturalHeight}`;
        source = im;
        if(!referenceExternal)useCurrentReference();
        paint();
      };
      im.src = objectUrl;
    }
  });

  $('boxes').addEventListener('change', paint);
  $('export-image').addEventListener('click', () => {
    const a = document.createElement('a');
    a.download = `detection_${Date.now()}.png`;
    a.href = canvas.toDataURL('image/png');
    a.click();
    showToast('已保存当前截图');
  });

  $('export-json').addEventListener('click', () => {
    if(!result){ showToast('暂无检测数据'); return; }
    const blob = new Blob([JSON.stringify(result, null, 2)], {type: 'application/json'});
    const a = document.createElement('a');
    a.download = `detection_${Date.now()}.json`;
    a.href = URL.createObjectURL(blob);
    a.click();
    showToast('已导出 JSON');
  });

  $('export-training').addEventListener('click', async () => {
    if(!trainingFrames.size) return;
    const format = $('train-format').value;
    const zipBlob = await buildTrainingZip(format, Array.from(trainingFrames.values(), filterDetections), trainingNames, '');
    const a = document.createElement('a');
    a.download = `${format.toUpperCase()}_dataset_${Date.now()}.zip`;
    a.href = URL.createObjectURL(zipBlob);
    a.click();
    showToast('已导出训练数据集');
  });

  // 参考图相关
  function setDrawingTool(tool){
    if(tool!==drawingTool){
      regions=regions.map(r=>tool==='shape'?[[r[0],r[1]],[r[2],r[1]],[r[2],r[3]],[r[0],r[3]]]:[Math.min(...r.map(p=>p[0])),Math.min(...r.map(p=>p[1])),Math.max(...r.map(p=>p[0])),Math.max(...r.map(p=>p[1]))]);
      draft=null;dragVertex=null;
    }
    drawingTool=tool;
    $('drawing-tool').value=tool;
    updateRegions();paintReference();
  }
  $('drawing-tool').addEventListener('change',e=>setDrawingTool(e.target.value));
  $('undo-region').addEventListener('click',()=>{if(draft){draft.pop();if(!draft.length)draft=null;}else regions.pop();updateRegions();paintReference();});
  $('clear-regions').addEventListener('click', () => { resetRegions(); paintReference(); });
  $('reference-source').addEventListener('change',e=>{
    if(busy){e.target.value=referenceExternal?'imported':'current';return;}
    referenceLoad++;
    resetRegions();clearTraining();clearResults();
    referenceExternal=e.target.value==='imported';
    $('upload-reference').classList.toggle('hidden',!referenceExternal);
    if(referenceExternal){
      referenceImage=importedReference;
      $('reference-note').textContent=referenceImage?'跨图检测：使用导入参考图中的标注寻找目标。':'请点击「选择参考图片」导入图片，再标注目标。';
      paintReference();
    }else useCurrentReference();
  });
  $('upload-reference').addEventListener('click', () => $('reference-file').click());
  $('reference-file').addEventListener('change', e => {
    const file = e.target.files[0];
    if(!file) return;
    if(busy){showToast('请等待本次检测完成后更换参考图');return;}
    const token=++referenceLoad,url=URL.createObjectURL(file);
    const im = new Image();
    im.onload = () => {
      URL.revokeObjectURL(url);
      if(token!==referenceLoad||!referenceExternal)return;
      importedReference=im;importedReferenceFile=file;referenceImage=im;
      resetRegions();clearTraining();clearResults();
      $('reference-note').textContent='跨图检测：使用导入参考图中的标注寻找目标。';
      paintReference();
    };
    im.onerror=()=>{URL.revokeObjectURL(url);showToast('无法读取参考图，请重新选择图片');};
    im.src = url;
    e.target.value='';
  });
  $('enlarge-reference').addEventListener('click', () => { $('ref-dialog').showModal(); paintReference(); });
  $('close-ref').addEventListener('click', () => $('ref-dialog').close());

  setupDrawing($('ref-thumb'));
  setupDrawing($('ref-editor'));

  $('fullscreen').addEventListener('click', () => {
    if(!document.fullscreenElement) document.documentElement.requestFullscreen().catch(()=>{});
    else document.exitFullscreen().catch(()=>{});
  });

  // 默认加载城市街景
  await loadScene('bus.jpg');
});
