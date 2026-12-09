(() => {
  const $=id=>document.getElementById(id), canvas=$('sam-canvas'), ctx=canvas.getContext('2d');
  let image=null,blob=null,points=[],labels=[],box=null,history=[],draft=null,start=null,pointer=null;
  let data=null,selected=-1,maskImages=[],busy=false,loadVersion=0,toastTimer;
  const conceptExamples={
    court:['person','shoe'],
    groceries:['paper bag'],
    truck:['truck','wheel'],
    dancers:['person','white shirt'],
    cars:['car','wheel'],
    dog:['dog'],
    bedroom:['person','bed'],
    pca_dog:['dog'],
    foreground_cat:['cat'],
    image_left:['cow'],
    image_right:['donkey'],
  };
  const tasks = {
    panoptic: '同时标记场景区域和各个物体实例，使用 COCO 133 类。',
    semantic: '按 ADE20K 的 150 个类别逐像素分类，同一类别共用一种颜色。',
    instance: '分别提取 COCO 80 类目标中的每个实例，显示置信度达到 0.5 的结果。'
  };
  let loadedExample=null, configurationVersion=0;
  function showPresets(){
    const list=$('concept-presets');
    list.replaceChildren();
    if($('sam-model').value!=='sam3')return;
    for(const word of conceptExamples[loadedExample]||[]){
      const button=document.createElement('button');
      button.textContent=word;
      button.onclick=()=>{$('sam-text').value=word;clearResult();paint();};
      list.append(button);
    }
  }
  const colors=[[80,229,194],[88,189,255],[211,154,255],[245,207,112],[250,134,162],[155,222,115]];
  let allMasks=null,highlight=null,animation=null,pulseStart=0;
  function stopPulse(){if(animation!==null)cancelAnimationFrame(animation);animation=null;pulseStart=0;}
  function pulse(){stopPulse();pulseStart=performance.now();function tick(now){paint(now);if(now-pulseStart<4800)animation=requestAnimationFrame(tick);else{stopPulse();paint();}}animation=requestAnimationFrame(tick);}
  function composeMasks(){allMasks=document.createElement('canvas');allMasks.width=canvas.width;allMasks.height=canvas.height;const c=allMasks.getContext('2d');data.masks.map((m,i)=>({m,i})).sort((a,b)=>b.m.area-a.m.area).forEach(({i})=>c.drawImage(maskImages[i],0,0));}
  function selectMask(i){selected=i;highlight=document.createElement('canvas');highlight.width=canvas.width;highlight.height=canvas.height;const c=highlight.getContext('2d');c.drawImage(maskImages[i],0,0);c.globalCompositeOperation='source-in';c.fillStyle='#fff';c.fillRect(0,0,canvas.width,canvas.height);render();exportState();pulse();}
  function toast(text){$('toast').textContent=text;$('toast').classList.remove('hidden');clearTimeout(toastTimer);toastTimer=setTimeout(()=>$('toast').classList.add('hidden'),3500);}
  function lock(value){busy=value;document.querySelectorAll('#image-workspace button,#sam-tool,#sam-text,#sam-file,#sam-example').forEach(e=>e.disabled=value);$('sam-loading').classList.toggle('hidden',!value);$('sam-tool').disabled=value||$('sam-mode').value!=='prompt';exportState();}
  function exportState(){for(const id of ['export-mask','export-cutout','export-json'])$(id).disabled=busy||!data?.masks.length||selected<0;}
  function clearResult(){stopPulse();data=null;selected=-1;maskImages=[];allMasks=null;highlight=null;$('mask-list').innerHTML='<p class="empty">分割完成后选择候选掩膜</p>';$('mask-count').textContent='—';$('elapsed').textContent='—';$('status').textContent='待分割';exportState();}
  function update(){ $('prompt-count').textContent=`${points.length} 个点 · ${box?'已框选':'无框选'}`;paint(); }
  function remember(){history.push({points:points.map(p=>p.slice()),labels:[...labels],box:box?.slice()||null});}
  function paint(now=performance.now()){
    if(!image)return;ctx.clearRect(0,0,canvas.width,canvas.height);ctx.drawImage(image,0,0);
    const overlay=data && data.mode!=='prompt'?allMasks:maskImages[selected];
    if(overlay){ctx.save();ctx.globalAlpha=Number($('opacity').value);ctx.drawImage(overlay,0,0);ctx.restore();}
    if(pulseStart&&highlight){ctx.save();ctx.globalAlpha=0.2+0.5*(0.5-0.5*Math.cos((now-pulseStart)*Math.PI/800));ctx.drawImage(highlight,0,0);ctx.restore();}
    const rect=canvas.getBoundingClientRect(), scale=Math.min(rect.width/canvas.width,rect.height/canvas.height)||1;
    points.forEach((p,i)=>{ctx.beginPath();ctx.arc(p[0],p[1],5/scale,0,Math.PI*2);ctx.fillStyle=labels[i]?'#50e5c2':'#ff739a';ctx.fill();ctx.strokeStyle='#fff';ctx.lineWidth=1.5/scale;ctx.stroke();});
    const b=draft||box;if(b){ctx.strokeStyle='#ffd47a';ctx.lineWidth=2/scale;ctx.strokeRect(b[0],b[1],b[2]-b[0],b[3]-b[1]);}
  }
  function position(e,clamp=false){const r=canvas.getBoundingClientRect(),s=Math.min(r.width/canvas.width,r.height/canvas.height);let x=(e.clientX-r.left-(r.width-canvas.width*s)/2)/s,y=(e.clientY-r.top-(r.height-canvas.height*s)/2)/s;if(!clamp&&(x<0||y<0||x>=canvas.width||y>=canvas.height))return null;return [Math.max(0,Math.min(canvas.width-1,x)),Math.max(0,Math.min(canvas.height-1,y))];}
  canvas.addEventListener('pointerdown',e=>{
    if(busy||!image||$('sam-mode').value!=='prompt'||pointer!==null||e.button!==0)return;
    const p=position(e);if(!p)return;
    if($('sam-tool').value==='box'){start=p;draft=[...p,...p];pointer=e.pointerId;canvas.setPointerCapture(pointer);}
    else{if(points.length>=64){toast('最多添加 64 个提示点');return;}remember();points.push(p);labels.push($('sam-tool').value==='positive'?1:0);clearResult();update();}
  });
  canvas.addEventListener('pointermove',e=>{if(e.pointerId!==pointer)return;const p=position(e,true);draft=[Math.min(start[0],p[0]),Math.min(start[1],p[1]),Math.max(start[0],p[0]),Math.max(start[1],p[1])];paint();});
  function release(e){if(e.pointerId!==pointer)return;if(e.type!=='pointercancel'&&draft[2]-draft[0]>2&&draft[3]-draft[1]>2){remember();box=draft;clearResult();}draft=null;start=null;pointer=null;if(canvas.hasPointerCapture(e.pointerId))canvas.releasePointerCapture(e.pointerId);update();}
  canvas.addEventListener('pointerup',release);canvas.addEventListener('pointercancel',release);
  async function load(file,name,example=null){
    if(busy)return;const version=++loadVersion;const url=URL.createObjectURL(file);const next=new Image();
    try{await new Promise((resolve,reject)=>{next.onload=resolve;next.onerror=()=>reject(Error('无法读取图片'));next.src=url;});if(version!==loadVersion)return;
      const s=Math.min(1,1600/Math.max(next.naturalWidth,next.naturalHeight));const input=document.createElement('canvas');input.width=Math.round(next.naturalWidth*s);input.height=Math.round(next.naturalHeight*s);input.getContext('2d').drawImage(next,0,0,input.width,input.height);
      const converted=await new Promise(r=>input.toBlob(r,'image/png'));if(version!==loadVersion)return;
      loadedExample=example;
      if($('sam-model').value==='sam3'&&conceptExamples[example])$('sam-text').value=conceptExamples[example][0];
      showPresets();
      image=input;blob=converted;canvas.width=input.width;canvas.height=input.height;points=[];labels=[];box=null;history=[];clearResult();$('file-name').textContent=name;$('sam-resolution').textContent=$('size').textContent=`${input.width} × ${input.height}`;update();if(s<1)toast('图片已等比缩小至最长边 1600 像素，导出使用此尺寸');
    }finally{URL.revokeObjectURL(url);}
  }
  async function status(){
    const model=$('sam-model').value, mode=$('sam-mode').value, dino=model==='eomt';
    try {
      const response=await fetch(dino?'/api/eomt/status':'/api/segment/status');
      if(!response.ok)throw Error();
      const state=await response.json();
      if(model!==$('sam-model').value || mode!==$('sam-mode').value)return;
      $('connection').textContent='已连接';
      if(dino){
        const item=state[mode];
        $('model-state').textContent=item.missing.length?'待安装：'+item.missing.join('、'):'权重已就绪 · 本机 CPU';
        $('sam-run').disabled=busy || item.missing.length>0;
      }else{
        const m=state.models?.find(m=>m.id===model);
        $('model-state').textContent=m?(m.ready?'权重已就绪 · 本机 CPU':m.note):(state.installed?'权重已就绪 · 本机 CPU':'请先运行 setup-segment.command');
        $('sam-run').disabled=busy;
        if(state.progress && $('status').textContent==='正在分割')$('progress').textContent=state.progress;
      }
    }catch{
      if(model!==$('sam-model').value || mode!==$('sam-mode').value)return;
      $('connection').textContent='服务未连接';$('model-state').textContent='请启动或重启本地服务';
      if(dino)$('sam-run').disabled=true;
    }
  }
  async function dinoResult(form,mode){
    form.append('task',mode);
    const response=await fetch('/api/eomt',{method:'POST',body:form});
    const result=await response.json();
    if(!response.ok)throw Error(result.detail||'分割失败');
    const masks=await Promise.all(result.regions.map(async region=>{
      const img=new Image();img.src='data:image/png;base64,'+region.png;await img.decode();
      const c=document.createElement('canvas');c.width=result.width;c.height=result.height;
      const x=c.getContext('2d');x.imageSmoothingEnabled=false;x.drawImage(img,0,0,c.width,c.height);
      const pixels=x.getImageData(0,0,c.width,c.height);
      let area=0;
      for(let i=0;i<pixels.data.length;i+=4){
        const value=pixels.data[i+3];
        if(value)area++;
        pixels.data[i]=pixels.data[i+1]=pixels.data[i+2]=value;pixels.data[i+3]=255;
      }
      x.putImageData(pixels,0,0);
      return {...region,area,png:c.toDataURL('image/png').split(',')[1]};
    }));
    return {model:result.model,mode,width:result.width,height:result.height,elapsed_ms:result.elapsed_ms,masks};
  }
  async function maskCanvas(record,index){const im=new Image();await new Promise((res,rej)=>{im.onload=res;im.onerror=rej;im.src='data:image/png;base64,'+record.png;});const c=document.createElement('canvas');c.width=canvas.width;c.height=canvas.height;const x=c.getContext('2d');x.drawImage(im,0,0);const pixels=x.getImageData(0,0,c.width,c.height);const rgb=record.color?record.color.slice(1).match(/../g).map(n=>parseInt(n,16)):colors[index%colors.length];for(let i=0;i<pixels.data.length;i+=4){const a=pixels.data[i];pixels.data[i]=rgb[0];pixels.data[i+1]=rgb[1];pixels.data[i+2]=rgb[2];pixels.data[i+3]=a;}x.putImageData(pixels,0,0);return c;}
  function render(){const list=$('mask-list');list.replaceChildren();data.masks.forEach((m,i)=>{const b=document.createElement('button');b.className='mask-card'+(i===selected?' active':'');b.style.borderLeftColor=m.color||`rgb(${colors[i%colors.length].join(',')})`;b.setAttribute('aria-pressed',String(i===selected));const title=document.createElement('strong');title.textContent=m.label?(data.mode==='semantic'?m.label:m.label+' #'+m.id):`掩膜 ${m.id} · ${i===selected?'当前选择':'点击查看'}`;const detail=document.createElement('small');detail.textContent=(m.score==null?'':(data.mode==='text'||data.mode==='instance'?'置信度 ':'估计 IoU ')+m.score.toFixed(3)+' · ')+`区域占比 ${(m.area/(data.width*data.height)*100).toFixed(1)}%`;b.append(title,detail);b.onclick=()=>selectMask(i);list.append(b);});if(!data.masks.length)list.innerHTML='<p class="empty">'+(data.mode in tasks||data.mode==='auto'?'当前图片未检出该任务的有效区域':'未得到有效掩膜，请调整提示后重试')+'</p>';}
  $('sam-run').onclick=async()=>{
    if(!blob){toast('请先导入图片');return;}const mode=$('sam-mode').value;if(mode==='text'&&!$('sam-text').value.trim()){toast('请输入要分割的目标名称');return;}if(mode==='prompt'&&!points.length&&!box){toast('请先添加提示点或框选区域');return;}
    const version=configurationVersion;
    clearResult();paint();lock(true);$('status').textContent='正在分割';$('progress').textContent='正在准备模型与图像编码';const polling=setInterval(status,2000);
    try {
      const form=new FormData();
      form.append('file',blob,'input.png');
      let result;
      if(mode in tasks){
        result=await dinoResult(form,mode);
      }else{
        form.append('mode',mode);
        if(mode==='text')form.append('text',$('sam-text').value.trim());
        form.append('model_id',$('sam-model').value);
        form.append('prompts',JSON.stringify({points,labels,box}));
        const response=await fetch('/api/segment',{method:'POST',body:form});
        result=await response.json();
        if(!response.ok)throw Error(result.detail||'分割失败');
      }
      if(version!==configurationVersion)return;
      const previews=await Promise.all(result.masks.map(maskCanvas));
      if(version!==configurationVersion)return;
      data=result;maskImages=previews;selected=mode==='prompt'?0:-1;
      composeMasks();render();paint();
      $('mask-count').textContent=data.masks.length;
      $('elapsed').textContent=(data.elapsed_ms/1000).toFixed(1);
      $('status').textContent='分割完成';
      if(data.truncated)toast('已保留分数最高的 40 个区域');
    }
    catch(e){if(version!==configurationVersion)return;clearResult();$('status').textContent='分割失败';toast(e.message);}finally{clearInterval(polling);lock(false);status();}
  };
  function configureModel(){
    const model=$('sam-model').value, mode=$('sam-mode'), concept=model==='sam3', dino=model==='eomt';
    const modes=dino?Object.keys(tasks):concept?['text','auto','video']:model==='sam2.1-tiny'?['prompt','auto','video']:['prompt','auto'];
    for(const option of mode.options)option.disabled=option.hidden=!modes.includes(option.value);
    if(!modes.includes(mode.value))mode.value=modes[0];
    for(const id of ['spatial-tools','spatial-help'])$(id).classList.toggle('hidden',concept||dino);
    if(concept&&conceptExamples[loadedExample])$('sam-text').value=conceptExamples[loadedExample][0];
    showPresets();
    mode.onchange();
  }
  $('sam-model').onchange=configureModel;
  $('sam-text').oninput=()=>{clearResult();paint();};
  $('sam-example').onchange=()=>sample().catch(e=>toast(e.message));
  $('sam-sample').onclick=()=>sample().catch(e=>toast(e.message));
  $('sam-upload').onclick=()=>$('sam-file').click();$('sam-file').onchange=e=>{const f=e.target.files[0];if(f){if(f.size>20*1024*1024)toast('图片不能超过 20 MB');else load(f,f.name).catch(e=>toast(e.message));}e.target.value='';};
  $('undo').onclick=()=>{const previous=history.pop();if(previous){({points,labels,box}=previous);clearResult();update();}};
  $('clear').onclick=()=>{remember();points=[];labels=[];box=null;clearResult();update();};
  $('sam-mode').onchange=()=>{
    const mode=$('sam-mode').value;
    $('prompt-panel').classList.toggle('hidden',mode in tasks||($('sam-model').value==='sam3'&&mode==='auto'));
    $('concept-tools').classList.toggle('hidden',mode!=='text');
    $('score-help').classList.toggle('hidden',mode!=='auto'&&mode!=='prompt');
    window.videoTracking.configure();configurationVersion++;clearResult();if(busy)$('progress').textContent='上一项推理结束后即可运行当前配置';points=[];labels=[];box=null;history=[];const auto=$('sam-mode').value!=='prompt';$('sam-tool').disabled=busy||auto;$('help').textContent=tasks[$('sam-mode').value]||($('sam-mode').value==='text'?'输入一个英文目标描述，点击「开始分割」。每个掩膜对应一个匹配实例，分数表示匹配置信度。':auto?'自动扫描整张图像生成多个区域。使用稀疏采样以适配 CPU，可能遗漏小目标；显示所有返回的掩膜，点击右侧结果呼吸高亮；最多保留 40 个区域。':'添加前景点或矩形框确定目标，背景点用于排除误选区域。调整提示后重新分割。');update();status();};
  $('opacity').oninput=()=>{$('opacity-value').textContent=Math.round(Number($('opacity').value)*100)+'%';paint();};
  function download(content,name){const url=URL.createObjectURL(content),a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
  $('export-mask').onclick=()=>{const bytes=Uint8Array.from(atob(data.masks[selected].png),c=>c.charCodeAt(0));download(new Blob([bytes],{type:'image/png'}),data.mode in tasks?'eomt-'+data.mode+'-mask.png':'sam-mask.png');};
  $('export-cutout').onclick=()=>{const c=document.createElement('canvas');c.width=canvas.width;c.height=canvas.height;const x=c.getContext('2d');x.drawImage(image,0,0);x.globalCompositeOperation='destination-in';x.drawImage(maskImages[selected],0,0);c.toBlob(b=>download(b,data.mode in tasks?'eomt-'+data.mode+'-cutout.png':'sam-cutout.png'),'image/png');};
  $('export-json').onclick=()=>download(new Blob([JSON.stringify({...data,prompts:{points,labels,box},selected_mask:data.masks[selected].id,source:$('file-name').textContent},null,2)],{type:'application/json'}),data.mode in tasks?'eomt-'+data.mode+'-annotations.json':'sam-annotations.json');
  async function sample(){const version=++loadVersion;const example=$('sam-example').value,name=example+'.jpg';const file=$('sam-example').selectedOptions[0].dataset.file||'sam-'+name;const response=await fetch('/assets/'+file);if(!response.ok)throw Error('官方示例加载失败');const b=await response.blob();if(version===loadVersion)await load(b,name,example);}
  window.addEventListener('resize',()=>paint());window.addEventListener('pagehide',stopPulse);if(new URLSearchParams(location.search).get('model')==='eomt'){$('sam-model').value='eomt';configureModel();}else if(new URLSearchParams(location.search).get('model')==='sam3'){$('sam-model').value='sam3';$('sam-example').value='court';configureModel();}else status();sample().catch(e=>toast(e.message));
})();
