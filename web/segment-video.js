(() => {
  const $=id=>document.getElementById(id), canvas=$('video-canvas'), ctx=canvas.getContext('2d');
  const seek=$('video-seek'), play=$('video-play'), run=$('video-run'), state=$('video-state'), report=$('video-report');
  const sam3=()=>$('sam-model').value==='sam3';
  const promptMode=()=>sam3()?$('video-prompt-mode').value:'prompt';
  const usesText=()=>promptMode()==='text';
  const exemplar=()=>promptMode()==='exemplar';
  const colors=['#3ce5ae','#ff9473','#66bfff','#f7d35b','#d58bff','#ef729f'];
  const color=id=>promptMode()!=='prompt'?colors[id%colors.length]:'#00e6ff';
  const tool=$('video-tool'), empty={points:[],labels:[],box:null}, history=[];
  let frames=[],results=null,prompt=empty,start=null,timer=null,revision=0,loading=false,running=false;

  function pause(){
    clearInterval(timer);timer=null;play.setAttribute('aria-label','Play');
  }
  function controls(){
    const {points,labels,box}=prompt;
    run.disabled=running||loading||!frames.length||!(usesText()?$('video-text').value.trim():box||labels.includes(1));
    tool.disabled=running||loading||exemplar();
    $('video-prompt-count').textContent=points.length+' 个点 · '+(box?'已框选':'无框选');
    $('video-undo').disabled=running||!history.length;
    seek.disabled=play.disabled=!frames.length;
    $('video-clear').disabled=running||prompt===empty;
    for(const id of ['video-example','video-upload','video-prompt-mode','video-text','video-strategy','video-threshold'])$(id).disabled=loading||running;
  }
  function draw(){
    const n=Number(seek.value), frame=frames[n];
    ctx.clearRect(0,0,canvas.width,canvas.height);
    $('video-ids').textContent='';
    $('video-position').textContent=frame?(n/2).toFixed(1)+' 秒 · '+(n+1)+' / '+frames.length:'—';
    if(!frame)return;
    ctx.drawImage(frame,0,0);
    if(results){
      const {overlay,outline,objects}=results[n], opacity=Number($('opacity').value);
      ctx.globalAlpha=opacity;ctx.drawImage(overlay,0,0);ctx.globalAlpha=1;
      if(opacity>0)ctx.drawImage(outline,0,0);
      ctx.font='bold 13px sans-serif';
      for(const {id,box:[x,y]} of objects){
        ctx.fillStyle=color(id);ctx.fillRect(x,y,45,20);
        ctx.fillStyle='#07151b';ctx.fillText('ID '+id,x+4,y+15);
      }
      $('video-ids').textContent=objects.length?'当前帧 · '+objects.map(m=>'ID '+m.id).join('、'):'当前帧未找到目标';
      if(objects.length&&!opacity)$('video-ids').textContent+=' · 掩膜已隐藏，请调高叠加透明度';
    }else if(!n&&!usesText()){
      prompt.points.forEach(([x,y],i)=>{
        ctx.beginPath();ctx.arc(x,y,5,0,Math.PI*2);
        ctx.fillStyle=prompt.labels[i]?'#50e5c2':'#ff739a';ctx.fill();
        ctx.strokeStyle='#fff';ctx.lineWidth=1.5;ctx.stroke();
      });
      if(prompt.box&&!start){
        const [x,y,r,b]=prompt.box;ctx.strokeStyle='#ffd47a';ctx.lineWidth=2;ctx.strokeRect(x,y,r-x,b-y);
      }
    }
  }
  function showPrompt(next){
    pause();seek.value=0;results=start=null;prompt=next;
    state.textContent=usesText()||prompt.box||prompt.labels.includes(1)?'待跟踪':'请选择目标';
    report.textContent='跟踪完成后可逐帧查看掩膜，相同 ID 使用相同颜色。';
    draw();controls();
  }
  function reset(){
    history.length=0;tool.value=exemplar()?'box':'positive';showPrompt(empty);
  }
  function edit(next){
    history.push(prompt);showPrompt(next);
  }
  function ready(video,event){
    return new Promise((resolve,reject)=>{
      const timeout=setTimeout(()=>finish(false),15000);
      function finish(ok){
        clearTimeout(timeout);video['on'+event]=video.onerror=null;
        if(ok)resolve();else reject(Error('无法读取视频，请使用浏览器支持的 MP4 视频。'));
      }
      video['on'+event]=()=>finish(true);video.onerror=()=>finish(false);
    });
  }
  async function load(file){
    const version=++revision, video=document.createElement('video');
    if(file)$('video-example').selectedIndex=-1;
    else if(!$('video-example').value)$('video-example').selectedIndex=0;
    const name=file?file.name:$('video-example').value, url=file?URL.createObjectURL(file):'/assets/'+name;
    frames=[];loading=true;reset();state.textContent='正在抽帧';$('video-name').textContent=name;$('video-size').textContent='';
    video.muted=true;video.playsInline=true;video.preload='auto';
    try{
      const loaded=ready(video,'loadeddata');video.src=url;await loaded;
      const scale=Math.min(1,640/Math.max(video.videoWidth,video.videoHeight));
      const w=2*Math.floor(video.videoWidth*scale/2), h=2*Math.floor(video.videoHeight*scale/2);
      if(Math.min(w,h)<16||!Number.isFinite(video.duration)||video.duration<=0.5)throw Error('请使用时长超过 0.5 秒、宽高至少 16 像素的视频。');
      const sampled=[];
      for(let n=0;n<12&&n/2<video.duration;n++){
        if(version!==revision)return;
        if(n){const sought=ready(video,'seeked');video.currentTime=n/2;await sought;}
        const frame=document.createElement('canvas');frame.width=w;frame.height=h;
        frame.getContext('2d').drawImage(video,0,0,w,h);sampled.push(frame);
      }
      if(version!==revision)return;
      frames=sampled;canvas.width=w;canvas.height=h;seek.max=frames.length-1;
      $('video-size').textContent=w+' × '+h+' · '+frames.length+' 帧';reset();
    }catch(e){
      if(version===revision){state.textContent='加载失败';report.textContent=e.message;}
    }finally{
      if(file)URL.revokeObjectURL(url);
      video.removeAttribute('src');video.load();
      if(version===revision){loading=false;controls();}
    }
  }
  function position(e,clamp=false){
    const r=canvas.getBoundingClientRect(), scale=Math.min(r.width/canvas.width,r.height/canvas.height);
    const x=(e.clientX-r.left-r.width/2)/scale+canvas.width/2,y=(e.clientY-r.top-r.height/2)/scale+canvas.height/2;
    if(!clamp&&(x<0||y<0||x>=canvas.width||y>=canvas.height))return null;
    return [Math.max(0,Math.min(canvas.width-1,x)),Math.max(0,Math.min(canvas.height-1,y))];
  }
  canvas.onpointerdown=e=>{
    if(usesText()||running||!frames.length||e.button!==0||start)return;
    if(timer||Number(seek.value)){pause();seek.value=0;draw();state.textContent='已返回首帧，请重新选择';return;}
    const point=position(e);if(!point)return;
    if(tool.value==='box'){
      start={point,id:e.pointerId};canvas.setPointerCapture(e.pointerId);return;
    }
    if(prompt.points.length>=64){state.textContent='最多添加 64 个提示点';return;}
    edit({...prompt,points:[...prompt.points,point],labels:[...prompt.labels,tool.value==='positive'?1:0]});
  };
  canvas.onpointermove=e=>{
    if(start?.id!==e.pointerId)return;
    const [x,y]=start.point,[r,b]=position(e,true);
    draw();ctx.strokeStyle='#ffd47a';ctx.lineWidth=2;ctx.strokeRect(x,y,r-x,b-y);
  };
  canvas.onpointercancel=e=>{if(start?.id===e.pointerId){start=null;draw();}};
  canvas.onpointerup=e=>{
    if(start?.id!==e.pointerId)return;
    const [x,y]=start.point,[r,b]=position(e,true);start=null;
    if(Math.abs(r-x)<=2||Math.abs(b-y)<=2){draw();return;}
    edit({...prompt,box:[Math.min(x,r),Math.min(y,b),Math.max(x,r),Math.max(y,b)]});
  };
  async function compose(objects){
    const {width,height}=canvas;
    const overlay=document.createElement('canvas'), outline=document.createElement('canvas');
    overlay.width=outline.width=width;overlay.height=outline.height=height;
    const c=overlay.getContext('2d',{willReadFrequently:true}), edges=outline.getContext('2d');
    const fill=c.createImageData(width,height), border=edges.createImageData(width,height);
    for(const {id,png} of objects){
      const image=new Image();image.src='data:image/png;base64,'+png;await image.decode();
      c.drawImage(image,0,0,width,height);
      const mask=c.getImageData(0,0,width,height).data, row=width*4;
      const rgb=parseInt(color(id).slice(1),16), rgba=[rgb>>16,(rgb>>8)&255,rgb&255,255];
      for(let i=0;i<mask.length;i+=4){
        if(!mask[i])continue;
        fill.data.set(rgba,i);
        if(i%row===0||(i+4)%row===0||!mask[i-4]||!mask[i+4]||!mask[i-row]||!mask[i+row]){
          border.data.set(rgba,i);
        }
      }
    }
    c.putImageData(fill,0,0);edges.putImageData(border,0,0);
    return {objects,overlay,outline};
  }
  play.onclick=()=>{
    if(timer){pause();return;}
    const last=frames.length-1;
    if(Number(seek.value)===last){seek.value=0;draw();}
    play.setAttribute('aria-label','Pause');
    timer=setInterval(()=>{
      seek.value=Number(seek.value)+1;
      draw();
      if(Number(seek.value)===last)pause();
    },500);
  };
  seek.oninput=()=>{pause();draw();};
  $('opacity').addEventListener('input',draw);
  function configurePrompt(){
    $('video-controls').classList.toggle('hidden',!sam3());
    $('video-concept').classList.toggle('hidden',!usesText());
    const showConfidence=$('sam-mode').value==='video'&&promptMode()!=='prompt';
    const opacity=$('opacity').parentElement;
    $('video-confidence').classList.toggle('hidden',!showConfidence);
    if(showConfidence)$('video-controls').append(opacity);
    else $('video-confidence').before(opacity);
    $('video-spatial').classList.toggle('hidden',usesText());
    $('video-hint').textContent=usesText()?'提高阈值可减少误选，降低阈值可找回漏选目标。':
      exemplar()?'首帧锁定跟踪 · 在第一帧紧贴单个目标画框，跟踪首帧中相似的目标。后续不增加新 ID。':
      '首帧锁定跟踪 · 在第一帧用绿色保留点或矩形框选中目标，用粉色排除点去掉误选区域。多个点和一个框共同描述同一目标。';
    canvas.style.cursor=usesText()?'default':'crosshair';
    reset();
  }
  $('video-prompt-mode').onchange=configurePrompt;
  $('video-strategy').onchange=reset;
  $('video-threshold').oninput=()=>{
    $('video-threshold-value').textContent=Number($('video-threshold').value).toFixed(2);
    showPrompt(prompt);
  };
  $('video-undo').onclick=()=>{if(history.length)showPrompt(history.pop());};
  $('video-clear').onclick=()=>edit(empty);
  $('video-text').oninput=reset;
  $('video-example').onchange=()=>load();
  $('video-upload').onclick=()=>$('video-file').click();
  $('video-file').onchange=e=>{const file=e.target.files[0];if(file)load(file);e.target.value='';};
  let appendModel,refreshStatus;
  run.onclick=async()=>{
    const version=revision,started=Date.now(),form=new FormData();
    appendModel(form);
    form.append('prompt_mode',promptMode());
    if(usesText()){
      form.append('text',$('video-text').value.trim());
      form.append('strategy',$('video-strategy').value);
    }else form.append('prompts',JSON.stringify(prompt));
    if(usesText()||exemplar())form.append('threshold',$('video-threshold').value);
    running=true;results=null;pause();seek.value=0;draw();controls();
    state.textContent='正在跟踪';report.textContent='正在加载模型并跟踪目标，CPU 推理可能需要数分钟。';
    const ticker=setInterval(()=>{if(version===revision)state.textContent='正在跟踪 · '+Math.floor((Date.now()-started)/1000)+' 秒';},1000);
    try{
      for(const frame of frames)form.append('frames',await new Promise(resolve=>frame.toBlob(resolve,'image/jpeg',0.95)),'frame.jpg');
      const response=await fetch('/api/segment/video',{method:'POST',body:form});
      const data=await response.json();
      if(!response.ok)throw Error(data.detail||'跟踪失败');
      if(version!==revision)return;
      const overlays=await Promise.all(data.frames.map(compose));
      if(version!==revision)return;
      results=overlays;
      const count=new Set(data.frames.flat().map(m=>m.id)).size;
      state.textContent=count?'跟踪完成':'未找到目标';
      report.textContent=count?'共 '+count+' 个跟踪 ID · '+frames.length+' 帧 · '+(data.elapsed_ms/1000).toFixed(1)+' 秒':'请更换目标提示后重试。';
      pause();seek.value=0;draw();if(count)play.onclick();
    }catch(e){
      if(version===revision){state.textContent='跟踪失败';report.textContent=e.message;}
    }finally{
      clearInterval(ticker);running=false;
      if(version!==revision)reset();
      controls();refreshStatus();
    }
  };
  window.videoTracking={configure(addModel,status){
    appendModel=addModel;refreshStatus=status;
    const active=$('sam-mode').value==='video';
    $('image-workspace').classList.toggle('hidden',active);$('video-workspace').classList.toggle('hidden',!active);
    revision++;loading=false;configurePrompt();
    if(!active)return;
    if(running){
      state.textContent='上一次跟踪仍在运行';
      report.textContent='上一次跟踪结束后即可开始新的任务。';
    }else if(!frames.length)load();
  }};
})();
