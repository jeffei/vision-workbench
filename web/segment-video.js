(() => {
  const $=id=>document.getElementById(id), canvas=$('video-canvas'), ctx=canvas.getContext('2d');
  const seek=$('video-seek'), play=$('video-play'), run=$('video-run'), state=$('video-state'), report=$('video-report');
  const concept=()=>$('sam-model').value==='sam3';
  const colors=['#3ce5ae','#ff9473','#66bfff','#f7d35b','#d58bff','#ef729f'];
  const color=id=>concept()?colors[id%colors.length]:'#00e6ff';
  let frames=[],results=null,prompt=null,start=null,timer=null,revision=0,loading=false,running=false;

  function pause(){
    clearInterval(timer);timer=null;play.textContent='播放';
  }
  function controls(){
    run.disabled=running||loading||!frames.length||!(concept()?$('video-text').value.trim():prompt);
    seek.disabled=play.disabled=!frames.length;
    $('video-clear').disabled=running||!prompt;
    for(const id of ['video-load','video-example','video-upload','video-text','video-strategy','video-threshold'])$(id).disabled=loading||running;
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
    }else if(!n&&prompt){
      ctx.strokeStyle='#39ffc1';ctx.lineWidth=3;
      if(prompt.box){
        const [x,y,r,b]=prompt.box;ctx.strokeRect(x,y,r-x,b-y);
      }else{
        ctx.beginPath();ctx.arc(...prompt.points[0],6,0,Math.PI*2);ctx.fillStyle='#102933';ctx.fill();ctx.stroke();
      }
    }
  }
  function reset(){
    pause();seek.value=0;results=prompt=start=null;
    state.textContent=concept()?'待跟踪':'请选择目标';
    report.textContent='跟踪完成后可逐帧查看掩膜，相同 ID 使用相同颜色。';
    draw();controls();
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
  function position(e){
    const r=canvas.getBoundingClientRect(), scale=Math.min(r.width/canvas.width,r.height/canvas.height);
    const x=(e.clientX-r.left-r.width/2)/scale+canvas.width/2,y=(e.clientY-r.top-r.height/2)/scale+canvas.height/2;
    return [Math.max(0,Math.min(canvas.width-1,x)),Math.max(0,Math.min(canvas.height-1,y))];
  }
  canvas.onpointerdown=e=>{
    if(concept()||running||!frames.length||e.button!==0||start)return;
    if(timer||Number(seek.value)){pause();seek.value=0;draw();state.textContent='已返回首帧，请重新选择';return;}
    start=position(e);canvas.setPointerCapture(e.pointerId);
  };
  canvas.onpointermove=e=>{
    if(!start)return;
    const [x,y]=position(e);draw();ctx.strokeStyle='#39ffc1';ctx.lineWidth=2;ctx.strokeRect(...start,x-start[0],y-start[1]);
  };
  canvas.onpointercancel=()=>{start=null;draw();};
  canvas.onpointerup=e=>{
    if(!start)return;
    const [x,y]=start,[r,b]=position(e);reset();
    prompt=Math.abs(r-x)>4&&Math.abs(b-y)>4?{box:[Math.min(x,r),Math.min(y,b),Math.max(x,r),Math.max(y,b)]}:{points:[[x,y]],labels:[1]};
    state.textContent=prompt.box?'已框选':'已点选';draw();controls();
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
    play.textContent='暂停';
    timer=setInterval(()=>{seek.value=(Number(seek.value)+1)%frames.length;draw();},500);
  };
  seek.oninput=()=>{pause();draw();};
  $('opacity').addEventListener('input',draw);
  function updateHint(){
    $('video-hint').textContent=concept()?'提高阈值可减少误选，降低阈值可找回漏选目标。':'重新点选或框选可替换目标。SAM 2 根据点或框跟踪，无需设置文本检测阈值。';
  }
  $('video-strategy').onchange=reset;
  $('video-threshold').oninput=()=>{
    $('video-threshold-value').textContent=Number($('video-threshold').value).toFixed(2);
    reset();
  };
  $('video-clear').onclick=reset;$('video-text').oninput=reset;
  $('video-example').onchange=$('video-load').onclick=()=>load();
  $('video-upload').onclick=()=>$('video-file').click();
  $('video-file').onchange=e=>{const file=e.target.files[0];if(file)load(file);e.target.value='';};
  run.onclick=async()=>{
    const version=revision,started=Date.now(),form=new FormData();
    form.append('model_id',$('sam-model').value);
    if(concept()){
      form.append('text',$('video-text').value.trim());
      form.append('strategy',$('video-strategy').value);
      form.append('threshold',$('video-threshold').value);
    }else form.append('prompts',JSON.stringify(prompt));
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
      controls();
    }
  };
  window.videoTracking={configure(){
    const active=$('sam-mode').value==='video';
    $('image-workspace').classList.toggle('hidden',active);$('video-workspace').classList.toggle('hidden',!active);
    revision++;loading=false;reset();
    if(!active)return;
    $('video-concept').classList.toggle('hidden',!concept());$('video-spatial').classList.toggle('hidden',concept());
    updateHint();
    canvas.style.cursor=concept()?'default':'crosshair';
    if(running){
      state.textContent='上一次跟踪仍在运行';
      report.textContent='上一次跟踪结束后即可开始新的任务。';
    }else if(!frames.length)load();
  }};
})();
