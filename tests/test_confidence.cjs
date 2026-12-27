const test=require('node:test'),assert=require('node:assert/strict'),vm=require('node:vm'),fs=require('node:fs');
function page(){
 const elements={};
 function element(){return {value:'',textContent:'',innerHTML:'',getContext:()=>({}),classList:{add(){},remove(){},toggle(){}},appendChild(){},querySelector:()=>element()};}
 const context=vm.createContext({document:{getElementById:id=>elements[id]||(elements[id]=element()),createElement:element},window:{addEventListener(){}},fetch(){throw Error('Slider must not make network requests');}});
 vm.runInContext(fs.readFileSync('web/app.js','utf8'),context);vm.runInContext('const drawDetections=paint;paint=()=>{}',context);
 elements.confidence={value:fs.readFileSync('web/index.html','utf8').match(/<input id="confidence"[^>]*value="([^"]+)"/)[1]};
 context.response={threshold:.05,prompt_mode:'text',classes:['person'],detections:[.1,.25,.7,.95].map(confidence=>({class_id:0,label:'person',confidence,box:[0,0,10,10]}))};
 return {context,elements,run:code=>vm.runInContext(code,context),read:code=>JSON.parse(vm.runInContext(`JSON.stringify(${code})`,context))};
}
test('slider filters both directions without inference, loss of candidates, or extra frame count',()=>{
 const p=page();p.run('updateConfidence();renderDetections(response)');
 assert.equal(p.elements['confidence-value'].textContent,'0.60');
 assert.equal(p.read('result.threshold'),.6);
 assert.equal(p.read('result.detections.length'),2);
 for(const [threshold,count] of [['.95',1],['.05',4],['.7',2],['.25',3]]){
  p.elements.confidence.value=threshold;p.run('updateConfidence()');
  assert.equal(p.read('result.detections.length'),count);
  assert.equal(p.read('frames'),1);assert.equal(p.read('detectionCandidates.detections.length'),4);
  assert.equal(Number(p.elements.count.textContent),count);
 }
 assert.equal(p.read('result.threshold'),.25);assert.equal(p.read('result.inference_threshold'),.05);
});
test('exports filter all stored frames at the current slider threshold without destroying candidates',()=>{
 const p=page();p.run("recordTraining({},response)");p.elements.confidence.value='.7';
 assert.equal(p.read('Array.from(trainingFrames.values(),filterDetections)[0].detections.length'),2);
 assert.equal(p.read('trainingFrames.get(0).detections.length'),4);
 p.elements.confidence.value='.05';assert.equal(p.read('Array.from(trainingFrames.values(),filterDetections)[0].detections.length'),4);
});
test('empty results and reset do not resurrect an old image; late response uses current slider value',()=>{
 const p=page();p.elements.confidence.value='.95';p.run('renderDetections(response)');assert.equal(p.read('result.detections.length'),1);
 p.run('clearResults();updateConfidence()');assert.equal(p.read('result'),null);assert.equal(p.read('detectionCandidates'),null);
 p.run('renderDetections({...response,detections:[]});updateConfidence()');assert.equal(p.read('result.detections.length'),0);
});
test('switching detectors keeps language-specific prompts but discards stale boxes and labels',()=>{
 const p=page();
 p.run(`
   document.querySelector=()=>({querySelector(){},prepend(){},append(){}});
   $('prompt-select').options=['text','visual','free','ref'].map(value=>({value}));
   $('classes').value='helmet, bus';
   modelCatalog=[
     {id:'yoloe-26s',label:'YOLOE-26-S',language:'en',modes:['text','visual','free'],ready_modes:['text']},
     {id:'wedetect-base',label:'WeDetect-Base',language:'zh',modes:['text','free'],ready_modes:['text']},
     {id:'wedetect-ref-2b',label:'WeDetect-Ref-2B',language:'zh-en',modes:['ref'],ready_modes:['ref']}
   ];
   promptMode='visual'; renderDetections(response);recordTraining({},response);
   $('model-select').value='wedetect-base';changeDetector();
 `);
 assert.equal(p.read('promptMode'),'text');
 assert.equal(p.elements['prompt-select'].options[1].disabled,true);
 assert.match(p.elements.classes.value,/公共汽车/);
 assert.equal(p.elements['scenario-name'].textContent,'WeDetect-Base');
 assert.equal(p.read('trainingFrames.size'),0);
 assert.equal(p.read('detectionCandidates'),null);
 p.run("$('classes').value='安全帽，公交车';$('model-select').value='yoloe-26s';changeDetector()");
 assert.equal(p.elements.classes.value,'helmet, bus');
 assert.equal(p.elements['prompt-select'].options[1].disabled,false);
 p.run("$('model-select').value='wedetect-base';changeDetector()");
 assert.equal(p.elements.classes.value,'安全帽，公交车');
 p.run("$('ref-query').value='右侧，戴眼镜的人';$('model-select').value='wedetect-ref-2b';changeDetector()");
 assert.equal(p.read('promptMode'),'ref');
 assert.equal(p.elements['scenario-name'].textContent,'WeDetect-Ref-2B');
 assert.deepEqual(p.read("$('prompt-select').options.filter(o=>!o.hidden).map(o=>o.value)"),['ref']);
 p.run("$('model-select').value='wedetect-base';changeDetector()");
 assert.equal(p.read('promptMode'),'text');
 assert.equal(p.elements.classes.value,'安全帽，公交车');
 assert.equal(p.elements['ref-query'].value,'右侧，戴眼镜的人');
});

test('official detection examples have an image, recommended model and bilingual prompts',()=>{
 const p=page(), scenes=p.read('scenes');
 const refExamples=Object.values(scenes).filter(cfg=>cfg.recommended==='WeDetect-Ref-2B');
 assert.ok(refExamples.length>=3);
 assert.equal(Object.keys(scenes).length,8+refExamples.length);
 for(const [name,cfg] of Object.entries(scenes)){
  assert.ok(fs.existsSync('web'+(cfg.image||'/assets/detect/'+name)),name);
  assert.match(name,/\.jpg$/);
  assert.ok(cfg.recommended,name);
  assert.ok(cfg.ref.trim() && cfg.ref.length<=256,name);
  assert.match(cfg.zh,/[一-龥]/);
  assert.equal(cfg.en.split(',').length,cfg.zh.split('，').length);
 }
});
test('dense detections keep all boxes and prefer the more confident overlapping label',()=>{
 const p=page();
 p.run(`
   source={}; $('boxes').checked=true;canvas.width=640;canvas.height=480;
   let boxes=0,labels=[];
   Object.assign(ctx,{clearRect(){},drawImage(){},strokeRect(){boxes++},fillRect(){},
     measureText(){return {width:40}},fillText(t){labels.push(t)}});
   result={detections:[.4,.8].map(confidence=>({label:'boat',confidence,class_id:0,box:[20,50,50,110]}))};
   drawDetections();
 `);
 assert.equal(p.read('boxes'),2);
 assert.deepEqual(p.read('labels'),['boat 80%']);
 assert.equal(p.read('result.detections[0].confidence'),.4);
});
test('visual prompts show both bus.jpg bollard scores when the upper labels collide',()=>{
 const p=page();
 p.run(`
   source={};$('boxes').checked=true;
   Object.assign(canvas,{width:810,height:1080,clientWidth:942,clientHeight:396});
   const labels=[];
   Object.assign(ctx,{clearRect(){},drawImage(){},strokeRect(){},
     measureText(t){return {width:t.length>4?200:70}},
     fillRect(x,y,w,h){if(this.fillStyle.length===7)labels.push({x,y,w,h})},
     fillText(t){labels[labels.length-1].text=t}});
   result={prompt_mode:'visual',detections:[
     {label:'object0',confidence:.9408,class_id:0,box:[426,661,460,760]},
     {label:'object0',confidence:.9386,class_id:0,box:[659,626,687,714]}
   ]};
 `);
 for(const [left,right,expected] of [
  [.9408,.9386,['object0 94%','object0 94%']],
  [.6823,.814,['object0 81%','object0 68%']]
 ]){
  p.run(`labels.length=0;result.detections[0].confidence=${left};result.detections[1].confidence=${right};drawDetections()`);
  const labels=p.read('labels');
  assert.deepEqual(labels.map(r=>r.text),expected);
  const [a,b]=labels;
  assert.ok(a.x+a.w<=b.x || b.x+b.w<=a.x || a.y+a.h<=b.y || b.y+b.h<=a.y);
  for(const r of labels)assert.ok(r.x>=0 && r.x+r.w<=810 && r.y>=0 && r.y+r.h<=1080);
 }
 p.run("labels.length=0;ctx.measureText=t=>({width:t.includes(' ')?900:70});drawDetections()");
 assert.deepEqual(p.read('labels.map(r=>r.text)'),['81%','68%']);
});
test('distribution bars match box colors even when filtering removes the first class',()=>{
 const p=page();
 p.run(`
   source={}; $('boxes').checked=true;canvas.width=640;canvas.height=480;
   const bars=[],strokes=[];
   $('bars').appendChild=row=>bars.push(row.innerHTML.match(/background:(#[0-9a-f]+)/)[1]);
   Object.assign(ctx,{clearRect(){},drawImage(){},strokeRect(){strokes.push(this.strokeStyle)},fillRect(){},
     measureText(){return {width:40}},fillText(){}});
   response.detections=[
     {label:'boat',confidence:.7,class_id:4,box:[20,50,50,110]},
     {label:'person',confidence:.9,class_id:1,box:[120,50,150,110]}
   ];
   renderDetections(response);drawDetections();
 `);
 assert.deepEqual(p.read('bars'),p.read('strokes'));
 const person=p.read('strokes[1]');
 p.run("bars.length=strokes.length=0;$('confidence').value='.8';updateConfidence();drawDetections()");
 assert.deepEqual(p.read('bars'),[person]);
 assert.deepEqual(p.read('strokes'),[person]);
});
