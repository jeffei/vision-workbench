const test=require('node:test'),assert=require('node:assert/strict'),vm=require('node:vm'),fs=require('node:fs');
function page(){
 const elements={};
 function element(){return {value:'',textContent:'',innerHTML:'',getContext:()=>({}),classList:{add(){},remove(){},toggle(){}},appendChild(){},querySelector:()=>element()};}
 const context=vm.createContext({document:{getElementById:id=>elements[id]||(elements[id]=element()),createElement:element},window:{addEventListener(){}},fetch(){throw Error('Slider must not make network requests');}});
 vm.runInContext(fs.readFileSync('web/app.js','utf8'),context);vm.runInContext('const drawDetections=paint;paint=()=>{}',context);
 elements.confidence={value:'.25'};
 context.response={threshold:.05,prompt_mode:'text',classes:['person'],detections:[.1,.25,.7,.95].map(confidence=>({class_id:0,label:'person',confidence,box:[0,0,10,10]}))};
 return {context,elements,run:code=>vm.runInContext(code,context),read:code=>JSON.parse(vm.runInContext(`JSON.stringify(${code})`,context))};
}
test('slider filters both directions without inference, loss of candidates, or extra frame count',()=>{
 const p=page();p.run('renderDetections(response)');assert.equal(p.read('result.detections.length'),3);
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
