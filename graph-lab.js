/* Interactive view and scenario editor for the versioned CNS induced graphs. */
(function () {
  "use strict";
  const el=id=>document.getElementById(id);
  const esc=value=>String(value??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
  const pct=(value,digits=2)=>value==null?"—":(100*value).toFixed(digits)+"%";
  const num=value=>Number(value).toLocaleString("en-US");
  const clone=value=>JSON.parse(JSON.stringify(value));
  const canvas=el("graph-canvas"),ctx=canvas.getContext("2d");
  const camera={yaw:.32,pitch:-.16,zoom:1.3,panX:0,panY:0};
  let graphs,dataset,model,settings,result,selectedNode,selectedEdge=null,positions=[],projected=[],drawnEdges=[],edgeMap=new Map(),nodeMap=new Map();
  let width=700,height=500,view="somata",density=450,labels=false,spin=false,tick=null,paths=null,pathStart=0,hover=null,pointer=null,screenResults=null,baseOriginal=null;
  let statusOverride="",layoutCache=new Map(),coverage=[],colorMode="class",nodeScale=80,typeColors=new Map(),contextPositions=[];
  const appearanceDefaults={neuronsVisible:true,nodeOpacity:100,neuronColor:"#2e7b7f",contextVisible:true,contextMode:"class",contextColor:"#657780",contextOpacity:65,contextSize:125,edgesVisible:true,edgeColor:"#627e82",edgeOpacity:40,edgeWidth:100,contrast:110,background:"#ffffff",palette:{class:{},type:{}}};
  let appearance=clone(appearanceDefaults),frameContext=false;
  // Category color is independent of source, target, selection and block roles.
  const classPalette={
    visual_projection:["Visual projection","#0072b2"],
    cb_intrinsic:["Central brain intrinsic","#87539b"],
    descending_neuron:["Descending","#ce5a00"],
    ol_intrinsic:["Optic lobe intrinsic","#00866c"],
    visual_centrifugal:["Visual centrifugal","#997000"],
    ascending_neuron:["Ascending","#ba3e72"],
    vnc_motor:["VNC motor","#657600"],
    vnc_intrinsic:["VNC intrinsic","#4e626e"],
    vnc_efferent:["VNC efferent","#5953ad"],
    cb_motor:["Central brain motor","#a14a30"],
    cb_endocrine:["Central brain endocrine","#9b4a8c"],
    cb_efferent:["Central brain efferent","#466ca8"],
    efferent_ascending:["Efferent ascending","#6d6739"],
    vnc_endocrine:["VNC endocrine","#a14f5d"]
  };
  const typePalette=["#0072b2","#ce5a00","#87539b","#00866c","#ba3e72","#997000","#5953ad","#657600"];
  function prepareTypeColors(){
    const counts=new Map();for(const n of dataset.nodes)if(n.type)counts.set(n.type,(counts.get(n.type)||0)+1);
    const priority=[...dataset.focus,...dataset.defaultTargets].map(id=>dataset.nodes[nodeMap.get(id)]?.type).filter(Boolean);
    const ranked=[...counts].sort((a,b)=>b[1]-a[1]||a[0].localeCompare(b[0])).map(([type])=>type);
    // Fixed for the neighborhood: inspecting a different body never recolors it.
    typeColors=new Map([...new Set([...priority,...ranked])].slice(0,8).map((type,i)=>[type,typePalette[i]]));
  }
  function nodeColor(node){
    if(colorMode==="single")return {key:"all",label:"All neurons",color:appearance.neuronColor};
    if(colorMode==="type-all"){const key=node.type||"__untyped";return {key,label:node.type||"Untyped",color:paletteColor("type",key,typeColors.get(node.type)||typeColor(key))};}
    if(colorMode==="type")return typeColors.has(node.type)?{key:node.type,label:node.type,color:paletteColor("type",node.type,typeColors.get(node.type))}:{key:"other",label:"Other types",color:paletteColor("type","__other","#687780")};
    return classColor(node.superclass);
  }
  function paletteColor(kind,key,fallback){return Object.prototype.hasOwnProperty.call(appearance.palette[kind],key)?appearance.palette[kind][key]:fallback;}
  function classColor(category){const key=category||"unclassified",entry=classPalette[key];return {key,label:entry?.[0]||category?.replaceAll("_"," ")||"Unclassified",color:paletteColor("class",key,entry?.[1]||"#687780")};}
  function typeColor(key){
    let hash=2166136261;for(const c of key)hash=Math.imul(hash^c.charCodeAt(0),16777619)>>>0;
    const hue=(hash%360)/60,chroma=.56,x=chroma*(1-Math.abs(hue%2-1)),m=.14,rgb=hue<1?[chroma,x,0]:hue<2?[x,chroma,0]:hue<3?[0,chroma,x]:hue<4?[0,x,chroma]:hue<5?[x,0,chroma]:[chroma,0,x];
    return "#"+rgb.map(c=>Math.round((c+m)*255).toString(16).padStart(2,"0")).join("");
  }
  function contrastColor(hex){
    const background=appearance.background;return "#"+[1,3,5].map(i=>{const base=parseInt(background.slice(i,i+2),16),value=parseInt(hex.slice(i,i+2),16);return Math.round(Math.max(0,Math.min(255,base+(value-base)*appearance.contrast/100))).toString(16).padStart(2,"0");}).join("");
  }
  function legendKey(item,kind){
    return `<label class="graph-color-key" role="listitem" data-category="${esc(item.key==="other"?"Other types":item.key)}" data-color="${item.color}" data-count="${item.count}"><input type="color" value="${item.color}" data-palette="${kind}" data-key="${esc(item.key==="other"?"__other":item.key)}" aria-label="Color for ${esc(item.label)}" title="Change ${esc(item.label)} color">${esc(item.label)}<small>${item.count}</small></label>`;
  }
  function wireLegend(container){
    container.querySelectorAll('input[type="color"]').forEach(input=>input.addEventListener("input",()=>{
      if(input.dataset.palette==="single")appearance.neuronColor=input.value;else appearance.palette[input.dataset.palette]={...appearance.palette[input.dataset.palette],[input.dataset.key]:input.value};
      const key=input.closest(".graph-color-key");key.dataset.color=input.value;
      // Keep the active native color picker in place during continuous changes.
      const other=container.id==="graph-context-legend"?el("graph-color-legend"):el("graph-context-legend");
      other.querySelectorAll('input[type="color"]').forEach(peer=>{if(peer.dataset.palette===input.dataset.palette&&peer.dataset.key===input.dataset.key){peer.value=input.value;peer.closest(".graph-color-key").dataset.color=input.value;}});
      el("graph-neuron-color").value=appearance.neuronColor;renderInspector();draw();
    }));
  }
  function renderContextLegend(){
    const groups=new Map();for(const name of graphs.context.classes||graphs.context.points.map(()=>"unclassified")){const item=appearance.contextMode==="class"?classColor(name):{key:"context",label:"All surrounding somata",color:appearance.contextColor};if(!groups.has(item.key))groups.set(item.key,{...item,count:0});groups.get(item.key).count++;}
    el("graph-context-legend").innerHTML=[...groups.values()].sort((a,b)=>b.count-a.count).map(item=>appearance.contextMode==="class"?legendKey(item,"class"):`<span class="graph-color-key" data-color="${item.color}" data-count="${item.count}"><i style="background:${item.color}"></i>${item.label}<small>${item.count}</small></span>`).join("");
    wireLegend(el("graph-context-legend"));
  }
  function renderColorLegend(){
    const groups=new Map();for(const node of dataset.nodes){const item=nodeColor(node);if(!groups.has(item.key))groups.set(item.key,{...item,count:0});groups.get(item.key).count++;}
    const title=colorMode==="class"?"Neuron class":colorMode.startsWith("type")?"Cell type":"Uniform color";
    el("graph-color-legend").setAttribute("aria-label",title+" color legend");
    el("graph-color-legend").innerHTML=`<strong>${title}</strong>`+[...groups.values()].sort((a,b)=>b.count-a.count||a.label.localeCompare(b.label)).map(item=>legendKey(item,colorMode==="class"?"class":colorMode.startsWith("type")?"type":"single")).join("");
    wireLegend(el("graph-color-legend"));
  }
  const appearanceControls={neuronsVisible:"graph-neurons-visible",nodeOpacity:"graph-node-opacity",neuronColor:"graph-neuron-color",contextVisible:"graph-context-visible",contextMode:"graph-context-mode",contextColor:"graph-context-color",contextOpacity:"graph-context-opacity",contextSize:"graph-context-size",edgesVisible:"graph-edges-visible",edgeColor:"graph-edge-color",edgeOpacity:"graph-edge-opacity",edgeWidth:"graph-edge-width",contrast:"graph-contrast",background:"graph-background"};
  function syncAppearance(){
    for(const [key,id] of Object.entries(appearanceControls)){const input=el(id);if(input.type==="checkbox")input.checked=appearance[key];else input.value=appearance[key];const output=el(id+"-value");if(output)output.textContent=appearance[key]+"%";}
  }
  function updateAppearance(){syncAppearance();syncControls();renderColorLegend();renderContextLegend();renderInspector();draw();}
  function resetAppearance(){appearance=clone(appearanceDefaults);colorMode="class";nodeScale=80;updateAppearance();}
  function readAppearance(input){
    const out=clone(appearanceDefaults);if(input===undefined)return out;
    if(!input||typeof input!=="object"||Array.isArray(input))throw Error("Invalid display settings.");
    const ranges={nodeOpacity:[0,100],contextOpacity:[0,100],contextSize:[50,250],edgeOpacity:[0,100],edgeWidth:[50,250],contrast:[50,200]};
    for(const [key,id] of Object.entries(appearanceControls)){
      if(!Object.prototype.hasOwnProperty.call(input,key))continue;const value=input[key];
      if(ranges[key]){const [min,max]=ranges[key];if(!Number.isFinite(value)||value<min||value>max)throw Error(`Invalid ${key} display value.`);out[key]=Math.round(value);}
      else if(typeof out[key]==="boolean"){if(typeof value!=="boolean")throw Error(`Invalid ${key} display value.`);out[key]=value;}
      else if(key==="contextMode"){if(!["class","single"].includes(value))throw Error("Invalid context color mode.");out[key]=value;}
      else{if(typeof value!=="string"||!/^#[0-9a-f]{6}$/i.test(value))throw Error(`Invalid ${key} display color.`);out[key]=value.toLowerCase();}
    }
    if(input.palette!==undefined){
      if(!input.palette||typeof input.palette!=="object"||Array.isArray(input.palette))throw Error("Invalid color palette.");
      for(const kind of ["class","type"]){const map=input.palette[kind];if(map===undefined)continue;if(!map||typeof map!=="object"||Array.isArray(map)||Object.keys(map).length>1000)throw Error("Invalid color palette.");
        for(const [key,value] of Object.entries(map)){if(key.length>128||typeof value!=="string"||!/^#[0-9a-f]{6}$/i.test(value))throw Error("Invalid palette color.");}
        out.palette[kind]=Object.fromEntries(Object.entries(map).map(([key,value])=>[key,value.toLowerCase()]));
      }
    }return out;
  }
  const accent=()=>getComputedStyle(document.documentElement).getPropertyValue("--accent").trim();
  function notify(text){statusOverride=text;el("graph-status").textContent=text;}
  function defaults(data){return {sources:[...data.defaultSources],targets:[...data.defaultTargets],blocked:[],rule:"budget",horizon:50,minSynapses:1,edgeOverrides:{}};}
  function stopAnimation(){paths=null;el("graph-stop").hidden=true;if(!spin&&tick){cancelAnimationFrame(tick);tick=null;}draw();}
  function startFrame(){if(tick)return;let previous=performance.now();const frame=now=>{tick=null;if(document.getElementById("connectome").hidden)return;if(spin)camera.yaw+=(now-previous)*.00012;previous=now;draw(now);if(paths||spin)tick=requestAnimationFrame(frame);};tick=requestAnimationFrame(frame);}
  function fit(){Object.assign(camera,{yaw:.32,pitch:-.16,zoom:1.3,panX:0,panY:0});draw();}
  function topology(data){
    if(layoutCache.has(data.id))return layoutCache.get(data.id).map(p=>[...p]);
    const n=data.nodes.length,targetSet=new Set(data.defaultTargets),sourceSet=new Set(data.defaultSources);
    const points=data.nodes.map((node,i)=>{const a=i*2.3999632297,z=1-2*(i+.5)/n,r=Math.sqrt(1-z*z);return [Math.cos(a)*r,Math.sin(a)*r,z];});
    const weights=data.edges.slice().sort((a,b)=>b[2]-a[2]).slice(0,1800);
    const maxWeight=weights[0]?.[2]||1;
    for(let step=0;step<95;step++){
      const force=points.map(()=>[0,0,0]);
      for(let i=0;i<n;i++)for(let j=i+1;j<n;j++){
        const dx=points[i][0]-points[j][0],dy=points[i][1]-points[j][1],dz=points[i][2]-points[j][2],d2=dx*dx+dy*dy+dz*dz+.018,rep=.012/d2;
        for(const [k,d] of [[0,dx],[1,dy],[2,dz]]){force[i][k]+=d*rep;force[j][k]-=d*rep;}
      }
      for(const [i,j,w] of weights){const strength=.005+.01*Math.sqrt(w/maxWeight);for(let k=0;k<3;k++){const f=(points[j][k]-points[i][k])*strength;force[i][k]+=f;force[j][k]-=f;}}
      for(let i=0;i<n;i++){
        const target=targetSet.has(data.nodes[i].id),source=sourceSet.has(data.nodes[i].id);
        force[i][0]+=(target?1.6:source?-.45:0)*.03-points[i][0]*.028;
        force[i][1]-=points[i][1]*.025;force[i][2]-=points[i][2]*.025;
        for(let k=0;k<3;k++)points[i][k]+=Math.max(-.12,Math.min(.12,force[i][k]))*(1-step/130);
      }
    }
    const ext=Math.max(...points.flat().map(Math.abs),1);const out=points.map(p=>p.map(v=>v/ext));layoutCache.set(data.id,out);return out.map(p=>[...p]);
  }
  function setPositions(){
    if(!dataset)return;
    if(view==="topology"){positions=topology(dataset);el("graph-layout-note").textContent="3D topology · schematic positions";}
    else{
      const located=dataset.nodes.filter(n=>n.position).map(n=>n.position),extent=frameContext?[...located,...graphs.context.points]:located,mins=[0,1,2].map(k=>Math.min(...extent.map(p=>p[k]))),maxs=[0,1,2].map(k=>Math.max(...extent.map(p=>p[k]))),center=mins.map((v,k)=>(v+maxs[k])/2),scale=Math.max(...maxs.map((v,k)=>v-mins[k]),1)/2;
      let missing=0;positions=dataset.nodes.map(n=>n.position?n.position.map((v,k)=>(v-center[k])/scale):[1.25,(missing++%10)*.12-.5,0]);
      contextPositions=graphs.context.points.map((point,i)=>({point:point.map((v,k)=>(v-center[k])/scale),category:graphs.context.classes?.[i]||"unclassified"}));
      el("graph-layout-note").textContent=`Actual soma positions · ${dataset.nodes.length-located.length} unlocated · ${num(graphs.context.points.length)} surrounding somata sampled`;
    }
    fit();
  }
  function resize(){const box=canvas.getBoundingClientRect();if(!box.width||!box.height)return;width=box.width;height=box.height;const ratio=Math.min(devicePixelRatio||1,2);canvas.width=Math.round(width*ratio);canvas.height=Math.round(height*ratio);ctx.setTransform(ratio,0,0,ratio,0,0);draw();}
  function project(point){const cy=Math.cos(camera.yaw),sy=Math.sin(camera.yaw),cp=Math.cos(camera.pitch),sp=Math.sin(camera.pitch),x=point[0]*cy-point[2]*sy,z=point[0]*sy+point[2]*cy,y=point[1]*cp-z*sp,zz=point[1]*sp+z*cp,perspective=3.8/(3.8+zz);const scale=Math.min(width,height)*.34*camera.zoom;return {x:width/2+camera.panX+x*scale*perspective,y:height/2+camera.panY+y*scale*perspective,z:zz,scale:perspective};}
  function draw(now=performance.now()){
    ctx.clearRect(0,0,width,height);ctx.fillStyle=appearance.background;ctx.fillRect(0,0,width,height);if(!dataset||!positions.length)return;
    const color=accent(),sourceSet=new Set(settings.sources),targetSet=new Set(settings.targets),blockedSet=new Set(settings.blocked),focus=selectedNode,nodeStats=new Map((result?.nodeCurrent||[]).map(n=>[n.id,n]));
    projected=positions.map(project);
    if(view==="somata"&&appearance.contextVisible&&appearance.contextOpacity>0){
      ctx.globalAlpha=appearance.contextOpacity/100;const colors=new Map(),radius=.8*appearance.contextSize/100;
      for(const item of contextPositions){const p=project(item.point);if(p.z< -3.5||p.x<0||p.x>width||p.y<0||p.y>height)continue;
        const key=appearance.contextMode==="class"?item.category:"single";if(!colors.has(key))colors.set(key,contrastColor(appearance.contextMode==="class"?classColor(key).color:appearance.contextColor));ctx.fillStyle=colors.get(key);ctx.beginPath();ctx.arc(p.x,p.y,radius,0,Math.PI*2);ctx.fill();}
      ctx.globalAlpha=1;
    }
    const maxCurrent=Math.max(...drawnEdges.map(e=>e.conditionalSuccessfulTraversals||0),.00001),maxWeight=Math.max(...drawnEdges.map(e=>e.weight),1);
    if(appearance.edgesVisible&&appearance.edgeOpacity>0)drawnEdges.forEach((edge,index)=>{
      const a=projected[edge.sourceIndex],b=projected[edge.targetIndex];if(!a||!b)return;
      const selected=edge.key===selectedEdge,connected=focus&&(edge.source===focus||edge.target===focus),important=(edge.conditionalSuccessfulTraversals||0)/maxCurrent;
      ctx.globalAlpha=appearance.edgeOpacity/100;
      ctx.strokeStyle=contrastColor(selected?color:appearance.edgeColor);ctx.lineWidth=(selected?2.8:connected?1.3:.35+1.7*Math.sqrt(important||edge.weight/maxWeight*.08))*appearance.edgeWidth/100;
      ctx.setLineDash(blockedSet.has(edge.source)?[4,4]:[]);ctx.beginPath();ctx.moveTo(a.x,a.y);ctx.lineTo(b.x,b.y);ctx.stroke();ctx.setLineDash([]);
      if(selected||connected||index<22){const x=a.x+(b.x-a.x)*.77,y=a.y+(b.y-a.y)*.77,angle=Math.atan2(b.y-a.y,b.x-a.x),size=selected?5:3;ctx.fillStyle=ctx.strokeStyle;ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(x-size*Math.cos(angle-.5),y-size*Math.sin(angle-.5));ctx.lineTo(x-size*Math.cos(angle+.5),y-size*Math.sin(angle+.5));ctx.closePath();ctx.fill();}
    });ctx.globalAlpha=1;
    const maxNode=Math.max(...(result?.nodeCurrent||[]).map(n=>n.conditionalSuccessfulVisits||0),.001);
    const drawPriority=i=>dataset.nodes[i].id===focus?3:blockedSet.has(dataset.nodes[i].id)?2:targetSet.has(dataset.nodes[i].id)?1:0;
    const order=dataset.nodes.map((_,i)=>i).sort((a,b)=>drawPriority(a)-drawPriority(b)||projected[b].z-projected[a].z);
    if(appearance.neuronsVisible&&appearance.nodeOpacity>0)for(const i of order){
      const node=dataset.nodes[i],p=projected[i],stat=nodeStats.get(node.id),selected=node.id===focus,target=targetSet.has(node.id),source=sourceSet.has(node.id),blocked=blockedSet.has(node.id),radius=(2.8+2.4*Math.sqrt((stat?.conditionalSuccessfulVisits||0)/maxNode))*(nodeScale/100)*(selected?1.2:1);
      p.radius=radius;ctx.globalAlpha=appearance.nodeOpacity/100;
      // A white separation halo keeps solid soma markers distinct from edges.
      ctx.fillStyle="#fff";ctx.beginPath();if(target)ctx.rect(p.x-radius-1.5,p.y-radius-1.5,(radius+1.5)*2,(radius+1.5)*2);else ctx.arc(p.x,p.y,radius+1.5,0,Math.PI*2);ctx.fill();
      if(source&&!target){ctx.strokeStyle="#34474d";ctx.lineWidth=.8;ctx.beginPath();ctx.arc(p.x,p.y,radius+1.7,0,Math.PI*2);ctx.stroke();}
      if(selected){ctx.strokeStyle="#fff";ctx.lineWidth=4;ctx.beginPath();ctx.arc(p.x,p.y,radius+5,0,Math.PI*2);ctx.stroke();ctx.strokeStyle="#233940";ctx.lineWidth=2;ctx.stroke();}
      ctx.fillStyle=contrastColor(nodeColor(node).color);ctx.strokeStyle="#34474d";ctx.lineWidth=selected||target?1.3:.8;
      ctx.beginPath();if(target)ctx.rect(p.x-radius,p.y-radius,radius*2,radius*2);else ctx.arc(p.x,p.y,radius,0,Math.PI*2);ctx.fill();ctx.stroke();
      if(blocked){ctx.beginPath();ctx.moveTo(p.x-radius-2,p.y-radius-2);ctx.lineTo(p.x+radius+2,p.y+radius+2);ctx.moveTo(p.x+radius+2,p.y-radius-2);ctx.lineTo(p.x-radius-2,p.y+radius+2);ctx.strokeStyle="#fff";ctx.lineWidth=5;ctx.stroke();ctx.strokeStyle="#233940";ctx.lineWidth=2.3;ctx.stroke();}
      if(selected||target||labels){ctx.globalAlpha=appearance.nodeOpacity/100*(selected||target?1:.8);ctx.font=`${selected?"600 ":""}${selected?12:10}px system-ui,sans-serif`;const text=`${node.type||node.id}${selected?" · "+node.id:""}`,textWidth=ctx.measureText(text).width;let labelX=p.x+radius+5;if(labelX+textWidth>width-3)labelX=p.x-radius-5-textWidth;labelX=Math.max(3,Math.min(width-textWidth-3,labelX));const labelY=Math.max(12,Math.min(height-4,p.y+2));ctx.fillStyle="#fff";ctx.fillRect(labelX-2,labelY-11,textWidth+4,15);ctx.fillStyle=selected?color:"#526467";ctx.fillText(text,labelX,labelY);}
    }ctx.globalAlpha=1;
    if(paths){
      const t=(now-pathStart)/420;let ongoing=false;
      paths.forEach((path,i)=>{const progress=Math.max(0,t-(i%8)*.09),step=Math.floor(progress);if(step>=path.nodes.length-1)return;ongoing=true;const a=projected[nodeMap.get(path.nodes[step])],b=projected[nodeMap.get(path.nodes[step+1])];if(!a||!b)return;const f=progress-step;ctx.strokeStyle=color;ctx.globalAlpha=.25;ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(a.x,a.y);ctx.lineTo(b.x,b.y);ctx.stroke();ctx.globalAlpha=1;ctx.fillStyle=color;ctx.beginPath();ctx.arc(a.x+(b.x-a.x)*f,a.y+(b.y-a.y)*f,3.5,0,Math.PI*2);ctx.fill();});
      if(!ongoing){paths=null;el("graph-stop").hidden=true;}
    }
  }
  function updateDrawingEdges(){
    if(!result){drawnEdges=[];return;}
    const all=result.edgeCurrent.filter(e=>e.weight>=settings.minSynapses).sort((a,b)=>(b.conditionalSuccessfulTraversals||0)-(a.conditionalSuccessfulTraversals||0)||b.weight-a.weight||a.index-b.index);
    drawnEdges=all.slice(0,density);const present=new Set(drawnEdges.map(e=>e.key));
    if(selectedNode){for(const edge of all.filter(e=>e.source===selectedNode||e.target===selectedNode).slice(0,50))if(!present.has(edge.key)){drawnEdges.push(edge);present.add(edge.key);}}
    if(selectedEdge&&!present.has(selectedEdge)){const e=all.find(e=>e.key===selectedEdge);if(e)drawnEdges.push(e);}
    el("graph-summary").textContent=`${num(dataset.nodes.length)} neurons · ${num(all.length)} eligible connections`;
    el("graph-display-note").textContent=`${num(drawnEdges.length)} drawn / ${num(all.length)} calculated`;
  }
  function syncControls(){
    el("graph-preset").value=dataset.id;el("graph-rule").value=settings.rule;el("graph-horizon").value=settings.horizon;el("graph-horizon-value").textContent=settings.horizon;el("graph-threshold").value=settings.minSynapses;el("graph-density-value").textContent=density;el("graph-density").value=density;el("graph-view").value=view;
    el("graph-color-mode").value=colorMode;el("graph-node-size").value=nodeScale;el("graph-node-size-value").textContent=nodeScale+"%";
    syncAppearance();
  }
  function renderInspector(){
    if(!dataset)return;const index=nodeMap.get(selectedNode),node=dataset.nodes[index];if(!node)return;
    el("graph-selected").textContent=`${node.type||"Untyped"} · ${node.id}`;el("graph-selected-id").textContent=classPalette[node.superclass]?.[0]||node.superclass.replaceAll("_"," ");el("graph-selected-id").style.setProperty("--node-color",nodeColor(node).color);
    const stat=result?.nodeCurrent.find(n=>n.id===selectedNode),source=settings.sources.includes(node.id),target=settings.targets.includes(node.id),blocked=settings.blocked.includes(node.id);
    el("graph-node-detail").innerHTML=`<p class="node-instance">${esc(node.instance)}</p><div class="node-facts"><div><strong>${num(node.inStrength)}</strong><span>CNS input synapses</span></div><div><strong>${num(node.outStrength)}</strong><span>CNS output synapses</span></div><div><strong>${pct(coverage[index],1)}</strong><span>CNS output retained</span></div><div><strong>${(stat?.conditionalSuccessfulVisits||0).toFixed(3)}</strong><span>Visits / successful path</span></div></div>`;
    for(const [id,active] of [["graph-source",source],["graph-target",target],["graph-block",blocked]])el(id).setAttribute("aria-pressed",active);
    el("graph-source").disabled=target;el("graph-block").disabled=target;el("graph-block").textContent=blocked?"Unblock outputs":"Block outputs";
    const neighbors=model.edges.filter(e=>e.source===index||e.target===index).map(e=>({...e,actualWeight:settings.edgeOverrides[e.key]??e.weight})).sort((a,b)=>b.actualWeight-a.actualWeight).slice(0,12);
    el("graph-neighbors").innerHTML=neighbors.map(e=>{const outgoing=e.source===index,partner=dataset.nodes[outgoing?e.target:e.source];return `<button data-edge="${esc(e.key)}"><span>${outgoing?"→":"←"} ${esc(partner.type||"untyped")}<small>${partner.id}</small></span><span class="list-value">${num(e.actualWeight)}</span></button>`;}).join("")||'<p class="caption">No connections in this subgraph.</p>';
    el("graph-neighbors").querySelectorAll("button").forEach(button=>button.onclick=()=>selectEdge(...button.dataset.edge.split(">")));
    el("graph-edge-editor").hidden=!selectedEdge;
    if(selectedEdge){const edge=edgeMap.get(selectedEdge),a=dataset.nodes[edge.source],b=dataset.nodes[edge.target];el("graph-edge-label").textContent=`${a.type||a.id} ${a.id} → ${b.type||b.id} ${b.id}`;el("graph-edge-weight").value=settings.edgeOverrides[selectedEdge]??edge.weight;}
    el("graph-endpoints").innerHTML=(result?.endpoints||[]).slice().sort((a,b)=>b.intervention-a.intervention).map(e=>{const n=dataset.nodes[nodeMap.get(e.id)];return `<button data-node="${n.id}"><span>${esc(n.type||"untyped")}<small>${n.id}</small></span><span class="list-value">${pct(e.intervention,3)}</span></button>`;}).join("");
    el("graph-endpoints").querySelectorAll("button").forEach(button=>button.onclick=()=>selectNode(button.dataset.node));
  }
  function run(){
    if(!model)return null;stopAnimation();screenResults=null;el("graph-screen-results").hidden=true;syncControls();
    try{
      result=model.analyze(settings);settings=clone(result.settings);
      const fullBudgets=dataset.nodes.map(n=>n.outStrength);
      for(const [key,weight] of Object.entries(settings.edgeOverrides)){const edge=edgeMap.get(key);fullBudgets[edge.source]+=weight-edge.weight;}
      coverage=result.nodeCurrent.map((n,i)=>fullBudgets[i]>0?n.retainedOutput/fullBudgets[i]:0);
      baseOriginal=Object.keys(settings.edgeOverrides).length?model.analyze({...settings,edgeOverrides:{},blocked:[]}).baselineSuccess:result.baselineSuccess;
      const values=[[result.baselineSuccess,"Unblocked access"],[result.interventionSuccess,"After blocks"],[result.relativeLoss,"Relative block loss"]];
      el("graph-metrics").innerHTML=values.map(([value,label])=>`<div class="metric"><strong>${pct(value,3)}</strong><span>${label}</span></div>`).join("");
      el("graph-role-counts").textContent=`${settings.sources.length} sources · ${settings.targets.length} targets · ${settings.blocked.length} blocked`;
      const sourceSet=new Set(settings.sources),sourceRows=result.nodeCurrent.filter(n=>sourceSet.has(n.id)),kept=sourceRows.reduce((sum,n)=>sum+coverage[n.index],0)/sourceRows.length,edited=Object.keys(settings.edgeOverrides).length;
      el("graph-status").textContent=`Exact selected-subgraph calculation · mean source CNS output retained ${pct(kept,1)}${edited?` · ${edited} edited weights · original-weight access ${pct(baseOriginal,3)}`:""}`;
      statusOverride="";el("graph-sample").disabled=result.interventionSuccess<=0;el("graph-screen").disabled=result.interventionSuccess<=0;
      updateDrawingEdges();renderInspector();draw();return result;
    }catch(error){result=null;coverage=[];el("graph-metrics").querySelectorAll("strong").forEach(value=>value.textContent="—");el("graph-role-counts").textContent=`${settings.sources.length} sources · ${settings.targets.length} targets · ${settings.blocked.length} blocked`;notify(error.message);el("graph-sample").disabled=true;el("graph-screen").disabled=true;drawnEdges=model.edges.filter(e=>(settings.edgeOverrides[e.key]??e.weight)>=settings.minSynapses).slice(0,density).map(e=>({...e,source:dataset.nodes[e.source].id,target:dataset.nodes[e.target].id,sourceIndex:e.source,targetIndex:e.target,weight:settings.edgeOverrides[e.key]??e.weight}));renderInspector();draw();return null;}
  }
  function selectNode(id){if(!nodeMap.has(String(id)))throw Error("This neuron is outside the selected neighborhood.");selectedNode=String(id);selectedEdge=null;updateDrawingEdges();renderInspector();draw();return selectedNode;}
  function selectEdge(source,target){const key=String(source)+">"+String(target);if(!edgeMap.has(key))throw Error("This connection is outside the selected neighborhood.");selectedNode=String(source);selectedEdge=key;updateDrawingEdges();renderInspector();draw();return key;}
  function roleAction(role){
    if(!selectedNode)return;const id=selectedNode,isTarget=settings.targets.includes(id);
    if(role!=="target"&&isTarget){notify("Targets absorb on arrival. Remove the target role to block it or use it as a source.");return;}
    const key=role==="block"?"blocked":role==="source"?"sources":"targets",list=settings[key];settings[key]=list.includes(id)?list.filter(v=>v!==id):[...list,id];
    if(role==="target"&&settings.targets.includes(id)){settings.sources=settings.sources.filter(v=>v!==id);settings.blocked=settings.blocked.filter(v=>v!==id);}
    run();
  }
  function loadDataset(id,custom){
    const data=graphs.datasets.find(d=>d.id===id);if(!data)throw Error("Unknown graph neighborhood.");
    stopAnimation();dataset=data;model=GraphEngine.createModel(data);settings=custom?clone(custom):defaults(data);nodeMap=new Map(data.nodes.map((n,i)=>[n.id,i]));edgeMap=new Map(model.edges.map(e=>[e.key,e]));
    selectedNode=data.focus.find(id=>!data.defaultTargets.includes(id))||data.defaultSources[0]||data.nodes[0].id;selectedEdge=null;el("graph-search").value="";
    el("graph-neurons").innerHTML=data.nodes.map(n=>`<option value="${esc(n.type||"untyped")} · ${n.id}">${esc(n.instance)}</option>`).join("");
    el("graph-data-description").textContent=data.selection+" "+data.boundaryRule;
    prepareTypeColors();renderColorLegend();renderContextLegend();setPositions();run();resize();
  }
  function exportScenario(){
    if(!dataset||!result)throw Error("Choose valid sources and targets before exporting.");
    return {schema:"connectome-graph-scenario",version:1,release:graphs.release,datasetId:dataset.id,dataset_sha256:dataset.content_sha256,source_sha256:graphs.source_sha256,settings:clone(settings),selectedNode,selectedEdge,view:{mode:view,density,colorMode,nodeScale,frameContext,appearance:clone(appearance),camera:{...camera}},results:{scope:"exact selected CNS subgraph",baselineSuccess:result.baselineSuccess,interventionSuccess:result.interventionSuccess,relativeLoss:result.relativeLoss,absoluteLoss:result.absoluteLoss,originalWeightAccess:baseOriginal,endpoints:clone(result.endpoints)}};
  }
  function importScenario(input){
    if(!input||input.schema!=="connectome-graph-scenario"||input.version!==1||input.release!==graphs.release)throw Error("Unsupported scenario format or data release.");
    for(const [path,hash] of Object.entries(graphs.source_sha256))if(input.source_sha256?.[path]!==hash)throw Error("Scenario source hashes do not match this graph release.");
    const data=graphs.datasets.find(d=>d.id===input.datasetId);if(!data)throw Error("Unknown graph neighborhood.");
    if(input.dataset_sha256!==data.content_sha256)throw Error("Scenario neighborhood fingerprint differs from this graph snapshot.");
    if(!input.settings||typeof input.settings!=="object"||Array.isArray(input.settings))throw Error("Scenario settings must be a complete object.");
    for(const key of ["sources","targets","blocked","rule","horizon","minSynapses","edgeOverrides"])if(!Object.prototype.hasOwnProperty.call(input.settings,key))throw Error(`Scenario is missing ${key}.`);
    if(!Number.isInteger(input.settings.horizon)||input.settings.horizon<1||input.settings.horizon>100)throw Error("Scenario horizon must be from 1 to 100.");
    if(![1,5,10,20].includes(input.settings.minSynapses))throw Error("Scenario threshold must be 1, 5, 10 or 20 synapses.");
    if(!input.settings.edgeOverrides||typeof input.settings.edgeOverrides!=="object"||Array.isArray(input.settings.edgeOverrides))throw Error("Scenario edge weights must be an object.");
    if(Object.values(input.settings.edgeOverrides).some(weight=>!Number.isSafeInteger(weight)||weight<0||weight>100000000))throw Error("Scenario weights must be integers from 0 to 100,000,000.");
    const restoredAppearance=readAppearance(input.view?.appearance);
    // Validate the complete imported model before replacing the active scenario.
    GraphEngine.createModel(data).analyze(input.settings);
    view=["topology","somata"].includes(input.view?.mode)?input.view.mode:"topology";density=Math.min(1200,Math.max(100,Number(input.view?.density)||450));
    colorMode=["class","type","type-all","single"].includes(input.view?.colorMode)?input.view.colorMode:"class";
    nodeScale=Number.isFinite(input.view?.nodeScale)?Math.round(Math.max(25,Math.min(175,input.view.nodeScale))/5)*5:80;
    appearance=restoredAppearance;frameContext=input.view?.frameContext===true;
    loadDataset(input.datasetId,input.settings);
    if(input.selectedNode&&nodeMap.has(String(input.selectedNode)))selectNode(input.selectedNode);
    if(input.selectedEdge&&edgeMap.has(input.selectedEdge))selectEdge(...input.selectedEdge.split(">"));
    if(input.view?.camera){for(const key of ["yaw","pitch","zoom","panX","panY"]){const value=input.view.camera[key];if(Number.isFinite(value))camera[key]=Math.max(key==="zoom"?.25:-10000,Math.min(key==="zoom"?8:10000,value));}}
    syncControls();draw();notify("Scenario restored · exact results recomputed locally");return exportScenario();
  }
  function download(filename,type,content){const url=URL.createObjectURL(new Blob([content],{type})),a=document.createElement("a");a.href=url;a.download=filename;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
  function hitTest(x,y){
    const nodes=appearance.neuronsVisible&&appearance.nodeOpacity>0?projected.map((p,i)=>({i,d:Math.hypot(p.x-x,p.y-y)})).filter(v=>v.d<Math.max(9,projected[v.i].radius+4)).sort((a,b)=>a.d-b.d):[];if(nodes.length)return {node:dataset.nodes[nodes[0].i].id};
    if(!appearance.edgesVisible||appearance.edgeOpacity===0)return null;
    let match=null,distance=5;for(const edge of drawnEdges){const a=projected[edge.sourceIndex],b=projected[edge.targetIndex],dx=b.x-a.x,dy=b.y-a.y,l=dx*dx+dy*dy;if(!l)continue;const t=Math.max(0,Math.min(1,((x-a.x)*dx+(y-a.y)*dy)/l)),d=Math.hypot(a.x+t*dx-x,a.y+t*dy-y);if(d<distance){distance=d;match={edge:edge.key};}}return match;
  }
  canvas.addEventListener("pointerdown",event=>{pointer={x:event.offsetX,y:event.offsetY,downX:event.offsetX,downY:event.offsetY,shift:event.shiftKey,moved:false};canvas.setPointerCapture(event.pointerId);});
  canvas.addEventListener("pointermove",event=>{
    if(!dataset)return;const x=event.offsetX,y=event.offsetY;
    if(pointer){const dx=x-pointer.x,dy=y-pointer.y;if(Math.hypot(x-pointer.downX,y-pointer.downY)>4)pointer.moved=true;if(pointer.shift){camera.panX+=dx;camera.panY+=dy;}else{camera.yaw+=dx*.008;camera.pitch=Math.max(-1.4,Math.min(1.4,camera.pitch+dy*.008));}pointer.x=x;pointer.y=y;el("graph-tooltip").hidden=true;draw();return;}
    const hit=hitTest(x,y);hover=hit;
    if(hit){let text;if(hit.node){const n=dataset.nodes[nodeMap.get(hit.node)];text=`${esc(n.type||"Untyped")} · ${n.id}<br>${esc(n.instance)}`;}else{const e=edgeMap.get(hit.edge),a=dataset.nodes[e.source],b=dataset.nodes[e.target];text=`${esc(a.type||a.id)} → ${esc(b.type||b.id)}<br>${num(settings.edgeOverrides[e.key]??e.weight)} synapses · click to edit`;}
      const tip=el("graph-tooltip");tip.innerHTML=text;tip.style.left=Math.min(width-190,x+14)+"px";tip.style.top=Math.max(44,Math.min(height-20,y+48))+"px";tip.hidden=false;canvas.style.cursor="pointer";
    }else{el("graph-tooltip").hidden=true;canvas.style.cursor="grab";}
  });
  canvas.addEventListener("pointerup",event=>{if(!pointer)return;const moved=pointer.moved;pointer=null;if(moved)return;const hit=hitTest(event.offsetX,event.offsetY);if(!hit)return;if(hit.node){selectNode(hit.node);const mode=el("graph-mode").value;if(mode!=="inspect")roleAction(mode);}else selectEdge(...hit.edge.split(">"));});
  canvas.addEventListener("pointercancel",()=>{pointer=null;});canvas.addEventListener("pointerleave",()=>el("graph-tooltip").hidden=true);
  canvas.addEventListener("wheel",event=>{event.preventDefault();camera.zoom=Math.max(.25,Math.min(8,camera.zoom*Math.exp(-event.deltaY*.001)));draw();},{passive:false});
  canvas.addEventListener("keydown",event=>{if(!["ArrowLeft","ArrowRight","ArrowUp","ArrowDown","+","-","0"].includes(event.key))return;event.preventDefault();if(event.key==="0")return fit();if(event.key==="+")camera.zoom=Math.min(8,camera.zoom*1.1);else if(event.key==="-")camera.zoom=Math.max(.25,camera.zoom/1.1);else if(event.key==="ArrowLeft")camera.yaw-=.1;else if(event.key==="ArrowRight")camera.yaw+=.1;else camera.pitch+=event.key==="ArrowUp"?-.1:.1;draw();});
  el("graph-preset").addEventListener("change",()=>loadDataset(el("graph-preset").value));
  el("graph-focus").onclick=()=>{if(!dataset)return;const query=el("graph-search").value.trim().toLowerCase(),found=dataset.nodes.find(n=>n.id===query)||dataset.nodes.find(n=>`${n.type} · ${n.id}`.toLowerCase()===query)||dataset.nodes.find(n=>[n.type,n.instance].some(s=>s?.toLowerCase().includes(query)));if(found&&query)selectNode(found.id);else notify("No matching body in this neighborhood.");};
  el("graph-search").addEventListener("keydown",event=>{if(event.key==="Enter")el("graph-focus").click();});
  for(const [id,key] of [["graph-rule","rule"],["graph-horizon","horizon"],["graph-threshold","minSynapses"]])el(id).addEventListener("input",()=>{settings[key]=key==="rule"?el(id).value:Number(el(id).value);run();});
  el("graph-view").onchange=()=>{view=el("graph-view").value;frameContext=false;setPositions();};
  el("graph-color-mode").onchange=()=>{colorMode=el("graph-color-mode").value;renderColorLegend();renderInspector();draw();};
  el("graph-node-size").oninput=()=>{nodeScale=Number(el("graph-node-size").value);el("graph-node-size-value").textContent=nodeScale+"%";draw();};
  el("graph-appearance-toggle").onclick=()=>{const panel=el("graph-appearance");panel.hidden=!panel.hidden;el("graph-appearance-toggle").setAttribute("aria-expanded",!panel.hidden);};
  el("graph-appearance-close").onclick=()=>{el("graph-appearance").hidden=true;el("graph-appearance-toggle").setAttribute("aria-expanded",false);el("graph-appearance-toggle").focus();};
  document.addEventListener("keydown",event=>{if(event.key==="Escape"&&!el("graph-appearance").hidden)el("graph-appearance-close").click();});
  for(const [key,id] of Object.entries(appearanceControls))el(id).addEventListener("input",()=>{
    const input=el(id);appearance[key]=input.type==="checkbox"?input.checked:input.type==="range"?Number(input.value):input.value;
    if(key==="neuronColor")colorMode="single";if(key==="contextColor")appearance.contextMode="single";
    if(["neuronColor","contextColor","contextMode"].includes(key)){syncControls();renderColorLegend();renderContextLegend();renderInspector();}else{const output=el(id+"-value");if(output)output.textContent=appearance[key]+"%";}
    draw();
  });
  el("graph-appearance-reset").onclick=resetAppearance;
  el("graph-show-all").onclick=()=>{appearance.neuronsVisible=true;appearance.contextVisible=true;appearance.edgesVisible=true;for(const key of ["nodeOpacity","contextOpacity","edgeOpacity"])if(appearance[key]===0)appearance[key]=appearanceDefaults[key];updateAppearance();};
  el("graph-color-all").onclick=()=>{const chosen=el("graph-all-color").value;appearance.neuronColor=chosen;appearance.contextColor=chosen;appearance.edgeColor=chosen;colorMode="single";appearance.contextMode="single";updateAppearance();};
  el("graph-fit-context").onclick=()=>{view="somata";frameContext=true;setPositions();syncControls();};
  el("graph-density").oninput=()=>{density=Number(el("graph-density").value);el("graph-density-value").textContent=density;updateDrawingEdges();draw();};
  for(const [id,role] of [["graph-source","source"],["graph-target","target"],["graph-block","block"]])el(id).onclick=()=>roleAction(role);
  for(const [id,key] of [["graph-clear-sources","sources"],["graph-clear-targets","targets"],["graph-clear-blocks","blocked"]])el(id).onclick=()=>{settings[key]=[];run();};
  el("graph-edge-apply").onclick=()=>{if(!selectedEdge)return;const weight=Number(el("graph-edge-weight").value);if(!Number.isSafeInteger(weight)||weight<0||weight>100000000)return notify("Use a whole synapse weight from 0 to 100,000,000.");settings.edgeOverrides[selectedEdge]=weight;run();};
  el("graph-reset").onclick=()=>{view="somata";density=450;colorMode="class";nodeScale=80;appearance=clone(appearanceDefaults);frameContext=false;loadDataset(dataset.id);};el("graph-fit").onclick=fit;
  el("graph-zoom-in").onclick=()=>{camera.zoom=Math.min(8,camera.zoom*1.2);draw();};el("graph-zoom-out").onclick=()=>{camera.zoom=Math.max(.25,camera.zoom/1.2);draw();};
  el("graph-labels").onclick=()=>{labels=!labels;el("graph-labels").setAttribute("aria-pressed",labels);draw();};
  el("graph-spin").onclick=()=>{spin=!spin;el("graph-spin").setAttribute("aria-pressed",spin);if(spin)startFrame();};
  el("graph-snapshot").onclick=()=>{draw();canvas.toBlob(blob=>{if(!blob)return;const url=URL.createObjectURL(blob),a=document.createElement("a");a.href=url;a.download=`connectome-${dataset.id}.png`;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);});};
  el("graph-export").onclick=()=>{try{download(`connectome-${dataset.id}-scenario.json`,"application/json",JSON.stringify(exportScenario(),null,2)+"\n");}catch(error){notify(error.message);}};
  el("graph-import").onchange=async event=>{const file=event.target.files[0];if(!file)return;if(file.size>2*1024*1024)return notify("Scenario file must be smaller than 2 MB.");try{importScenario(JSON.parse(await file.text()));}catch(error){notify(error.message);}finally{event.target.value="";}};
  el("graph-sample").onclick=()=>{if(!result)return;stopAnimation();const sample=model.samplePaths(settings,{count:24,seed:20261212});if(!sample.paths.length)return notify("No successful route exists for this scenario and horizon.");if(matchMedia("(prefers-reduced-motion: reduce)").matches)return notify("24 successful routes sampled · animation disabled by reduced-motion preference");paths=sample.paths;pathStart=performance.now();el("graph-stop").hidden=false;notify("24 routes sampled conditional on success · seed 20261212 · access probability is the exact value above");startFrame();};
  el("graph-stop").onclick=stopAnimation;
  el("graph-screen").textContent="Screen 12 high-current bodies";
  el("graph-screen").onclick=()=>{if(!result)return;el("graph-screen").disabled=true;notify("Computing 12 exact local output blocks…");setTimeout(()=>{try{const screened=model.screenCandidates(settings,{limit:12});screenResults=screened.results;el("graph-screen-results").hidden=false;el("graph-screen-list").innerHTML=screenResults.map(r=>{const n=dataset.nodes[nodeMap.get(r.id)];return `<button data-node="${n.id}"><span>${esc(n.type||"untyped")}<small>${n.id}</small></span><span class="list-value">${pct(r.relativeLoss,2)}</span></button>`;}).join("");el("graph-screen-list").querySelectorAll("button").forEach(button=>button.onclick=()=>selectNode(button.dataset.node));notify("Exact additional-block losses for 12 high-current bodies · selected subgraph · exploratory candidate subset");}catch(error){notify(error.message);}finally{el("graph-screen").disabled=false;}},20);};
  new ResizeObserver(resize).observe(canvas);
  new MutationObserver(()=>{if(!el("connectome").hidden){resize();if(spin)startFrame();}else{spin=false;paths=null;el("graph-spin").setAttribute("aria-pressed","false");el("graph-stop").hidden=true;}}).observe(el("connectome"),{attributes:true,attributeFilter:["hidden"]});
  window.GraphLab={getState:()=>({datasetId:dataset?.id,dataset:dataset?{id:dataset.id,nodes:dataset.nodes,edges:dataset.edges}:null,settings:settings?clone(settings):null,selectedNode,selectedEdge,result:result?{baselineSuccess:result.baselineSuccess,interventionSuccess:result.interventionSuccess,absoluteLoss:result.absoluteLoss,relativeLoss:result.relativeLoss,sourceOutputCoverage:settings.sources.reduce((sum,id)=>sum+coverage[nodeMap.get(id)],0)/settings.sources.length,endpoints:clone(result.endpoints)}:null}),selectNode,selectEdge,run,exportScenario,importScenario};
  async function initialize(){try{graphs=window.GRAPH_DATA;if(!graphs){const response=await fetch("graphs.json");if(!response.ok)throw Error("Graph data could not load.");graphs=await response.json();}el("graph-preset").innerHTML=graphs.datasets.map(d=>`<option value="${d.id}">${esc(d.label)}</option>`).join("");el("connectome").querySelectorAll("button,input,select").forEach(control=>control.disabled=false);loadDataset(graphs.datasets[0].id);}catch(error){notify(error.message+" Try the standalone HTML download.");console.error(error);}}
  el("connectome").querySelectorAll("button,input,select").forEach(control=>control.disabled=true);
  initialize();
})();
