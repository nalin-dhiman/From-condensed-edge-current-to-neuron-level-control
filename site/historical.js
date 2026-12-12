/* Display controls for the unchanged archived Plotly map. */
(function () {
  "use strict";
  const el=id=>document.getElementById(id),frame=el("historical-map");
  const contextNames=new Set(["medulla","lobula","lobula plate","unknown"]);
  const defaults={
    context:{visible:true,mode:"original",color:"#426f88",opacity:55,size:1.5},
    markers:{visible:true,mode:"original",color:"#2e7b7f",opacity:100,size:65},
    links:{visible:true,mode:"original",color:"#486778",opacity:55,size:85}
  };
  let plot,Plotly,groups,original,ready=false,pending=Promise.resolve(),scheduled=false;
  const queued=new Map();
  const clone=value=>JSON.parse(JSON.stringify(value));
  // Alpha is controlled once, through the layer slider, rather than multiplied
  // by the archived RGBA line color's embedded alpha.
  const opaqueColor=color=>typeof color==="string"?color.replace(/^rgba\(([^,]+),([^,]+),([^,]+),[^)]+\)$/,"rgb($1,$2,$3)"):color;
  function value(layer,key){const input=el(`historical-${layer}-${key}`);return key==="visible"?input.checked:key==="opacity"||key==="size"?Number(input.value):input.value;}
  function updateOutputs(layer){
    el(`historical-${layer}-opacity-value`).textContent=value(layer,"opacity")+"%";
    el(`historical-${layer}-size-value`).textContent=value(layer,"size")+(layer==="context"?"":"%");
  }
  function apply(layer){
    updateOutputs(layer);if(!ready)return pending;
    const state=Object.fromEntries(Object.keys(defaults[layer]).map(key=>[key,value(layer,key)]));
    queued.set(layer,state);if(scheduled)return pending;scheduled=true;
    pending=pending.then(async()=>{
      // Coalesce rapid slider input, and render once per layer rather than once
      // for every trace in the much larger archived graph.
      while(queued.size){
        const [next,config]=queued.entries().next().value;queued.delete(next);
        const indices=groups[next],update={visible:config.visible,opacity:1};
        if(next==="links"){
          update.opacity=config.opacity/100;
          update["line.color"]=indices.map(index=>config.mode==="custom"?config.color:opaqueColor(original[index].line.color));
          update["line.width"]=indices.map(index=>original[index].line.width*config.size/100);
        }else{
          update["marker.opacity"]=config.opacity/100;
          update["marker.color"]=indices.map(index=>config.mode==="custom"?config.color:original[index].marker.color);
          update["marker.size"]=indices.map(index=>next==="context"?config.size:original[index].marker.size*config.size/100);
        }
        await Plotly.restyle(plot,update,indices);
      }
      el("historical-status").textContent="Display updated";
    }).catch(error=>{queued.clear();el("historical-status").textContent="Display update failed: "+error.message;}).finally(()=>{scheduled=false;});
    return pending;
  }
  function reset(){
    for(const [layer,settings] of Object.entries(defaults)){
      for(const [key,value] of Object.entries(settings)){
        const input=el(`historical-${layer}-${key}`);if(key==="visible")input.checked=value;else input.value=value;
      }
      apply(layer);
    }
  }
  function resizeMap(){
    if(!ready)return;
    const narrow=frame.clientWidth<600;
    // The archived layout reserves a right-hand legend column. Keep the
    // complete 3D scene visible on narrow screens and move its legend below.
    pending=pending.then(()=>Plotly.relayout(plot,{
      width:frame.clientWidth-2,height:frame.clientHeight-2,
      "scene.domain.x":narrow?[0,1]:[0,.82],"scene.domain.y":narrow?[.32,1]:[0,1],
      "legend.orientation":narrow?"h":"v","legend.x":narrow?0:.84,
      "legend.y":narrow?.27:1,"legend.xanchor":"left","legend.yanchor":"top",
      "legend.entrywidth":narrow?1:0,"legend.entrywidthmode":"fraction",
      "legend.font.size":narrow?10:12
    })).catch(error=>{el("historical-status").textContent="Display resize failed: "+error.message;});
  }
  function initialize(){
    if(ready)return;
    const doc=frame.contentDocument,win=frame.contentWindow;
    plot=doc?.querySelector(".js-plotly-plot");Plotly=win?.Plotly;
    if(!plot?.data||!Plotly){setTimeout(initialize,100);return;}
    groups={context:[],markers:[],links:[]};
    original=plot.data.map(trace=>({marker:clone(trace.marker||{}),line:clone(trace.line||{})}));
    plot.data.forEach((trace,index)=>{
      if(trace.type!=="scatter3d")return;
      if(trace.mode==="lines")groups.links.push(index);
      else if(trace.mode==="markers")groups[contextNames.has(trace.name)?"context":"markers"].push(index);
    });
    if(groups.context.length!==4||!groups.markers.length||!groups.links.length){el("historical-status").textContent="Map layers unavailable";return;}
    ready=true;el("historical-controls").disabled=false;
    reset();
    window.HistoricalMap={getState:()=>({ready,groups:clone(groups)}),whenIdle:()=>pending};
    new ResizeObserver(resizeMap).observe(frame);
  }
  for(const layer of Object.keys(defaults))for(const key of Object.keys(defaults[layer])){
    const input=el(`historical-${layer}-${key}`);
    input.addEventListener(key==="opacity"||key==="size"||key==="color"?"input":"change",()=>{
      if(key==="color")el(`historical-${layer}-mode`).value="custom";
      apply(layer);
    });
  }
  el("historical-show-all").onclick=()=>{for(const layer of Object.keys(defaults)){el(`historical-${layer}-visible`).checked=true;apply(layer);}};
  el("historical-reset").onclick=reset;
  frame.addEventListener("load",initialize);
  if(frame.contentDocument?.readyState==="complete")initialize();
})();
