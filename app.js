/* No dependencies or remote requests beyond the versioned data snapshot. */
"use strict";
const REPOSITORY = "https://github.com/nalin-dhiman/From-condensed-edge-current-to-neuron-level-control";
const TABLES = REPOSITORY + "/blob/main/releases/2026-12-12/expanded/results/";
const $ = id => document.getElementById(id);
const format = value => Number(value).toLocaleString("en-US");
const percent = (value, digits=2) => value == null ? "—" : (100*value).toFixed(digits)+"%";
const escapeHTML = value => String(value ?? "").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
let DATA, current, selected, shown=20, animation;

function openTab(id, updateHash=true) {
  if (!["results","compare","simulator"].includes(id)) return;
  document.querySelectorAll('[role="tab"]').forEach(tab=>{const active=tab.id === "tab-"+id;tab.setAttribute("aria-selected",active);tab.tabIndex=active?0:-1;});
  document.querySelectorAll('[role="tabpanel"]').forEach(panel=>panel.hidden=panel.id!==id);
  if(id!=="simulator") stopAnimation();
  if(updateHash) history.replaceState(null,"","#"+id);
}
document.querySelectorAll('[role="tab"]').forEach((tab,i,tabs)=>{
  tab.addEventListener("click",()=>openTab(tab.getAttribute("aria-controls")));
  tab.addEventListener("keydown",event=>{
    if(!["ArrowLeft","ArrowRight","Home","End"].includes(event.key)) return;
    event.preventDefault();
    const index=event.key==="Home"?0:event.key==="End"?tabs.length-1:(i+(event.key==="ArrowRight"?1:-1)+tabs.length)%tabs.length;
    tabs[index].focus();openTab(tabs[index].getAttribute("aria-controls"));
  });
});
document.querySelectorAll("[data-open-tab]").forEach(link=>link.addEventListener("click",()=>openTab(link.dataset.openTab)));
window.addEventListener("hashchange",()=>openTab(location.hash.slice(1),false));

function metrics(element, entries) {
  element.innerHTML=entries.map(([value,label])=>`<div class="metric"><strong>${escapeHTML(value)}</strong><span>${escapeHTML(label)}</span></div>`).join("");
}
function bars(element, values, options={}) {
  element.replaceChildren();
  const maximum=Math.max(...values.map(v=>Math.max(v.value || 0,v.high || 0)),.000001)*1.02;
  for(const value of values){
    const row=document.createElement(options.onClick?"button":"div");row.className="bar-row"+(value.active?" active":"");
    row.title=value.title || `${value.label}: ${percent(value.value,3)}`;
    const width=Math.max(0,value.value)/maximum*100;
    row.innerHTML=`<span class="bar-label">${escapeHTML(value.label)}${value.sub?`<small>${escapeHTML(value.sub)}</small>`:""}</span><span class="bar-track"><span class="bar-fill" style="width:${width}%"></span>${value.low!=null?`<span class="whisker" style="left:${100*value.low/maximum}%;width:${100*(value.high-value.low)/maximum}%"></span>`:""}</span><span class="bar-value">${percent(value.value,options.digits??2)}</span>`;
    if(options.onClick){row.addEventListener("click",()=>options.onClick(value.id));row.setAttribute("aria-label",`Inspect ${value.label}, body ${value.id}, Monte Carlo loss ${percent(value.value,3)}`);}
    element.append(row);
  }
}
function conditionContext(summary,id) {
  const scope=id.startsWith("regional")?"Coordinate-independent regional neuronal graph":"Whole-CNS annotated-neuron graph";
  let rule=summary.rule==="closed"?"retained outputs are row normalized":"output deficits are allocated to failure";
  if(id.includes("threshold5_fixed_budget"))rule="edges below five synapses are removed; original output budgets are held fixed";
  return `${scope} · ${format(summary.nodes)} bodies · ${format(summary.edges)} connections · ${summary.source}; ${rule}.`;
}
function renderCondition(){
  current=DATA.conditions.find(c=>c.id===$("condition").value);
  selected=current.candidates.some(c=>c.bodyId===selected)?selected:current.candidates[0].bodyId;
  shown=20;$("candidate-search").value="";
  const s=current.summary;
  $("condition-context").textContent=conditionContext(s,current.id);
  metrics($("condition-metrics"),[[percent(s.success_exact,3),"Exact baseline access"],[format(s.sources),"Non-target sources"],[format(s.targets),"Absorbing target bodies"],[s.horizon,"Graph transitions"]]);
  for(const [id,file] of [["download-screen","all_neurons.csv.gz"],["download-exact","selected_exact.csv"],["download-targets","per_target.csv"]])$(id).href=TABLES+current.id+"/"+file;
  bars($("target-chart"),current.targets.slice(0,15).map(t=>({label:t.cell_type||"untyped",sub:t.bodyId,value:t.share_of_success})),{digits:2});
  const share=current.targets.slice(0,15).reduce((sum,t)=>sum+t.share_of_success,0);
  $("target-note").textContent=`Largest ${Math.min(15,s.targets)} of ${format(s.targets)} target shares (${percent(share)} of all successful routes). Shares use the first target reached and sum to 100% across the full target set.`;
  const feature=current.features.find(f=>f.feature==="in_strength");
  const union=current.unions.find(f=>f.selection==="route_interception"), strength=current.unions.find(f=>f.selection==="in_strength");
  $("feature-detail").innerHTML=`<div class="feature-stat"><span>In-strength vs. interception<br><small>Spearman correlation across eligible neurons</small></span><strong>${feature?.spearman?.toFixed(3)??"—"}</strong></div><div class="feature-stat"><span>Shared bodies in the two top-20 sets</span><strong>${feature?.top20_overlap??"—"} / 20</strong></div><div class="feature-stat"><span>Exact joint loss · interception top 20</span><strong>${percent(union?.exact_union_loss)}</strong></div><div class="feature-stat"><span>Exact joint loss · in-strength top 20</span><strong>${percent(strength?.exact_union_loss)}</strong></div>`;
  renderSelection();renderTable();
}
function renderSelection(){
  const candidate=current.candidates.find(c=>c.bodyId===selected);
  $("candidate-name").textContent=`${candidate.cell_type||"Untyped"} · ${candidate.bodyId}`;
  const exact=candidate.effect_exact;
  $("candidate-detail").innerHTML=`<p class="estimate-line">${escapeHTML(candidate.instance)} · MC rank ${format(candidate.rank_mc)}</p><div class="detail-grid"><div><strong>${percent(exact??candidate.effect_mc,3)}</strong><span>${exact!=null?"Exact relative loss":"Monte Carlo relative loss"}</span></div><div><strong>${(100*current.summary.success_exact*(exact??candidate.effect_mc)).toFixed(4)} pp</strong><span>Absolute access loss · percentage points</span></div><div><strong>${format(candidate.in_strength)}</strong><span>In-strength · synapses in this graph</span></div><div><strong>${percent(candidate.output_retained_fraction,1)}</strong><span>Output retained / exported output budget</span></div></div><p class="estimate-line">MC estimate ${percent(candidate.effect_mc,3)} · 95% interval ${percent(candidate.ci_low,3)}–${percent(candidate.ci_high,3)}.</p><p class="caption">${format(current.summary.successful_draws)} successful-path draws in two seeded ensembles. The interval describes sampling uncertainty in the MC estimate.</p>`;
  bars($("ranking-chart"),current.candidates.slice(0,12).map(c=>({label:c.cell_type||"untyped",sub:c.bodyId,id:c.bodyId,value:c.effect_mc,low:c.ci_low,high:c.ci_high,active:c.bodyId===selected})),{onClick:body=>{selected=body;renderSelection();}});
  const decomposition=current.decomposition[selected];
  if(decomposition){
    bars($("decomposition-chart"),decomposition.map(t=>({label:t.cell_type||"untyped",sub:t.bodyId,value:t.share})),{digits:1});
    const sum=decomposition.reduce((a,t)=>a+t.share,0);
    $("decomposition-note").textContent=`Displayed contributions cover ${percent(sum,2)} of this body's exact loss. Target bodies are identified separately even when their types match.`;
  }else{
    $("decomposition-chart").replaceChildren();
    $("decomposition-note").textContent="An exact per-target decomposition was not computed for this body. Select an exactly evaluated body or download the complete sampling screen.";
  }
}
function renderTable(){
  const search=$("candidate-search").value.toLowerCase().trim(), order=$("candidate-sort").value;
  const found=current.candidates.filter(c=>[c.bodyId,c.cell_type,c.instance].some(v=>v.toLowerCase().includes(search)));
  found.sort((a,b)=>order==="rank"?a.rank_mc-b.rank_mc:(b[order]??-Infinity)-(a[order]??-Infinity));
  $("candidate-table").innerHTML=found.slice(0,shown).map(c=>`<tr><td>${format(c.rank_mc)}</td><td><button class="cell-button" data-body="${escapeHTML(c.bodyId)}">${escapeHTML(c.cell_type||"untyped")} · ${escapeHTML(c.bodyId)}</button><small>${escapeHTML(c.instance)}</small></td><td>${percent(c.effect_mc,3)}</td><td>${percent(c.effect_exact,3)}</td><td>${format(c.in_strength)}</td><td>${percent(c.output_retained_fraction,1)}</td></tr>`).join("") || '<tr><td colspan="6">No matches in this snapshot. See the full screen for other bodies.</td></tr>';
  $("candidate-table").querySelectorAll("button").forEach(button=>button.addEventListener("click",()=>{selected=button.dataset.body;renderSelection();$("candidate-name").scrollIntoView({block:"center",behavior:"smooth"});}));
  $("table-count").textContent=`${Math.min(shown,found.length)} of ${found.length} matching snapshot bodies`;
  $("more-candidates").hidden=shown>=found.length;
}
function renderComparison(){
  const body=$("compare-candidate").value,common=$("compare-mode").value==="common";
  let records;
  if(common){
    const labels={reference_regional:"Coordinate-filtered regional",coordinate_free_regional:"Coordinate-independent regional",whole_cns:"Whole CNS"};
    records=DATA.common_sources.filter(r=>r.bodyId===body).map(r=>({label:`${labels[r.graph]} · ${r.rule==="closed"?"row normalized":"output budget"}`,sources:r.sources,baseline:r.baseline_exact,effect:r.effect_exact}));
    $("compare-note").textContent="The same 46,291 non-target source bodies and the same 15 target bodies are held fixed across all five comparisons. Horizon: 50 transitions. Graph scope and the output rule vary as labelled.";
  }else{
    records=DATA.conditions.map(c=>({label:c.label,sources:c.summary.sources,baseline:c.summary.success_exact,effect:c.candidates.find(r=>r.bodyId===body)?.effect_exact}));
    $("compare-note").textContent="Each condition uses its own stated source universe, target set, horizon, threshold and output rule. Differences between these rows can involve several model choices. Use the common-source view to hold source and target identities fixed.";
  }
  bars($("comparison-chart"),records.map(r=>({label:r.label,value:r.effect,title:`${r.label}\nSources: ${r.sources}\nBaseline: ${percent(r.baseline,4)}\nExact loss: ${percent(r.effect,4)}`})),{digits:3});
  $("comparison-table").innerHTML=records.map(r=>`<tr><td>${escapeHTML(r.label)}</td><td>${format(r.sources)}</td><td>${percent(r.baseline,4)}</td><td>${percent(r.effect,4)}</td></tr>`).join("");
}
$("condition").addEventListener("change",renderCondition);
$("candidate-search").addEventListener("input",()=>{shown=20;renderTable();});
$("candidate-sort").addEventListener("change",renderTable);
$("more-candidates").addEventListener("click",()=>{shown+=40;renderTable();});
$("compare-candidate").addEventListener("change",renderComparison);
$("compare-mode").addEventListener("change",renderComparison);

// The teaching model is computed locally and remains usable if data loading fails.
const positions=[[70,185],[250,80],[250,290],[440,185],[600,310],[650,80]];
const SVG="http://www.w3.org/2000/svg";
let toyModel,toyHorizon,toyExact;
function toyOptions(){
  return {rule:$("toy-rule").value,targets:$("toy-targets").value,intervention:$("toy-intervention").value,candidate:$("toy-candidate").value,horizon:Number($("toy-horizon").value),directWeight:Number($("toy-direct").value),outside:Number($("toy-outside").value),blockFraction:Number($("toy-block").value)/100};
}
function drawNetwork(options){
  const svg=$("toy-network");
  svg.innerHTML='<defs><marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0L8 4L0 8" fill="none" stroke="#90aaa1" stroke-width="1.2"/></marker></defs>';
  const edgeGroups=[];
  for(const [i,j,w] of toyModel.edges){
    const [x1,y1]=positions[i],[x2,y2]=positions[j],dx=x2-x1,dy=y2-y1,length=Math.hypot(dx,dy),ux=dx/length,uy=dy/length;
    const removed=i===toyModel.removed||j===toyModel.removed, blocked=options.intervention==="block"&&RouteToy.nodes[i]===options.candidate;
    // Offset the reciprocal A/C edges so both arrowheads remain visible.
    const offset=(i===1&&j===3)||(i===3&&j===1)?9:0;
    const sx=x1+ux*25-uy*offset,sy=y1+uy*25+ux*offset,ex=x2-ux*29-uy*offset,ey=y2-uy*29+ux*offset;
    const group=document.createElementNS(SVG,"g");group.setAttribute("opacity",removed?"0.18":toyModel.targets.includes(i)?"0.28":"1");
    group.innerHTML=`<line x1="${sx}" y1="${sy}" x2="${ex}" y2="${ey}" stroke="${blocked?"#bb8173":"#9bb5ab"}" stroke-width="${Math.min(4,1+w*.35)}" marker-end="url(#arrow)" ${removed?'stroke-dasharray="5 5"':''}/><rect x="${(sx+ex)/2-10-uy*8}" y="${(sy+ey)/2-10+ux*8}" width="20" height="19" rx="5" fill="#fff"/><text x="${(sx+ex)/2-uy*8}" y="${(sy+ey)/2+4+ux*8}" font-size="12" fill="#52746b" text-anchor="middle">${w}</text>`;
    svg.append(group);edgeGroups.push(group);
  }
  const external=document.createElementNS(SVG,"g");external.setAttribute("opacity",options.rule==="budget"&&options.outside>0?"1":"0.3");
  external.innerHTML=`<path d="M250 55L250 16L380 16" fill="none" stroke="#ad7c54" stroke-width="1.5" stroke-dasharray="5 4" marker-end="url(#arrow)"/><text x="390" y="20" font-size="12" fill="#956f4e">outside · ${options.outside}</text>`;svg.append(external);
  RouteToy.nodes.forEach((name,i)=>{
    const [x,y]=positions[i],isTarget=toyModel.targets.includes(i),isSelected=name===options.candidate;
    const group=document.createElementNS(SVG,"g");group.setAttribute("transform",`translate(${x} ${y})`);
    const fill=isTarget?"#bd8545":isSelected?"#ad5147":i===0?"#2e7b7f":"#e9efea";
    group.innerHTML=`<circle r="24" fill="${fill}" stroke="${isSelected?"#ad5147":"#91afa2"}" stroke-width="${isSelected?3:1}"/><text text-anchor="middle" y="5" font-size="16" font-family="system-ui,sans-serif" font-weight="600" fill="${isTarget||isSelected||i===0?"white":"#294d45"}">${name}</text>${i===toyModel.removed?'<path d="M-17-17L17 17M17-17L-17 17" stroke="white" stroke-width="2"/>':''}`;
    if(["A","B","C"].includes(name)){
      group.setAttribute("role","button");group.setAttribute("tabindex","0");group.setAttribute("aria-label",`Select body ${name} for intervention`);group.style.cursor="pointer";
      const choose=()=>{$("toy-candidate").value=name;renderToy();};group.addEventListener("click",choose);group.addEventListener("keydown",event=>{if(event.key==="Enter"||event.key===" "){event.preventDefault();choose();}});
    }
    svg.append(group);
  });
  const particleLayer=document.createElementNS(SVG,"g");particleLayer.id="particles";svg.append(particleLayer);
}
function stopAnimation(){if(animation)cancelAnimationFrame(animation);animation=null;$("particles")?.replaceChildren();$("toy-stop").hidden=true;}
function renderToy(){
  stopAnimation();
  const options=toyOptions();toyHorizon=options.horizon;
  $("toy-horizon-value").textContent=options.horizon;$("toy-direct-value").textContent=options.directWeight;$("toy-outside-value").textContent=options.outside;$("toy-block-value").textContent=percent(options.blockFraction,0);
  $("toy-block-label").hidden=options.intervention!=="block";
  const baseline=RouteToy.reachability(RouteToy.graph({...options,intervention:"none"}),options.horizon);
  toyModel=RouteToy.graph(options);toyExact=RouteToy.reachability(toyModel,options.horizon);
  const loss=baseline>0?(baseline-toyExact)/baseline:null;
  metrics($("toy-metrics"),[[percent(baseline,2),"Exact baseline access"],[percent(toyExact,2),"Exact access after intervention"],[percent(loss,2),"Relative access loss"]]);
  const rule=options.rule==="budget"?`At A, ${options.outside} units of external weight count in the denominator.`:"External weight is excluded from row normalization.";
  $("toy-explanation").textContent=`${rule} ${options.intervention==="block"?`${percent(options.blockFraction,0)} of departures from ${options.candidate} terminate.`:`${options.candidate} and its incident edges are removed; surviving rows are renormalized under the selected output rule.`} ${options.horizon} graph transitions; source S; target${options.targets==="both"?"s T and U":" T"}. A negative relative loss means access increased.`;
  $("toy-sample-result").textContent="Sampled access can be compared with the exact intervention probability. The animation shows the first 40 paths; faint dots are unsuccessful routes.";
  drawNetwork(options);
}
function animatePaths(paths){
  if(matchMedia("(prefers-reduced-motion: reduce)").matches)return;
  stopAnimation();const layer=$("particles");$("toy-stop").hidden=false;
  const circles=paths.map(path=>{const circle=document.createElementNS(SVG,"circle");circle.setAttribute("r","4");circle.setAttribute("fill",path.success?"#d9a35a":"#607e77");circle.setAttribute("opacity",path.success?".9":".38");layer.append(circle);return circle;});
  const start=performance.now(),duration=320,maxSteps=Math.max(...paths.map(p=>p.nodes.length));
  const frame=now=>{
    const progress=(now-start)/duration;
    paths.forEach((path,i)=>{
      const p=Math.max(0,progress-(i%8)*.08),step=Math.floor(p),fraction=p-step;
      if(step>=path.nodes.length-1){circles[i].setAttribute("visibility","hidden");return;}
      const a=path.nodes[step],b=path.nodes[step+1];
      if(a<0||b<0){circles[i].setAttribute("visibility","hidden");return;}
      const [x,y]=positions[a],[xx,yy]=positions[b];circles[i].setAttribute("cx",x+(xx-x)*fraction);circles[i].setAttribute("cy",y+(yy-y)*fraction);circles[i].setAttribute("visibility","visible");
    });
    if(progress<maxSteps+1)animation=requestAnimationFrame(frame);else stopAnimation();
  };animation=requestAnimationFrame(frame);
}
$("toy-stop").addEventListener("click",stopAnimation);
document.querySelectorAll('.toy-controls input,.toy-controls select').forEach(input=>input.addEventListener("input",renderToy));
$("toy-reset").addEventListener("click",()=>{for(const [id,value] of Object.entries({rule:"budget",targets:"single",intervention:"block",candidate:"A",horizon:10,direct:3,outside:12,block:100,seed:20261212}))$("toy-"+id).value=value;renderToy();});
$("toy-sample").addEventListener("click",()=>{
  const raw=Number($("toy-seed").value),seed=Number.isFinite(raw)?Math.min(4294967295,Math.max(0,Math.floor(raw))):20261212;$("toy-seed").value=seed;
  const result=RouteToy.sample(toyModel,toyHorizon,10000,seed),estimate=result.successes/result.count;
  const z=1.95996398454,n=result.count,denominator=1+z*z/n,center=(estimate+z*z/(2*n))/denominator,half=z*Math.sqrt(estimate*(1-estimate)/n+z*z/(4*n*n))/denominator;
  $("toy-sample-result").textContent=`${format(result.successes)} of ${format(result.count)} paths reached a target: ${percent(estimate,2)} (95% Wilson interval ${percent(center-half,2)}–${percent(center+half,2)}). Exact: ${percent(toyExact,2)}. Seed: ${seed}. Animation: first 40 paths.`;
  animatePaths(result.paths);
});
renderToy();openTab(location.hash.slice(1)||"results",false);

async function initialize(){
  try{
    if(window.EXPLORER_DATA) DATA=window.EXPLORER_DATA;
    else{const response=await fetch("data.json");if(!response.ok)throw Error(`HTTP ${response.status}`);DATA=await response.json();}
    $("condition").innerHTML=DATA.conditions.map(c=>`<option value="${escapeHTML(c.id)}">${escapeHTML(c.label)}</option>`).join("");$("condition").disabled=false;
    const reference=DATA.conditions[0];
    $("compare-candidate").innerHTML=DATA.featured.map(body=>{const c=reference.candidates.find(r=>r.bodyId===body);return `<option value="${body}">${escapeHTML(c.cell_type)} · ${body}</option>`;}).join("");
    const control=DATA.wiring_control;
    $("control-detail").textContent=`${format(control.nonzero_direct_pairs)} direct pairs · ${format(control.direct_synapses)} synapses. Exact access: ${percent(control.one_step_success)} at one step, ${percent(control.horizon50_success)} at 50 steps.`;
    renderCondition();renderComparison();$("load-status").hidden=true;
  }catch(error){
    $("load-status").textContent="Results could not load. Use the offline download, or serve the site over HTTP. The live teaching model remains available.";$("load-status").className="notice";console.error(error);
  }
}
initialize();
