'use strict';
const $=id=>document.getElementById(id), D=JSON.parse($('series').textContent), arms=['opsd','sft','grpo'];
const colors=['#117c79','#cc7732','#476bb0','#855888'],cfg={responsive:true,displaylogo:false,displayModeBar:'hover'};
const fmt=x=>x==null?'—':Number(x.toPrecision(4)).toString(), panel={};
const ends=a=>fmt(a[0])+' → '+fmt(a.at(-1));
const selectors={layers:'checkpoint-selector',heat:'heat-selector'};
function line(name,x,y,i){return {name,x,y,type:'scatter',mode:'lines+markers',connectgaps:false,marker:{size:x.length>20?3:5},line:{width:2,color:colors[i]},hovertemplate:'%{x} · %{y:.4g}<extra>%{fullData.name}</extra>'}}
for(const [group,cards] of Object.entries({
 training:{kl:'OPSD：前向 KL',ce:'SFT：参考回答交叉熵',pg:'GRPO：策略损失',rewards:'GRPO：奖励与零方差组'},
 extraction:{extractionRate:'抽取成功率',conditional:'抽取成功后的正确率',overall:'总正确率'},
 distribution:{drift:'当前学生与 Base：全词表 KL',topk:'当前学生与 Base：Top-16 重叠',entropy:'固定回答上的学生熵',teacher:'OPSD：当前学生与特权教师'},
 geometry:{layers:'逐层比较',heat:'检查点 × decoder 层'},
 curvature:{angles:'Base 和三种最终模型的转角',delta:'逐层转角变化：Step 20 − Base'},
 behavior:{dm:'DeepMath · mean@12',aime:'AIME24 · mean@12',cut:'DeepMath · 截断率',fail:'DeepMath · 抽取失败率'}})){
 for(const [id,title] of Object.entries(cards)){
  const f=document.createElement('figure');f.className='figure';const h=document.createElement('h3'),p=document.createElement('div'),c=document.createElement('figcaption');
  h.textContent=title;p.className='plot';p.id=id;
  if(selectors[id]){
   const header=document.createElement('div');
   header.className='plot-heading';
   header.append(h,$(selectors[id]).content.cloneNode(true));
   f.append(header);
  }else f.append(h);
  f.append(p,c);$(group+'-plots').append(f);panel[id]={p,c,h};
 }}
for(const step of D.steps)$('checkpoint').add(new Option(step===0?'Base（第 0 步）':'第 '+step+' 步',step));
$('checkpoint').value=D.steps.at(-1);
function plot(id,lines,xTitle,yTitle,note,percent=false,yRange){
 const {p,c}=panel[id];c.textContent=note;
 return Plotly.react(p,lines,{margin:{l:64,r:16,t:16,b:80},showlegend:lines.length>1,legend:{orientation:'h',y:-.34,font:{size:10}},
 font:{family:'Inter,Noto Sans CJK SC,sans-serif',color:'#344e55',size:11},xaxis:{title:xTitle,gridcolor:'#e9efed'},
 yaxis:{title:yTitle,range:yRange,tickformat:percent?'.0%':undefined,gridcolor:'#e4ebe7'}},cfg)
}
function train(){
 const trace=(m,k,label,i=0)=>line(label,D.online[m].map(r=>r.step),D.online[m].map(r=>r[k]),i);
 const desc=(m,k)=>ends(D.online[m].map(r=>r[k]));
 return Promise.all([plot('kl',[trace('opsd','kl','OPSD')],'更新步','nats / token','首末步 '+desc('opsd','kl')+'。训练回答随策略和题目变化。'),
 plot('ce',[trace('sft','ce','SFT',1)],'更新步','nats / token','首末步 '+desc('sft','ce')+'。每道题只对一条已验证参考解进行监督。'),
 plot('pg',[trace('grpo','policy_loss','GRPO',2)],'更新步','策略损失','首末步 '+desc('grpo','policy_loss')+'。每个全批只更新一次，概率比使用同一份更新前策略。'),
 plot('rewards',[trace('grpo','reward','回答答对比例',2),trace('grpo','zero_variance_group_fraction','零方差题组比例',1)],'更新步','比例','零方差组中的回答全对或全错，该组的标准化优势为零。答对率以 64 条回答为分母，零方差组比例以 8 道题为分母。',true)])
}
const units={hidden_relative_l2_to_base:'相对 L2',hidden_cosine_distance_to_base:'余弦距离',hidden_nrmse_to_base:'隐藏状态 NRMSE',linear_cka_to_initial:'Linear CKA',rsa_rho_to_initial:'RSA 相关'};
function renderHeatmap(){
 const method=$('arm').value, split=$('split').value, metric=$('metric').value;
 const key='fixed_base_rollout/'+$('anchor').value+'/'+metric;
 const points=D.probe[method][split][key];
 const rows=D.steps.map(step=>points.filter(p=>p[0]===step).sort((a,b)=>a[1]-b[1]));
 const values=arms.flatMap(m=>D.probe[m][split][key].map(p=>p[2])).filter(Number.isFinite);
 const name=method.toUpperCase();
 panel.heat.h.textContent=name+' 分层热图';
 const trace={type:'heatmap',name,x:rows[0].map(p=>p[1]),y:D.steps.map(s=>'Step '+s),
  z:rows.map(row=>row.map(p=>p[2])),zauto:false,zmin:Math.min(...values),zmax:Math.max(...values),
  colorscale:'Viridis',colorbar:{thickness:12},hoverongaps:false,
  hovertemplate:name+' · %{y} · 第 %{x} 层<br>'+units[metric]+' %{z:.6g}<extra></extra>'};
 return plot('heat',[trace],'decoder 层','监测点',units[metric]+' · 当前题集和位置下，三种算法共用同一色标。');
}
function probes(){
 const split=$('split').value,a=$('anchor').value,key=$('metric').value;
 const label=split==='heldout_probe'?'50 道监测题':'4 道训练池探针';
 const records=(m,k,anchor='all')=>{const v=D.probe[m][split]['fixed_base_rollout/'+anchor+'/'+k];if(!v)throw Error([m,split,k,anchor].join('/'));return v};
 const time=(m,k,anchor='all',layer=null)=>records(m,k,anchor).filter(p=>p[1]===layer).sort((a,b)=>a[0]-b[0]);
 const depth=(m,k,s,anchor='all')=>records(m,k,anchor).filter(p=>p[0]===s).sort((a,b)=>a[1]-b[1]);
 const curves=(k,anchor='all',layer=null)=>arms.map((m,i)=>{const p=time(m,k,anchor,layer);return line(m.toUpperCase(),p.map(t=>t[0]),p.map(t=>t[2]),i)});
 const depthLines=(k,s,anchor='all')=>arms.map((m,i)=>{const p=depth(m,k,s,anchor);return line(m.toUpperCase(),p.map(t=>t[1]),p.map(t=>t[2]),i)});
 const values=lines=>lines.map(t=>t.name+' '+fmt(t.y.at(-1))).join('、');
 const step=Number($('checkpoint').value);
 const drift=curves('kl_to_initial_nats'),tk=curves('token_top16_overlap_to_initial'),ent=curves('student_entropy_nats');
 const lines=depthLines(key,step,a);
 const observed=arms.flatMap(m=>records(m,key,a).map(point=>point[2])).filter(Number.isFinite);
 const low=Math.min(...observed),high=Math.max(...observed);
 const margin=(high-low||1)*0.05;
 const sharedRange=observed.length?[low-margin,high+margin]:undefined;
 const teacher=['kl_teacher_student_nats','kl_student_teacher_nats'].map((k,i)=>{const p=time('opsd',k);return line(['教师 ‖ 学生','学生 ‖ 教师'][i],p.map(t=>t[0]),p.map(t=>t[2]),i)});
 const base=depth('opsd','curvature_deg',0),angles=depthLines('curvature_deg',20);
 const delta=angles.map((t,i)=>line(t.name,t.x,t.y.map((v,j)=>v==null||base[j][2]==null?null:v-base[j][2]),i));
 return Promise.all([plot('drift',drift,'更新步','KL(学生 ‖ Base)，nats',label+'的第 20 步为 '+values(drift)+'。相同前缀消除了各步生成不同文本造成的变化。'),
 plot('topk',tk,'更新步','交集数 / 16','末步 '+values(tk)+'。比较的是双方高概率候选 token 的重叠程度。',true),
 plot('entropy',ent,'更新步','熵（nats）','末步 '+values(ent)+'。不确定性变化需要与独立生成的正确率一起读。'),
 plot('teacher',teacher,'更新步','双向 KL（nats）','OPSD 教师到学生为 '+ends(teacher[0].y)+'。同一回答前缀、同一当前模型，两边的参考解字段内容不同。'),
 plot('layers',lines,'decoder 层',units[key],
  step===0?'三种方法共用同一初始模型，三条曲线重合。':label+' · 第 28 层：'+values(lines)+'。',
  false,sharedRange),
 renderHeatmap(),
 plot('angles',[line('Base',base.map(p=>p[1]),base.map(p=>p[2]),3),...angles],'decoder 层','平均转角（度）','各方法使用相同冻结回答。绝对角度包含 Base 已有的层间形状。'),
 plot('delta',delta,'decoder 层','相对 Base 的变化（度）','末层转角差为 '+values(delta)+'。近零的局部角度差与单点隐藏状态位移可以同时出现。')])
}
function answerExtraction(){
 const source=$('answer-source').value,rows=D.extraction.filter(r=>r.source===source).sort((a,b)=>a.step-b.step);
 const online=source==='online';
 const note=online?'第 i 步使用更新前模型（检查点 i−1）生成的 64 条回答；每步更换 8 道题。SFT 使用参考解监督，训练中没有学生采样回答。':
  source==='heldout_greedy'?'每个监测节点对同一组 50 道留出题各做一次贪心生成。':
  source==='train_probe'?'三种方法在同一组 4 道训练池探针上各做一次贪心生成，单题可使比例变化 25 个百分点。':
  '三种方法在相同题目与种子上独立采样，每题 12 次。横轴为已完成的训练更新数。';
 $('answer-source-note').textContent=note;
 const axis=online?'训练更新步（更新前采样）':'已完成更新数';
 function traces(field){
  return arms.filter(m=>rows.some(r=>r.method===m)).map(m=>{
   const series=rows.filter(r=>r.method===m);
   const trace=line(m.toUpperCase(),series.map(r=>r.step),series.map(r=>r[field]),arms.indexOf(m));
   trace.customdata=series.map(r=>[r.correct,r.extracted,r.samples]);
   trace.marker.symbol=['circle','square','diamond'][arms.indexOf(m)];
   trace.hovertemplate='第 %{x} 步 · %{fullData.name} · %{y:.2%}<br>答对 %{customdata[0]} / 抽取成功 %{customdata[1]} / 全部 %{customdata[2]}<extra></extra>';
   return trace;
  });
 }
 const table=$('answer-rows');table.replaceChildren();
 const pct=v=>v==null?'—':(100*v).toFixed(2)+'%';
 for(const r of rows){
  const row=table.insertRow();
  for(const value of [r.step,r.method.toUpperCase(),r.correct,r.extracted,r.samples,pct(r.extraction_rate),pct(r.correct_per_extracted),pct(r.overall_accuracy)])row.insertCell().textContent=value;
 }
 const metrics=[
  ['extractionRate','extraction_rate','抽取成功数 / 全部回答数'],
  ['conditional','correct_per_extracted','答对数 / 抽取成功数'],
  ['overall','overall_accuracy','答对数 / 全部回答数']
 ];
 const steps=[...new Set(rows.map(r=>r.step))];
 return Promise.all(metrics.map(([id,field,definition])=>{
  const {p,c}=panel[id];c.textContent=definition;
  return Plotly.react(p,traces(field),{
   margin:{l:50,r:14,t:10,b:78},font:{size:12},hovermode:'x unified',
   xaxis:{title:{text:axis},type:'linear',tickmode:'array',tickvals:online?[1,5,10,15,20]:steps},
   yaxis:{range:[0,1],tickformat:'.0%',dtick:.25},
   legend:{orientation:'h',y:-.38,font:{size:10}}
  },cfg);
 })).then(()=>{$('answer-preview').hidden=true;});
}
function behavior(){
 return Promise.all([['dm','heldout_probe','mean_at_12'],['aime','aime24','mean_at_12'],['cut','heldout_probe','truncated'],['fail','heldout_probe','extraction_failed']].map(([id,split,key])=>{
 const lines=arms.map((m,i)=>{const r=D.eval.filter(d=>d.method===m&&d.split===split).sort((x,y)=>x.step-y.step);return line(m.toUpperCase(),r.map(d=>d.step),r.map(d=>key==='mean_at_12'?d[key]:d[key]/d.samples),i)});
 return plot(id,lines,'更新步','回答比例','共享同协议的 Step 0。第 20 步为 '+lines.map(l=>l.name+' '+(l.y.at(-1)*100).toFixed(2)+'%').join('、')+'。',true)}))
}
const teacherQuestion=$('teacher-question');
for(const [i,example] of D.teachers.entries()){
 teacherQuestion.add(new Option('第 '+example.step+' 次更新 · '+example.id,i));
}
teacherQuestion.onchange=()=>{
 const block=$('training-teacher-prompt');
 block.textContent=D.teachers[teacherQuestion.value].text;
 block.scrollTop=0;
};
for(const id of ['split','anchor','metric','checkpoint'])$(id).onchange=()=>window.PROBE_RENDERED=probes();
$('answer-source').onchange=()=>window.ANSWER_RENDERED=answerExtraction();
$('arm').onchange=()=>window.PROBE_RENDERED=renderHeatmap();
$('explorer').addEventListener('toggle',function(){if(this.open&&!$('frame').firstChild){const f=document.createElement('iframe');f.title='完整研究指标';f.srcdoc=JSON.parse($('archive').textContent).replace('/*__SHARED_PLOTLY__*/',()=>$('bundle').textContent);$('frame').append(f)}});
const nav=[...document.querySelectorAll('.sidebar a')];function active(){const a=nav.filter(n=>$(n.hash.slice(1)).getBoundingClientRect().top<110).at(-1)||nav[0];for(const n of nav)n.classList.toggle('active',n===a)}active();addEventListener('scroll',active,{passive:true});
Promise.all([train(),answerExtraction(),probes(),behavior()]).then(()=>window.READING_READY=true);
