'use strict';
const D = JSON.parse(document.getElementById('series').textContent);
const $ = id => document.getElementById(id);
const palette = ['#117c79','#d17837','#486cb5','#ae536e','#75618e'];
const fixed = 'fixed_base_rollout', live = 'live_rollout';
const layerIds = Array.from({length:28}, (_,i)=>i+1);
const fmt = v => v == null ? '—' : Number(v.toPrecision(4)).toString();
const config = {responsive:true, displaylogo:false, displayModeBar:'hover',scrollZoom:false};
const panels = new Map();
function figure(group,id,title) {
    const card = document.createElement('figure');
    card.className='figure';
    const h=document.createElement('h3'),plot=document.createElement('div'),note=document.createElement('figcaption');
    h.textContent=title;plot.className='plot';plot.id=id;
    card.append(h,plot,note);$(group+'-plots').append(card);panels.set(id,{plot,note});
}
for (const [group,cards] of Object.entries({
    online:[['loss','在线全词表前向 KL'],['overlap','在线 Top-16 重叠率'],['ent','学生与教师的全词表熵'],['ota','在线重叠 token 优势（OTA）']],
    fixed:[['drift','当前学生与 Base：分布漂移'],['f-overlap','同一前缀上的 Top-16 候选重叠'],['teacher-kl','当前学生与当前教师：双向 KL'],['teacher-ent','固定回答上的全词表熵']],
    geometry:[['layers','五个 checkpoint 的逐层曲线'],['heat','Checkpoint × decoder 层'],['relations','最后一层的题间结构'],['anchors','第 20 步各位置的相对 L2']],
    curve:[['angles','同一回答上的逐层平均转角'],['delta-angles','各层平均转角相对 Base 的变化']],
    behavior:[['accuracy','两个基准的 mean@12'],['quality','DeepMath 回答的抽取失败与截断']]
})) for (const [id,title] of cards) figure(group,id,title);

function line(name,x,y,color=0) {
    return {name,x,y,mode:'lines+markers',type:'scatter',line:{color:palette[color],width:2},
        marker:{size:x.length>20?3:6},connectgaps:false,
        hovertemplate:'%{x} · %{y:.4g}<extra>%{fullData.name}</extra>'};
}
function paint(id, traces, xlabel, ylabel, caption, axes={}) {
    const p=panels.get(id);p.note.textContent=caption;
    const layout={margin:{l:64,r:15,t:16,b:82},paper_bgcolor:'#fff',plot_bgcolor:'#fff',
        font:{family:'Inter, Noto Sans CJK SC, sans-serif',color:'#344e55',size:11},hovermode:'closest',
        legend:{orientation:'h',x:0,y:-0.33,font:{size:10}},showlegend:traces.length>1,
        xaxis:{title:{text:xlabel},gridcolor:'#edf1ee',...axes.x},yaxis:{title:{text:ylabel},gridcolor:'#e5ebe7',...axes.y}};
    return Plotly.react(p.plot,traces,layout,config);
}
const stepAxes={x:{tickmode:'array',tickvals:D.steps}};
function renderOnline() {
    const x=D.online.map(r=>r.step);
    const tr=(key,label,c=0)=>line(label,x,D.online.map(r=>r[key]),c);
    return Promise.all([
        paint('loss',[tr('kl','KL(T ‖ S)')],'参数更新步','nats / 回答 token','前向 KL 从第 1 步的 0.02617 降至第 20 步的 0.00657。每步的题目和回答不同，留出题上的对齐程度见下一节。'),
        paint('overlap',[tr('opd/overlap_ratio','Top-16 重叠率')],'参数更新步','交集数 / 16','从 92.42% 升至 95.79%。两种条件给出的高概率候选更相近，训练损失仍覆盖完整词表。',{y:{tickformat:'.0%'}}),
        paint('ent',[tr('opd/student_entropy','学生'),tr('opd/teacher_entropy','教师',1)],'参数更新步','熵（nats）','首步学生和教师的熵分别为 1.377、1.388，末步为 2.071、2.068。熵上升和师生分布接近可以同时发生。'),
        paint('ota',[tr('opd/overlap_token_advantage','OTA')],'参数更新步','nats','从 −0.00164 移至 −0.00039。该量只汇总前 16 候选交集非空的位置，绝对值很小。')
    ]);
}
const metrics={hidden_relative_l2_to_base:'相对 L2',hidden_cosine_distance_to_base:'余弦距离',hidden_nrmse_to_base:'隐藏状态 NRMSE',linear_cka_to_initial:'Linear CKA',rsa_rho_to_initial:'RSA 相关'};
const anchors={prompt_last:'提示末位',response_32:'回答第 32 位',response_128:'回答第 128 位'};
function renderProbe(){
    const split=$('probe').value, anchor=$('anchor').value, metric=$('metric').value;
    const cohort=split==='heldout_probe'?'50 道监测题':'4 道训练池探针';
    const dataset=D.probe[split];
    function records(key,at='all',pool=fixed) {
        const k=[pool,at,key].join('/');
        if(!dataset[k]) throw Error('缺少实测序列 '+k);
        return dataset[k];
    }
    const timeline=(key,at='all',layer=null,pool=fixed)=>records(key,at,pool).filter(p=>p[1]===layer).sort((a,b)=>a[0]-b[0]);
    const vals=points=>points.map(p=>p[2]);
    const trend=(points,label,c=0)=>line(label,points.map(p=>p[0]),vals(points),c);
    const ends=pts=>fmt(pts[0][2])+' → '+fmt(pts.at(-1)[2]);
    const byLayer=(key,st,at='all')=>records(key,at).filter(p=>p[0]===st).sort((a,b)=>a[1]-b[1]);
    const kl=timeline('kl_to_initial_nats'),lk=timeline('kl_to_initial_nats','all',null,live);
    const bOverlap=timeline('token_top16_overlap_to_initial'),tOverlap=timeline('token_top16_overlap');
    const ts=timeline('kl_teacher_student_nats'),st=timeline('kl_student_teacher_nats');
    const student=timeline('student_entropy_nats'),teacher=timeline('teacher_entropy_nats'),initial=timeline('initial_student_entropy_nats');
    const final=timeline(metric,anchor,28),cka=timeline('linear_cka_to_initial',anchor,28),rsa=timeline('rsa_rho_to_initial',anchor,28);
    const shape=D.steps.map(s=>byLayer(metric,s,anchor));
    const ab=byLayer('curvature_deg',0),ae=byLayer('curvature_deg',20);
    const difference=ae.map((p,i)=>p[2]==null||ab[i][2]==null?null:p[2]-ab[i][2]);
    const idx=difference.reduce((best,v,i)=>Math.abs(v)>Math.abs(difference[best])?i:best,0);
    const context=cohort+'，'+anchors[anchor]+'。';
    const comparable=split==='train_probe'?'训练池探针仅 4 道，关系结构统计对单题更敏感。':'';
    const rows=[['Top-16 重叠（与 Base）',bOverlap],['Top-16 重叠（与教师）',tOverlap],
        ['OTA（与 Base）',timeline('overlap_token_advantage_to_initial_nats')],['OTA（与教师）',timeline('overlap_token_advantage_nats')],
        ['无参考解学生熵',student],['特权教师熵',teacher],['师生绝对熵差',timeline('entropy_gap_abs_nats')],
        ['固定前缀有效 token',kl.map(p=>[p[0],null,p[3]])]];
    $('dist-table').innerHTML='<table><thead><tr><th>'+cohort+'</th>'+D.steps.map(n=>'<th>Step '+n+'</th>').join('')+'</tr></thead><tbody>'+rows.map(([label,pts])=>'<tr><th>'+label+'</th>'+pts.map(p=>'<td>'+fmt(p[2])+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
    return Promise.all([
        paint('drift',[trend(kl,'固定 Base 前缀'),trend(lk,'当步 greedy 前缀',1)],'更新步','KL(学生 ‖ Base)，nats',cohort+'在固定前缀上的 KL 为 '+ends(kl)+'。另一条曲线在当步生成的完整回答上复算，随步数同时改变参数和文本。',stepAxes),
        paint('f-overlap',[trend(bOverlap,'学生与 Base'),trend(tOverlap,'学生与教师',1)],'更新步','交集数 / 16','相对 Base 的重叠率为 '+ends(bOverlap)+'，相对同轮教师为 '+ends(tOverlap)+'。两条曲线回答不同的比较问题。',{...stepAxes,y:{tickformat:'.0%'}}),
        paint('teacher-kl',[trend(ts,'教师 ‖ 学生'),trend(st,'学生 ‖ 教师',1)],'更新步','全词表 KL（nats）','与训练目标同方向的 KL 为 '+ends(ts)+'。每个 checkpoint 内，两个分支共享权重和回答，只有教师收到参考解。',stepAxes),
        paint('teacher-ent',[trend(student,'当前学生'),trend(teacher,'特权教师',1),trend(initial,'初始 Base',2)],'更新步','熵（nats）','学生熵为 '+ends(student)+'，教师熵为 '+ends(teacher)+'。复用固定回答时，初始 Base 的曲线保持水平。',stepAxes),
        paint('layers',shape.map((ps,i)=>line('Step '+D.steps[i],layerIds,vals(ps),i)),'Decoder 层',metrics[metric],context+'第 28 层从 '+ends(final)+'；第 20 步该位置有效题数为 '+final.at(-1)[3]+'。'),
        paint('heat',[{type:'heatmap',x:layerIds,y:D.steps.map(s=>'Step '+s),z:shape.map(vals),colorscale:'Viridis',colorbar:{thickness:12},hovertemplate:'层 %{x} · %{y} · %{z:.4g}<extra></extra>'}],'Decoder 层','检查点',context+'颜色表示所选指标的实测值，色标随指标与题集调整。',{y:{type:'category'}}),
        paint('relations',[trend(cka,'Linear CKA'),trend(rsa,'RSA 相关',1)],'更新步','结构相似度',context+'第 28 层 CKA 为 '+ends(cka)+'，RSA 为 '+ends(rsa)+'。它们比较题间结构，与单个向量的位移回答不同问题。'+comparable,stepAxes),
        paint('anchors',Object.entries(anchors).map(([key,label],i)=>line(label,layerIds,vals(byLayer('hidden_relative_l2_to_base',20,key)),i)),'Decoder 层','相对 L2',cohort+'在第 20 步的逐层位移。回答未达到第 32 或 128 个 token 时，在相应位置排除。'),
        paint('angles',[line('Base',layerIds,vals(ab)),line('Step 20',layerIds,vals(ae),1)],'Decoder 层','平均转角（度）',cohort+'最后一层的转角为 '+fmt(ab.at(-1)[2])+'° → '+fmt(ae.at(-1)[2])+'°。两条线重合处，可查看相邻的差值图。'),
        paint('delta-angles',[line('Step 20 − Base',layerIds,difference)],'Decoder 层','转角变化（度）','最大绝对差出现在第 '+layerIds[idx]+' 层，该层有符号差为 '+fmt(difference[idx])+'°。局部转角与提示末位隐藏向量位移是两种测量。')
    ]);
}
function renderBehavior(){
    const groups=['heldout_probe','aime24'].map(k=>D.eval.filter(r=>r.split===k));
    const dm=groups[0];
    return Promise.all([
        paint('accuracy',groups.map((g,i)=>line(i?'AIME24':'DeepMath',g.map(r=>r.step),g.map(r=>r.mean_at_12),i)),'参数更新步','mean@12','DeepMath 第 5 和 10 步分别为 40.67%、40.17%，到第 20 步降为 19%。AIME24 第 10 步答对 18/360 次，最终为 9/360 次。',{x:{tickvals:[0,5,10,20]},y:{tickformat:'.0%',rangemode:'tozero'}}),
        paint('quality',['extraction_failed','truncated'].map((k,i)=>line(i?'达到长度上限':'抽取失败',dm.map(r=>r.step),dm.map(r=>r[k]/r.samples),i)),'参数更新步','占全部回答的比例','每步分母均为 600。最终抽取失败 290 条，158 条达到 16,384 token 上限，其中 140 条同时属于两类。',{x:{tickvals:[0,5,10,20]},y:{tickformat:'.0%',rangemode:'tozero'}})
    ]);
}
for(const id of ['probe','anchor','metric']) $(id).addEventListener('change',()=>{window.probeRendered=renderProbe()});
$('print').onclick=()=>window.print();
$('explorer').addEventListener('toggle',function(){
    const host=$('frame-container');
    if(this.open && !host.firstChild){
        const frame=document.createElement('iframe');frame.title='完整指标与 RSM 图库';
        frame.srcdoc=JSON.parse($('archive').textContent).replace('/*__SHARED_PLOTLY__*/',()=>$('plotly-bundle').textContent);
        host.appendChild(frame);
    }
});
const nav=[...document.querySelectorAll('.sidebar nav a')];
function updateNav(){
    const visible=nav.filter(a=>document.getElementById(a.hash.slice(1)).getBoundingClientRect().top<=120);
    const current=visible.at(-1)||nav[0];for(const link of nav)link.classList.toggle('active',link===current);
}
addEventListener('scroll',updateNav,{passive:true});updateNav();
Promise.all([renderOnline(),renderProbe(),renderBehavior()]).then(()=>{window.READING_READY=true});
