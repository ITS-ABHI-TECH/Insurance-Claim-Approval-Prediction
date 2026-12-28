/* Theme control shared by every page */
(function(){
 const root=document.documentElement;
 let saved;try{saved=localStorage.getItem('atlas-theme')}catch{}
 const nav=document.querySelector('header nav');if(!nav)return;
 const button=document.getElementById('theme-toggle')||document.createElement('button');button.type='button';button.id='theme-toggle';if(!button.parentNode)nav.append(button);
 function apply(dark){
 root.dataset.theme=dark?'dark':'light';
 button.textContent=dark?'☀ Light mode':'☾ Dark mode';
 button.setAttribute('aria-pressed',String(dark));
 const ink=dark?'#e2f3e9':'#28485a',grid=dark?'#365247':'#e0e8e3';
 document.querySelectorAll('.js-plotly-plot').forEach(p=>Plotly.relayout(p,{'paper_bgcolor':'transparent','plot_bgcolor':'transparent','font.color':ink,'xaxis.gridcolor':grid,'yaxis.gridcolor':grid,'xaxis.zerolinecolor':grid,'yaxis.zerolinecolor':grid}));
 }
 apply(saved==='dark'||(!saved&&matchMedia('(prefers-color-scheme: dark)').matches));
 window.addEventListener('load',()=>apply(root.dataset.theme==='dark'));
 button.onclick=()=>{const dark=root.dataset.theme!=='dark';try{localStorage.setItem('atlas-theme',dark?'dark':'light')}catch{}apply(dark)};
 if(document.getElementById('choose'))document.getElementById('choose').addEventListener('change',()=>apply(root.dataset.theme==='dark'));
})();

const el=id=>document.getElementById(id), names=Object.keys(D.rows), teal='#008a80'
function draw(id,traces,extra={}){
 if(el(id))Plotly.react(el(id),traces,{margin:{l:43,t:14,r:18,b:56},colorway:[teal,'#163d62','#db883c','#6c63ae','#9c4772','#558248','#4784ae','#775032'],font:{color:'#28485a'},legend:{orientation:'h'},xaxis:{automargin:true},...extra},{responsive:true,displayModeBar:false})
}
for(const [id,[x,y,n]] of Object.entries(D.groups))
 draw(id,[{type:'bar',x,y,customdata:n,hovertemplate:'%{x}<br>%{y}% · n=%{customdata}<extra></extra>'}],{yaxis:{ticksuffix:'%'},xaxis:{automargin:true,type:'category'}})
if(el('mix'))el('mix').classList.add('donut')
draw('mix',[{type:'pie',values:[D.n-D.positive,D.positive],labels:D.target==='approval'?['Rejected','Approved']:['Zero','Positive'],marker:{colors:['#f3ac61','#008a80']},sort:false,hole:.72,textinfo:'none'}],{annotations:[{text:'<b>'+(100*D.positive/D.n).toFixed(2)+'%</b>',showarrow:false,x:.5,y:.5,font:{size:24}}],margin:{t:10,b:10,l:10,r:10}})
draw('corr',[{type:'heatmap',x:D.cols,y:D.cols,z:D.corr,zmin:-1,zmax:1,colorscale:[[0,'#c27536'],[.5,'#eef4f6'],[1,teal]],showscale:false,hovertemplate:'%{z:.4f}<extra></extra>'}],{yaxis:{automargin:true}})
const keys=Object.keys(D.importance).sort((a,b)=>D.importance[a]-D.importance[b])
draw('imp',[{type:'bar',orientation:'h',y:keys,x:keys.map(k=>D.importance[k]),error_x:{array:keys.map(k=>D.spread[k])}}],{yaxis:{automargin:true}})
draw('bars',['Accuracy','Precision','Recall','F1'].map(name=>({type:'bar',name,x:names,y:names.map(n=>D.rows[n][name])})))
const line={x:[0,1],y:[0,1],mode:'lines',line:{dash:'dot',color:'gray'},showlegend:false}
draw('roc',[line,...names.map(name=>({name,x:D.rows[name].roc[0],y:D.rows[name].roc[1],mode:'lines'}))])
const [x,y]=D.calibration,m=Math.max(...x,...y)
draw('cal',[{x,y,mode:'markers+lines',showlegend:false},{...line,x:[0,m],y:[0,m]}])
if(el('choose')){
 const update=()=>draw('matrix',[{type:'heatmap',x:['Predict 0','Predict 1'],y:['Actual 0','Actual 1'],z:D.rows[el('choose').value].matrix,texttemplate:'%{z}',colorscale:[[0,'#e6f4f4'],[1,teal]],showscale:false}],{yaxis:{autorange:'reversed',automargin:true}})
 el('choose').onchange=update;update()
}
const form=document.querySelector('form'),out=el('output')
if(form){
 el('sample').onclick=()=>{for(const k in D.sample)form.elements[k].value=D.sample[k];out.textContent='Training profile loaded.'}
 form.onreset=form.oninput=()=>out.textContent='Submit to calculate a new score.'
 form.onsubmit=async e=>{
 e.preventDefault()
 let row=Object.fromEntries(new FormData(form))
 for(const k in D.limits)row[k]=Number(row[k])
 try{
 let r
 if(!window.browserScoring){
 const res=await fetch(D.target==='approval'?'/api/approval':'/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(row)})
 r=await res.json();if(!res.ok){out.textContent=r.error;return}
 }else{
 const spec=await (window.forestPromise??=fetch((D.target==='approval'?'./':'../')+D.target+'.json').then(res=>res.json()))
 const score=estimate(spec,row),cut=D.rows[D.best].cut
 r={target:D.target,score,cut,flag:Number(score>=cut),differences:{}}
 for(const [k,v] of Object.entries(D.reference))r.differences[k]=score-estimate(spec,{...row,[k]:v})
 }
 out.innerHTML='<big>'+(r.target==='approval'?(r.flag?'Class · Approved':'Class · Rejected'):'Predicted flag '+r.flag)+'</big><meter min="0" max="1" value="'+r.score+'"></meter><p>Model score '+(100*r.score).toFixed(2)+'% · cutoff '+(100*r.cut).toFixed(2)+'%</p><h2>Score differences</h2>'
 for(const [k,v] of Object.entries(r.differences).sort((a,b)=>Math.abs(b[1])-Math.abs(a[1]))){
 let p=document.createElement('div');p.textContent=k.replaceAll('_',' ')+' vs '+(typeof D.reference[k]==='number'?D.reference[k].toLocaleString('en-US',{maximumFractionDigits:3}):D.reference[k])+'  ·  '+(100*v).toFixed(2)+' pp';out.append(p)}
 out.append('Each comparison replaces one field with its training median or most frequent code. Effects need not add up.')
 }catch{out.textContent='Unable to score. Check the local server.'}
 }
}

