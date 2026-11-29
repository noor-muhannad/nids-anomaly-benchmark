"""
results/results.csv + results/catalog.json -> results/dashboard.html (one offline file).
"""
import json

import numpy as np
import pandas as pd

import config

TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>NIDS Anomaly Detection Benchmark — part 2</title>
<style>
.viz-root{color-scheme:light;--s0:#f6f6f4;--s1:#fff;--bd:#e3e3df;--grid:#ececea;--t1:#191919;--t2:#666;--t3:#8a8a86;
 --acc:#257de0;--muted:#c3c3bd;--hl:#f47230;--good:#0aac23;--bad:#dc3c3d;--q1:#cce3fd;--q2:#9dc8f7;--q3:#6aabf1;--q4:#338ced;--q5:#2370cd;--q6:#1757ac;--q7:#0e3d7e}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;--s0:#111;--s1:#191919;--bd:#2e2e2e;--grid:#262626;--t1:#efefef;--t2:#9c9c9c;--t3:#777;--acc:#338ced;--muted:#4a4a47;--q1:#0e3d7e;--q2:#1757ac;--q3:#2370cd;--q4:#338ced;--q5:#6aabf1;--q6:#9dc8f7;--q7:#cce3fd}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--s0:#111;--s1:#191919;--bd:#2e2e2e;--grid:#262626;--t1:#efefef;--t2:#9c9c9c;--t3:#777;--acc:#338ced;--muted:#4a4a47;--q1:#0e3d7e;--q2:#1757ac;--q3:#2370cd;--q4:#338ced;--q5:#6aabf1;--q6:#9dc8f7;--q7:#cce3fd}
*{box-sizing:border-box}body{margin:0;font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Inter,Roboto,sans-serif}
.viz-root{background:var(--s0);color:var(--t1);min-height:100vh;padding:28px 32px 60px}.wrap{max-width:1240px;margin:0 auto}
header{display:flex;justify-content:space-between;align-items:flex-end;gap:16px;flex-wrap:wrap;margin-bottom:14px}
h1{font-size:24px;margin:0 0 4px}.sub{color:var(--t2);font-size:13px}
.filters{display:flex;gap:12px;flex-wrap:wrap;align-items:center;margin:12px 0 18px;padding:10px 12px;background:var(--s1);border:1px solid var(--bd);border-radius:10px}
.filters label{font-size:12px;color:var(--t2);display:flex;gap:6px;align-items:center}
select,button{font:inherit;font-size:13px;padding:5px 8px;border-radius:6px;border:1px solid var(--bd);background:var(--s1);color:var(--t1);cursor:pointer}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin-bottom:18px}
.tile{background:var(--s1);border:1px solid var(--bd);border-radius:10px;padding:14px 16px}.tile .v{font-size:26px;font-weight:650;font-variant-numeric:tabular-nums}.tile .l{font-size:12px;color:var(--t2)}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:16px}@media(max-width:980px){.grid2{grid-template-columns:1fr}}
.card{background:var(--s1);border:1px solid var(--bd);border-radius:12px;padding:18px 18px 14px;margin-bottom:16px;min-width:0}
.card h2{font-size:15px;margin:0 0 2px}.note{font-size:12px;color:var(--t2);margin-bottom:12px}
svg text{fill:var(--t2);font-size:11px}svg .lbl{fill:var(--t1);font-size:11.5px}
.gl{stroke:var(--grid)}.ax{stroke:var(--bd)}.bar{fill:var(--muted)}.bar.lead{fill:var(--acc)}.bar:hover,.dot:hover{fill:var(--hl)}
.dot{fill:var(--acc);stroke:var(--s1);stroke-width:2}
#tip{position:fixed;pointer-events:none;background:var(--s1);color:var(--t1);border:1px solid var(--bd);box-shadow:0 4px 18px rgba(0,0,0,.14);border-radius:8px;padding:8px 10px;font-size:12px;max-width:320px;display:none;z-index:9}
table{width:100%;border-collapse:collapse;font-size:12.5px}th,td{padding:6px 8px;border-bottom:1px solid var(--grid);text-align:left;white-space:nowrap}
th{color:var(--t2);font-weight:600;cursor:pointer;position:sticky;top:0;background:var(--s1)}td.num{text-align:right;font-variant-numeric:tabular-nums}
.scroll{max-height:560px;overflow:auto}.why{white-space:normal;color:var(--t2)}.empty{color:var(--t3);padding:18px 0}
</style></head><body><div class="viz-root"><div class="wrap">
<header><div><h1>NIDS Anomaly Detection Benchmark</h1>
<div class="sub">Part 2 of the Benchmark List · CIC-IDS2017 Friday PCAP → CICFlowMeter &amp; Zeek · trained on benign flows only · generated __DATE__</div></div>
<button id="theme">Toggle theme</button></header>
<div class="filters"><label>Feature source <select id="fSrc"></select></label><span class="sub" id="proto"></span></div>
<div class="tiles" id="tiles"></div>
<div class="card"><h2 id="rankT">F1 ranking</h2><div class="note">Threshold = 95th percentile of benign validation scores (target FPR ≈ 5%). Bar label = F1 · FPR · FNR.</div><div id="rank"></div></div>
<div class="grid2">
 <div class="card"><h2>False alarms vs. missed attacks</h2><div class="note">One dot per model; bottom-left is best. Dashed line = target FPR.</div><div id="scatter"></div></div>
 <div class="card"><h2>CICFlowMeter vs. Zeek</h2><div class="note">F1 of the same model on both feature sources.</div><div id="cmp"></div></div>
</div>
<div class="card"><h2>Detection rate per attack type</h2><div class="note">1 − FNR per attack type (darker = more attacks caught).</div><div class="scroll" id="heat"></div></div>
<div class="card"><h2>All results</h2><div class="note">Click a header to sort.</div><div class="scroll" id="table"></div></div>
<div class="grid2">
 <div class="card"><h2>Data</h2><div class="note">Flows per time window and label after CICFlowMeter / Zeek.</div><div id="data"></div></div>
 <div class="card"><h2>Models not run</h2><div class="note" id="nrNote"></div><div class="scroll" id="notrun"></div></div>
</div></div><div id="tip"></div></div>
<script>
const ROWS=__ROWS__, CAT=__CAT__;
const $=s=>document.querySelector(s), tip=$('#tip');
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const f3=v=>(v==null||!isFinite(v))?'—':(+v).toFixed(3);
function show(e,h){tip.innerHTML=h;tip.style.display='block';const r=tip.getBoundingClientRect();let x=e.clientX+14,y=e.clientY+14;if(x+r.width>innerWidth-8)x=e.clientX-r.width-14;if(y+r.height>innerHeight-8)y=e.clientY-r.height-14;tip.style.left=x+'px';tip.style.top=y+'px'}
const hide=()=>tip.style.display='none';
$('#theme').onclick=()=>{const d=document.documentElement;const dk=d.dataset.theme?d.dataset.theme==='dark':matchMedia('(prefers-color-scheme: dark)').matches;d.dataset.theme=dk?'light':'dark'};
const SRC={cicflowmeter:'CICFlowMeter',zeek:'Zeek'};
$('#fSrc').innerHTML=Object.entries(SRC).map(([k,v])=>`<option value="${k}">${v}</option>`).join('');
const C=CAT.config; $('#proto').textContent=`train ${C.N_TRAIN_BENIGN.toLocaleString()} benign · threshold on ${C.N_VAL_BENIGN.toLocaleString()} benign · test ${C.N_TEST_BENIGN.toLocaleString()} benign + ${C.N_TEST_ATTACK.toLocaleString()} attacks`;
function render(){
 const src=$('#fSrc').value, rows=ROWS.filter(r=>r.source===src), ok=rows.filter(r=>r.status==='ok').sort((a,b)=>b.F1-a.F1);
 const st=s=>CAT.models.filter(m=>m.status===s).length;
 const best=ok[0];
 $('#tiles').innerHTML=[[CAT.models.length,'models in the list'],[st('run')+st('custom'),'run'],[st('duplicate'),'duplicates'],[st('na'),'not applicable'],[st('nolib'),'no library'],[ok.length+' / '+rows.length,'completed ('+SRC[src]+')'],[best?f3(best.F1):'—','best F1'+(best?' · '+best.model:'')]]
  .map(([v,l])=>`<div class="tile"><div class="v">${esc(v)}</div><div class="l">${esc(l)}</div></div>`).join('');
 $('#rankT').textContent=`F1 ranking — ${SRC[src]}`;
 bars($('#rank'),ok);scatter($('#scatter'),ok);cmp($('#cmp'));heat(ok);table(rows);
}
function bars(el,items){
 if(!items.length){el.innerHTML='<div class="empty">No completed runs.</div>';return}
 const W=el.clientWidth||900,rh=20,L=300,R=200,T=18,H=T+items.length*rh+6,x=v=>L+Math.max(0,v)*(W-L-R);
 let s=`<svg width="${W}" height="${H}">`;
 for(let i=0;i<=5;i++){const v=i/5;s+=`<line class="gl" x1="${x(v)}" x2="${x(v)}" y1="${T-4}" y2="${H-4}"/><text x="${x(v)}" y="${T-7}" text-anchor="middle">${v.toFixed(1)}</text>`}
 items.forEach((d,i)=>{const y=T+i*rh;s+=`<g data-i="${i}"><rect x="0" y="${y}" width="${W}" height="${rh}" fill="transparent"/><text class="lbl" x="${L-10}" y="${y+14}" text-anchor="end">${esc(d.model)}${d.note?' *':''}</text><rect class="bar ${i===0?'lead':''}" x="${L}" y="${y+5}" width="${Math.max(1.5,x(d.F1)-L)}" height="${rh-10}" rx="3"/><text x="${x(d.F1)+6}" y="${y+14}">${f3(d.F1)} · FPR ${f3(d.FPR)} · FNR ${f3(d.FNR)}</text></g>`});
 el.innerHTML=s+'</svg>';
 el.querySelectorAll('g[data-i]').forEach(g=>{const d=items[+g.dataset.i];g.onmousemove=e=>show(e,`<b>${esc(d.model)}</b><br>${esc(d.family)}<br>F1 ${f3(d.F1)} · precision ${f3(d.precision)} · recall ${f3(d.recall)}<br>FPR ${f3(d.FPR)} · FNR ${f3(d.FNR)}<br>fit ${(+d.fit_sec).toFixed(2)} s · score ${(+d.score_sec).toFixed(2)} s${d.note?'<br>* '+esc(d.note):''}`);g.onmouseleave=hide})
}
function scatter(el,items){
 const W=el.clientWidth||560,H=340,pl=46,pr=14,pt=10,pb=36;if(!items.length){el.innerHTML='';return}
 const mx=Math.max(0.2,...items.map(d=>d.FPR))*1.05,X=v=>pl+v/mx*(W-pl-pr),Y=v=>pt+v*(H-pt-pb);
 let s=`<svg width="${W}" height="${H}">`;
 for(let i=0;i<=4;i++){const v=mx*i/4;s+=`<line class="gl" x1="${X(v)}" x2="${X(v)}" y1="${pt}" y2="${H-pb}"/><text x="${X(v)}" y="${H-pb+15}" text-anchor="middle">${v.toFixed(2)}</text>`;const u=i/4;s+=`<line class="gl" x1="${pl}" x2="${W-pr}" y1="${Y(u)}" y2="${Y(u)}"/><text x="${pl-6}" y="${Y(u)+4}" text-anchor="end">${u.toFixed(2)}</text>`}
 const tf=(100-C.THRESHOLD_PERCENTILE)/100;s+=`<line x1="${X(tf)}" x2="${X(tf)}" y1="${pt}" y2="${H-pb}" stroke="var(--t3)" stroke-dasharray="4 4"/>`;
 s+=`<text x="${(W+pl)/2}" y="${H-4}" text-anchor="middle">FPR (false alarms) →</text><text x="12" y="${(H)/2}" transform="rotate(-90 12 ${H/2})" text-anchor="middle">FNR (missed) ↓</text>`;
 items.forEach((d,i)=>s+=`<circle class="dot" data-i="${i}" cx="${X(d.FPR)}" cy="${Y(d.FNR)}" r="5"/>`);
 el.innerHTML=s+'</svg>';el.querySelectorAll('circle').forEach(c=>{const d=items[+c.dataset.i];c.onmousemove=e=>show(e,`<b>${esc(d.model)}</b><br>FPR ${f3(d.FPR)} · FNR ${f3(d.FNR)} · F1 ${f3(d.F1)}`);c.onmouseleave=hide})
}
function cmp(el){
 const by={};ROWS.filter(r=>r.status==='ok').forEach(r=>{(by[r.model]??={})[r.source]=r.F1});
 const items=Object.entries(by).filter(([m,v])=>v.cicflowmeter!=null&&v.zeek!=null).map(([m,v])=>({m,a:v.cicflowmeter,b:v.zeek}));
 const W=el.clientWidth||560,H=340,p=46;if(!items.length){el.innerHTML='<div class="empty">Needs both sources.</div>';return}
 const X=v=>p+v*(W-p-14),Y=v=>H-36-v*(H-46);let s=`<svg width="${W}" height="${H}">`;
 for(let i=0;i<=5;i++){const v=i/5;s+=`<line class="gl" x1="${X(v)}" x2="${X(v)}" y1="10" y2="${H-36}"/><text x="${X(v)}" y="${H-21}" text-anchor="middle">${v.toFixed(1)}</text><line class="gl" x1="${p}" x2="${W-14}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${p-6}" y="${Y(v)+4}" text-anchor="end">${v.toFixed(1)}</text>`}
 s+=`<line x1="${X(0)}" y1="${Y(0)}" x2="${X(1)}" y2="${Y(1)}" stroke="var(--t3)" stroke-dasharray="4 4"/><text x="${(W+p)/2}" y="${H-4}" text-anchor="middle">F1 on CICFlowMeter →</text><text x="12" y="${H/2}" transform="rotate(-90 12 ${H/2})" text-anchor="middle">F1 on Zeek →</text>`;
 items.forEach((d,i)=>s+=`<circle class="dot" data-i="${i}" cx="${X(d.a)}" cy="${Y(d.b)}" r="5"/>`);
 el.innerHTML=s+'</svg>';el.querySelectorAll('circle').forEach(c=>{const d=items[+c.dataset.i];c.onmousemove=e=>show(e,`<b>${esc(d.m)}</b><br>CICFlowMeter F1 ${f3(d.a)}<br>Zeek F1 ${f3(d.b)}`);c.onmouseleave=hide})
}
function heat(items){
 const T=['Bot','PortScan','DDoS'],q=['--q1','--q2','--q3','--q4','--q5','--q6','--q7'];
 const col=v=>v==null||!isFinite(v)?'transparent':`var(${q[Math.min(6,Math.floor(v*7))]})`;
 let h='<table><thead><tr><th>Model</th>'+T.map(t=>`<th style="text-align:center">${t}</th>`).join('')+'</tr></thead><tbody>';
 items.forEach(r=>{h+=`<tr><td>${esc(r.model)}</td>`+T.map(t=>{const f=r['FNR_'+t];const v=f==null||!isFinite(f)?null:1-f;return `<td class="num" style="text-align:center;background:${col(v)};color:${v!=null&&v>0.57?'#fff':'var(--t1)'};border:2px solid var(--s1)">${v==null?'—':v.toFixed(2)}</td>`}).join('')+'</tr>'});
 $('#heat').innerHTML=items.length?h+'</tbody></table>':'<div class="empty">No completed runs.</div>';
}
let sk='F1',sd=-1;
function table(rows){
 const cols=[['model','Model'],['family','Family'],['status','Status'],['F1','F1 ↑'],['FPR','FPR ↓'],['FNR','FNR ↓'],['precision','Precision'],['recall','Recall'],['FNR_Bot','FNR Bot'],['FNR_PortScan','FNR PortScan'],['FNR_DDoS','FNR DDoS'],['fit_sec','Fit s'],['score_sec','Score s'],['note','Note / error']];
 const rs=[...rows].sort((a,b)=>{const x=a[sk],y=b[sk];if(x==null)return 1;if(y==null)return -1;return(typeof x==='string'?x.localeCompare(y):x-y)*sd});
 let h='<table><thead><tr>'+cols.map(([k,l])=>`<th data-k="${k}">${l}${sk===k?(sd<0?' ▾':' ▴'):''}</th>`).join('')+'</tr></thead><tbody>';
 rs.forEach(r=>{h+='<tr>'+cols.map(([k])=>{const v=k==='note'?(r.note||r.error):r[k];return typeof v==='number'?`<td class="num">${k.endsWith('sec')?v.toFixed(2):f3(v)}</td>`:`<td class="${k==='note'?'why':''}">${esc(v??'')}</td>`}).join('')+'</tr>'});
 $('#table').innerHTML=h+'</tbody></table>';
 $('#table').querySelectorAll('th').forEach(th=>th.onclick=()=>{const k=th.dataset.k;if(sk===k)sd*=-1;else{sk=k;sd=['model','family','status','note'].includes(k)?1:(['FPR','FNR','fit_sec','score_sec'].includes(k)||k.startsWith('FNR')?1:-1)}table(rows)})
}
(function(){
 const d=CAT.data||{};let h='';
 for(const [s,v] of Object.entries(d)){h+=`<div class="sub" style="margin:6px 0">${SRC[s]||s}: ${v.rows.toLocaleString()} flows, ${v.features} features</div><table><thead><tr><th>Window</th><th>Benign</th><th>Bot</th><th>PortScan</th><th>DDoS</th></tr></thead><tbody>`;
  for(const [w,c] of Object.entries(v.by_window))h+=`<tr><td>${esc(w)}</td>`+['Benign','Bot','PortScan','DDoS'].map(t=>`<td class="num">${(c[t]||0).toLocaleString()}</td>`).join('')+'</tr>';h+='</tbody></table>'}
 $('#data').innerHTML=h||'<div class="empty">No data summary.</div>';
 const nr=CAT.models.filter(m=>!['run','custom'].includes(m.status)),lab={duplicate:'Duplicate',na:'Not applicable',nolib:'No library'};
 $('#nrNote').textContent=`${nr.length} of ${CAT.models.length} entries. Custom: `+CAT.models.filter(m=>m.status==='custom').map(m=>m.name).join(', ')+' (written in the project; library does not build).';
 $('#notrun').innerHTML='<table><thead><tr><th>Model</th><th>Status</th><th>Reason</th></tr></thead><tbody>'+nr.map(m=>`<tr><td>${esc(m.name)}</td><td>${lab[m.status]}</td><td class="why">${esc(m.same_as?'Same as '+m.same_as:m.reason)}</td></tr>`).join('')+'</tbody></table>';
})();
$('#fSrc').onchange=render;let rt;addEventListener('resize',()=>{clearTimeout(rt);rt=setTimeout(render,150)});render();
</script></body></html>"""


def main():
    df = pd.read_csv(config.RESULTS_CSV).replace([np.inf, -np.inf], np.nan)
    cat = json.loads((config.RESULTS_CSV.parent / "catalog.json").read_text())
    html = (TEMPLATE.replace("__ROWS__", df.to_json(orient="records"))
            .replace("__CAT__", json.dumps(cat))
            .replace("__DATE__", pd.Timestamp.now().strftime("%Y-%m-%d %I:%M %p")))
    config.DASHBOARD_HTML.write_text(html, encoding="utf-8")
    print(f"Dashboard written: {config.DASHBOARD_HTML}")


if __name__ == "__main__":
    main()
