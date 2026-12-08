"""Build the no-install replay from the same model used for new CSV scoring."""
import json
import pandas as pd
from voltguard.detector import ROOT,load_bundle,score_readings,TIMEZONE

model,policy,_=load_bundle()
data={}
for key,name,title in [("normal","normal_morning.csv","Normal morning"),("shade","shading_event.csv","Documented shading")]:
    raw=pd.read_csv(ROOT/"data/sample"/name)
    result=score_readings(raw,model,policy)
    data[key]={"title":title,
               "power":[round(float(x),1) for x in result.Pg],
               "score":[round(float(x),6) for x in result.shading_score],
               "alert":[bool(x) for x in result.alert],
               "status":result.status.tolist(),
               "starts":[int(i) for i in result.index[result.alert_start]],
               "time":result.time.dt.tz_convert(TIMEZONE).dt.strftime("%H:%M:%S").tolist()}

html=r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Voltguard · Replay</title>
<style>
:root{color-scheme:dark;--bg:#101c1a;--panel:#182a26;--line:#2e4640;--text:#edf8f2;--muted:#b3c9bf;--mint:#84eac0;--warning:#ffc18e}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(ellipse at 75% 0%,#233b33,var(--bg) 58%);color:var(--text);font:16px/1.45 system-ui,sans-serif}main{width:min(1100px,calc(100% - 32px));margin:36px auto 55px}
.kicker,.section-label{letter-spacing:.12em;text-transform:uppercase;color:var(--mint);font-weight:700;font-size:.75rem}.kicker{margin-bottom:6px}h1{font-size:clamp(3rem,10vw,6rem);line-height:.94;letter-spacing:-.07em;margin:0 0 18px}h2{font-size:1.15rem;margin:0 0 8px}p{margin:0 0 12px;color:var(--muted)}
.hero{display:flex;justify-content:space-between;align-items:end;gap:18px;flex-wrap:wrap}.tag{color:var(--mint);font-size:.75rem;border:1px solid var(--line);border-radius:100px;padding:8px 12px;align-self:start}
button{font:inherit;font-weight:700;background:transparent;border:1px solid #648579;color:var(--text);border-radius:8px;padding:10px 16px;margin:0 5px 8px 0;cursor:pointer}
button[aria-pressed=true]{background:var(--mint);border-color:var(--mint);color:#10271c}button:focus-visible,input:focus-visible{outline:3px solid #fbc085;outline-offset:3px}
.metrics,.charts{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:16px 0}.charts{grid-template-columns:1fr 1fr}.card,.control{border:1px solid var(--line);background:var(--panel);border-radius:13px;padding:16px;min-width:0}.metric{font-size:clamp(1.25rem,4vw,2rem);font-weight:750;letter-spacing:-.04em}.warning{color:var(--warning)}
svg{width:100%;height:auto;display:block;margin-top:12px}.foot{font-size:.85rem;color:var(--muted);margin-top:14px;display:flex;justify-content:space-between;gap:15px;flex-wrap:wrap}input[type=range]{width:100%;accent-color:var(--mint);margin:12px 0}a{color:var(--mint)}
@media(max-width:700px){.charts{grid-template-columns:1fr}.metrics{grid-template-columns:1fr 1fr}main{margin-top:24px}.card{padding:12px}}
</style></head><body><main>
<div class="hero"><div><div class="kicker">Rooftop PV / local demo</div><h1>Voltguard</h1><p>Replay real inverter measurements and see where the frozen model raised a shading alert.</p></div><span class="tag">Archived data · no live connection</span></div>
<div role="group" aria-label="Demo dataset"><button id="normal">Normal morning</button><button id="shade">Shading event</button></div>
<div class="metrics">
<div class="card"><div class="section-label">Readings in excerpt</div><div class="metric" id="readings"></div></div>
<div class="card"><div class="section-label">Alert episodes</div><div class="metric" id="alarms"></div></div>
<div class="card"><div class="section-label">Cursor state</div><div class="metric" id="state" aria-live="polite"></div></div>
</div>
<div class="charts">
<section class="card"><h2>Measured AC power</h2><p>Observed inverter output in watts</p><svg id="power" viewBox="0 0 480 205" role="img" aria-label="AC power across the selected excerpt"></svg></section>
<section class="card"><h2>Electrical shading score</h2><p>Amber: alert threshold. Shaded areas: active alerts.</p><svg id="score" viewBox="0 0 480 205" role="img" aria-label="Shading score, threshold and alerts across the selected excerpt"></svg></section>
</div>
<div class="control"><label for="cursor">Inspect a reading <output id="focus"></output></label><input id="cursor" type="range" min="0" value="0" step="1"><p id="sample-note"></p></div>
<div class="foot"><span>Three consecutive readings above the cutoff trigger an alert. A recording gap over 60 seconds resets the streak.</span><span>One-inverter research prototype. <a href="data/ATTRIBUTION.md">Data credit</a></span></div>
</main><script>
const samples=__DATA__, cutoff=__CUTOFF__;
const $=id=>document.getElementById(id);
let active="shade";
function graph(id,arr,scores,index){
  const n=arr.length, w=419, left=44, top=11, floor=169;
  const max=scores?1:Math.max(100,Math.ceil(Math.max(...arr)/100)*100);
  const x=i=>left+i*w/(n-1), y=v=>floor-(floor-top)*Math.max(0,Math.min(v/max,1));
  const d=arr.map((v,i)=>(i?"L":"M")+x(i).toFixed(1)+","+y(v).toFixed(1)).join(" ");
  const runs=[]; let start=null; const al=samples[active].alert;
  for(let j=0;j<=n;j++){if(al[j]&&start===null) start=j;
    if(!al[j]&&start!==null){runs.push([start,j-1]);start=null;}}
  const ticks=[0,.25,.5,.75,1].map(v=>`<line x1="${left}" x2="463" y1="${y(v*max)}" y2="${y(v*max)}" stroke="#36504a"/><text x="5" y="${y(v*max)+4}" fill="#b3c9bf" font-size="11">${scores?v.toFixed(2):Math.round(v*max)}</text>`).join("");
  const shade=runs.map(([a,b])=>`<rect x="${x(a)}" y="${top}" width="${Math.max(1,x(b)-x(a))}" height="${floor-top}" fill="#ffc18e" opacity=".18"/>`).join("");
  const line=scores?`<line x1="${left}" x2="463" y1="${y(cutoff)}" y2="${y(cutoff)}" stroke="#ffc18e" stroke-width="2" stroke-dasharray="6 4"/>`:"";
  const ti=samples[active].time;
  $(id).innerHTML=ticks+shade+line+`<path fill="none" stroke="${scores?"#a7c9ff":"#84eac0"}" stroke-width="2.1" d="${d}"/><line x1="${x(index)}" x2="${x(index)}" y1="11" y2="${floor}" stroke="white" opacity=".6"/><circle cx="${x(index)}" cy="${y(arr[index])}" r="4" fill="white"/><text x="${left}" y="192" fill="#b3c9bf" font-size="11">${ti[0]}</text><text x="463" y="192" text-anchor="end" fill="#b3c9bf" font-size="11">${ti[n-1]}</text>`;
}
function update(){
  const s=samples[active], i=Number($("cursor").value);
  $("readings").textContent=s.power.length; $("alarms").textContent=s.starts.length;
  $("state").textContent=s.status[i]; $("state").className="metric"+(s.alert[i]?" warning":"");
  $("focus").textContent=": "+s.time[i]+" local";
  $("sample-note").textContent="AC power "+s.power[i].toFixed(1)+" W · shading score "+s.score[i].toFixed(3)+" · selected historical excerpt";
  graph("power",s.power,false,i); graph("score",s.score,true,i);
}
function select(key){
  active=key;
  for(const id of ["normal","shade"]) $(id).setAttribute("aria-pressed",String(id===key));
  $("cursor").max=samples[key].power.length-1;
  $("cursor").value=samples[key].starts[0]??Math.floor(samples[key].time.length/2);
  update();
}
$("normal").addEventListener("click",()=>select("normal"));
$("shade").addEventListener("click",()=>select("shade"));
$("cursor").addEventListener("input",update);
select("shade");
</script></body></html>"""
(ROOT/"OPEN_DEMO.html").write_text(html.replace("__DATA__",json.dumps(data,separators=(",",":")))
                                 .replace("__CUTOFF__",str(policy.cutoff)),encoding="utf-8")
