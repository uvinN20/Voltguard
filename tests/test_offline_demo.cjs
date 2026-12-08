const assert=require('node:assert/strict'), vm=require('node:vm'), fs=require('node:fs'), path=require('node:path');
const h=fs.readFileSync(path.join(__dirname,'..','OPEN_DEMO.html'),'utf8');
const src=h.match(/<script>([\s\S]*?)<\/script>/)[1];
const dom={};
function get(id){return dom[id]??={events:{},addEventListener(k,f){this.events[k]=f},setAttribute(k,v){this[k]=v}};}
vm.runInNewContext(src,{document:{getElementById:get}});
assert.equal(dom.alarms.textContent,2);
assert.match(dom.power.innerHTML,/path/);
assert.equal(dom.shade['aria-pressed'],'true');
dom.normal.events.click();
assert.equal(dom.alarms.textContent,0);
dom.cursor.value=0;
dom.cursor.events.input();
assert.equal(dom.state.textContent,'Warming up');
dom.shade.events.click();
assert.equal(dom.state.textContent,'Shading alert');
console.log('Offline replay interaction checks passed.');
