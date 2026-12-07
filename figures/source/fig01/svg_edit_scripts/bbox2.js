const {chromium}=require('playwright');const fs=require('fs');
(async()=>{const b=await chromium.launch();const p=await b.newPage();
const svg=fs.readFileSync(process.argv[2],'utf8');await p.setContent(svg);await p.waitForTimeout(300);
const r=await p.evaluate(()=>{const o=[];document.querySelectorAll('#axes_1 > g').forEach(g=>{const bb=g.getBBox();const pth=g.querySelector('path');o.push([g.id,+bb.x.toFixed(1),+bb.y.toFixed(1),+(bb.x+bb.width).toFixed(1),+(bb.y+bb.height).toFixed(1),pth?(pth.getAttribute('style')||'').slice(0,60):''])});return o});
console.log(r.map(x=>x.join(' ')).join('\n'));await b.close();})();
