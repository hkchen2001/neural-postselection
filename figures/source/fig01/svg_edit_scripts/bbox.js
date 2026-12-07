const {chromium}=require('playwright');const fs=require('fs');
(async()=>{const b=await chromium.launch();const p=await b.newPage();
const svg=fs.readFileSync(process.argv[2],'utf8');await p.setContent(svg);await p.waitForTimeout(300);
const r=await p.evaluate(()=>{const o={};document.querySelectorAll('g[id^=text_],g[id^=patch_]').forEach(g=>{const bb=g.getBBox();o[g.id]=[+bb.x.toFixed(2),+bb.y.toFixed(2),+(bb.x+bb.width).toFixed(2),+(bb.y+bb.height).toFixed(2)]});return o});
console.log(JSON.stringify(r));await b.close();})();
