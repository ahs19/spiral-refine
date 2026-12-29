const assert = require('node:assert/strict');
const {createCanvas,Image} = require('@napi-rs/canvas');
const fs = require('node:fs');
const path=require('node:path');
// Read only the image data from a locally generated HTML file. Execute
// the reviewed script from the project template with a minimal DOM.
const template = fs.readFileSync(path.join(__dirname,'../viewer/compare.html'),'utf8');
const file=process.argv[2];
const html=fs.readFileSync(file,'utf8');
const items=new Map();
class Item{
 constructor(id){this.id=id;this.hidden=false;this.attrs={};this.value='';this.textContent=''}
 setAttribute(name,v){this.attrs[name]=v}
 getAttribute(name){return this.attrs[name]||'false'}
 replaceChildren(...nodes){this.children=nodes}
}
for(const id of html.matchAll(/\bid="([^"]+)"/g)){
 assert(!items.has(id[1]),id[1]);
 items.set(id[1],new Item(id[1]));
}
for(const [id,w,h] of [['surface',828,516],['slice',828,332],['panorama',1552,384],['newTop',721,449],['oldTop',721,449],['newBottom',1081,433],['oldBottom',1081,433],['xy',1408,1088]]){
 let c=createCanvas(w,h);
 c.getBoundingClientRect=()=>({left:0,width:c.width,height:c.height});
 c.setPointerCapture=p=>{ c.pointer=p };
 c.hasPointerCapture=p=>p===c.pointer;
 items.set(id,c);
}
const document={getElementById(id){ const t=items.get(id); assert(t,id);return t; }};
class Option{constructor(name,i){this.value=i;this.text=name}}
let assets=html.match(/id="assets">([\s\S]*?)<\/script>/)[1];
items.get('assets').textContent=assets;
let src=template.match(/<script>\s*([\s\S]*?)<\/script>/)[1];
assert(html.replaceAll('\r\n','\n')===template.replace('__ASSETS__',()=>assets).replaceAll('\r\n','\n'));
function validate(v){
 if(typeof v==='object' && v)for(const [k,x] of Object.entries(v)){
  if(['image','refined','reference'].includes(k) && typeof x==='string')assert(x.startsWith('data:image/webp;base64,'));
  else validate(x);
 }
}
validate(JSON.parse(assets));
let start=new Function('document','Image','Option',src+'\nreturn {choose,load,byId,setSplit,rows:list,valid:()=>!!images};');
const v=start(document,Image,Option);
const el=v.byId;
const wait=async()=>{for(let i=0;i<500 && !v.valid();i++)await new Promise(r=>setTimeout(r,15));assert(v.valid(),el('status').textContent);assert(el('status').hidden)};
const check=(i)=>{assert(!el('viewer').hidden);assert(el('caption').textContent.includes(String(i+1).padStart(2,'0')))};
const write=(id,name)=>{if(process.argv[3])fs.writeFileSync(path.join(process.argv[3],name),el(id).toBuffer('image/png'));};
const pixels=(key)=>el(key).getContext('2d').getImageData(0,0,el(key).width,el(key).height).data;
const differ=(key1,key2)=>{assert(!Buffer.from(pixels(key1)).equals(Buffer.from(pixels(key2))))};
(async()=>{
 await wait();assert.equal(v.rows().length,10);
 for(let i=0;i<10;i++){
  await v.load(i);await wait();check(i);
  let a=el('surface');a.onpointerdown({clientX:342,pointerId:1});
  a.onpointermove({clientX:414,pointerId:1});
  if (i===5){write('surface','check6.png');write('slice','check6xy.png')}
  el('onlyOld').onclick();assert.equal(Number(el('split').value),100);
  el('onlyNew').onclick();assert.equal(Number(el('split').value),0);
  el('half').onclick();assert.equal(Number(el('split').value),50);
  el('pair').onclick();assert(!el('paired').hidden);el('pair').onclick();check(i);
 }
 assert(el('warning').textContent.includes('86'));
 el('next').onclick();await wait();check(0);
 el('prev').onclick();await wait();check(9);
 if(JSON.parse(assets).strip){
  el('turn').onclick();await wait();
  assert.equal(v.rows().length,12);
  assert(!el('pair').hidden && !el('overview').hidden);
  for(let j=0;j<12;j++){
   await v.load(j);await wait();check(j);
   el('pair').onclick();assert(!el('turnpair').hidden);assert(el('viewer').hidden);
   differ('oldTop','newTop');differ('oldBottom','newBottom');el('pair').onclick();check(j);
   if(j===2){write('surface','rollview.png');write('slice','rollxy.png');write('panorama','rollpan.png');}
  }
  el('panorama').onclick({clientX:460});await wait();check(3);
  el('regions').onclick();await wait();check(0);
  await Promise.all([v.load(7),v.load(5),v.load(3)]);await wait();check(3);
  console.log('Twelve stations and mode switching passed');
 }
 if(JSON.parse(assets).plane){
  el('planeTab').onclick();await wait();assert(!el('wholeXY').hidden);
  assert(el('viewer').hidden);write('xy','fullxy.png');
  for(let i=1;i<=12;i++){
   el('jump').onchange({target:{selectedIndex:i}});
   el('ctOld').onclick();const old=Buffer.from(pixels('xy'));
   el('ctNew').onclick();assert(!Buffer.from(pixels('xy')).equals(old));
   el('ctOnly').onclick();assert(!Buffer.from(pixels('xy')).equals(old));
   el('ctBoth').onclick();if(i===2)write('xy','cropxy.png');
  }
  const a=el('xy');a.onpointerdown({clientX:423,clientY:144,pointerId:1});
  a.onpointermove({clientX:693,clientY:52,pointerId:1});a.onpointerup();
  a.onkeydown({key:'ArrowUp',preventDefault:()=>{}});
  el('more').onclick();el('less').onclick();el('home').onclick();
  assert(el('zoomLabel').textContent.includes('1×'));el('regions').onclick();await wait();check(0);
  console.log('Whole XY, all 12 zooms, contour modes and panning passed');
 }
 console.log('Ten regions, pointer capture, endpoints, side-by-side and wrapping passed');
})().catch(e=>{console.error(e);process.exitCode=1})
