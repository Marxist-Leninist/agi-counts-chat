const fs=require('fs'), crypto=require('crypto'), assert=require('assert');
const panel=JSON.parse(fs.readFileSync('panel.json','utf8'));
const Esp32=require('./neural_engine.js'),Engine=require('./sgc6_engine.js');
const b=fs.readFileSync('../sgc5-independent-20261225/tok_r50k_4096.bin');
const tok=new Esp32.ScagiTokenizer(b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength));
const ep=new Engine.OnlineEpisodicCounts(tok);
const ids=new Map();
for(const rec of panel.records){
  const r=ep.addFact(rec.text);
  const entity=rec.text.match(/\b(Project|Sample|Probe)\s+([A-Za-z0-9]+)\b/);
  assert(entity);
  ids.set(r.id,{...rec,kind:entity[1].toLowerCase(),entity:entity[2].toLowerCase()});
}
function admit(q){
  if(!/\bsynthetic lab register\b/i.test(q))return {route:'base',evidence:[]};
  const req=q.toLowerCase().match(/\b(project|sample|probe)\s+([a-z0-9]+)\b/);
  if(!req)return {route:'explicit-abstention',evidence:[],reason:'no supported source key'};
  const st=ep.prepare(q,'');
  const candidates=(st.matchedTexts||[]).map(x=>({id:x.id,text:x.text}));
  const admitted=candidates.map(x=>ids.get(x.id)).filter(x=>x&&x.kind===req[1]&&x.entity===req[2]);
  if(!st.active||admitted.length!==1)return {route:'explicit-abstention',evidence:[],count_active:!!st.active,candidates,reason:'no unique matched entity from counts'};
  return {route:'count-grounded',evidence:admitted.map(x=>({id:x.id,text:x.text})),count_active:!!st.active,candidates};
}
const output=panel.cases.map(c=>({id:c.id,...admit(c.prompt)}));
fs.writeFileSync('counts_routes.json',JSON.stringify({scope:'Actual SGC6.1 OnlineEpisodicCounts with current query only; independent exact entity-type key gate; no target-answer access',results:output},null,2));
console.log(JSON.stringify(output.map(({id,route,evidence,count_active})=>({id,route,evidence:evidence.map(x=>x.id),count_active}))));
