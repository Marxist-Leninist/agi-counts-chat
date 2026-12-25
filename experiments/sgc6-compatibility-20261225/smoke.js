'use strict';
const fs=require('fs'),crypto=require('crypto'),path=require('path'),perf=require('perf_hooks').performance;
const E6=require('../sgc6_engine.js'),E5=require('../sgc5_engine.js'),NE=require('../neural_engine.js');
const assert=(x,m)=>{if(!x)throw Error(m)};
const sha=b=>crypto.createHash('sha256').update(b).digest('hex'),read=n=>fs.readFileSync(path.join(__dirname,n)),json=n=>JSON.parse(read(n)),ab=b=>b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength);
for(const a of json('../assets.json').assets)assert(sha(read('../'+a.name))===a.sha256,'asset '+a.name);
for(const a of json('../../asset-manifest.json').assets)assert(sha(read('../../'+a.file))===a.sha256,'base '+a.file);
assert(sha(read('../neural_engine.js'))==='c0b97101e37edbff96a19d1f693cf2dff596089a2256d057b57335ebcb1ead36','tokenizer');
const model6=new E6.Sgm6Model(ab(read('../scagi_sgc6_countres_10m_q4.sgm6'))),modelN=new E6.Sgm6Model(ab(read('../scagi_chat_10m_neural_q4.sgm6'))),m5=new E5.Sgc5SemanticModel(ab(read('../../scagi_counts_v5_web.sgc4')),ab(read('../../scagi_counts_v5_web.sgs5'))),tok=new NE.ScagiTokenizer(ab(read('../../tok_r50k_4096.bin')));
const old=read('../sgc6_app.js').toString(),fresh=read('sgc6_app.js').toString();
const a='state.sgc5Model.prepareTurnV5(userText, state.prevUser, 32, 3.5, 8.0, state.usedTurns)',z='state.sgc5Model.prepareTurnV5(userText, state.prevUser, {topK:32,tau:3.5,betaSem:8,avoidTurns:state.usedTurns})',c='mixAndExtractSparseTop16(res5.probs,',d='mixAndExtractSparseTop16(res5,';
assert(old.replace(a,z).replace(c,d)===fresh&&fresh.replace(z,a).replace(d,c)===old,'exact 2 substitutions');
function compile(source,state,xray){
 const soft=source.slice(source.indexOf('  function softmax('),source.indexOf('  // ---------- Online Episodic Memory Persistence'));
 const raw=source.slice(source.indexOf('  function generateReply('),source.indexOf('  // ---------- Live Client-Side 4-Way Bit-Parity Self-Test'));
 return new Function('state','performance','updateXray',soft+raw+'\nreturn generateReply;')(state,perf,xray);
}
function checkArray(p,n,m){assert(p instanceof Float32Array&&p.length===n&&p.every(Number.isFinite),m)}
function one(source,mode,user,prior='',episode='',audit=true){
 const ep=new E6.OnlineEpisodicCounts(tok);if(episode)ep.addFact(episode);
 const metrics={prepare:0,predictions:0,sparse_calls:0,neural_steps:0,fused_steps:0,logit_values:0,min_gate:Infinity,max_gate:-Infinity};
 const state={tok,sgc5Model:m5,sgc6Model:model6,neuralOnlyModel:modelN,epCounts:ep,prevUser:prior,history:prior?[{u:prior,a:''}]:[],usedTurns:new Set()};
 let trace=null; const origPrepare=m5.prepareTurnV5,origPredict=m5.predictNext,origMix=ep.mixAndExtractSparseTop16,model=mode==='sgc6_neural_only'?modelN:model6,origStep=model.step;
 if(audit){
  m5.prepareTurnV5=function(u,p,opts){assert(opts&&typeof opts==='object'&&opts.topK===32&&opts.tau===3.5&&opts.betaSem===8&&opts.avoidTurns instanceof Set,'options ABI');metrics.prepare++;return origPrepare.call(this,u,p,opts)};
  m5.predictNext=function(...args){const q=origPredict.apply(this,args);checkArray(q,4096,'dense ABI');const sum=q.reduce((x,y)=>x+y,0);assert(Math.abs(sum-1)<1e-5&&q.every(v=>v>=0),'normalized dense');metrics.predictions++;return q};
  ep.mixAndExtractSparseTop16=function(p,...rest){checkArray(p,4096,'dense passed directly');const s=origMix.call(this,p,...rest);assert(s.ids instanceof Uint16Array&&s.ids.length===16&&s.ids.every(id=>id<4096),'sparse ids');checkArray(s.llr,16,'sparse llr');assert(s.llrQ instanceof Uint8Array&&s.llrQ.length===16,'sparse quantized');checkArray(s.feats,6,'features');assert(s.feats.every(x=>x>=0&&x<=1),'feature bounds');metrics.sparse_calls++;return s};
  model.step=function(tid,sparse,use){assert(Number.isInteger(tid)&&tid>=0&&tid<4096,'token id');const o=origStep.call(this,tid,sparse,use);checkArray(o.logits,4096,'actual logits');assert(Number.isFinite(o.gate)&&o.gate>=0&&o.gate<=2.5,'gate bounds');metrics.neural_steps++;metrics.logit_values+=4096;if(use&&sparse)metrics.fused_steps++;metrics.min_gate=Math.min(metrics.min_gate,o.gate);metrics.max_gate=Math.max(metrics.max_gate,o.gate);return o};
 }
 try{
  const f=compile(source,state,x=>{trace=JSON.parse(x.log)}); const result=f(mode,user);
  assert(typeof result.reply==='string'&&result.reply.trim()&&typeof result.meta==='string','reply type');
  assert(trace&&Number.isInteger(trace.tokens_generated)&&trace.tokens_generated>0&&trace.tokens_generated<=84&&Number.isFinite(trace.elapsed_ms),'generation trace');
  if(audit){assert(metrics.neural_steps>trace.tokens_generated,'prefill');if(mode==='sgc6_neural_only')assert(metrics.prepare===0&&metrics.predictions===0&&metrics.sparse_calls===0&&metrics.fused_steps===0&&metrics.max_gate===0,'no-counts control');else assert(metrics.prepare===1&&metrics.predictions===metrics.sparse_calls&&metrics.sparse_calls===metrics.fused_steps&&metrics.fused_steps>=trace.tokens_generated,'each fusion matched')}
  return {reply_sha:sha(result.reply),reply_chars:result.reply.length,tokens:trace.tokens_generated,trace_mode:trace.mode,metrics,episode_active:typeof trace.online_episodic_memory==='object'&&trace.online_episodic_memory.status.startsWith('TRIGGERED')};
 }finally{m5.prepareTurnV5=origPrepare;m5.predictNext=origPredict;ep.mixAndExtractSparseTop16=origMix;model.step=origStep}
}
const q=['Hello, how has your day been?','Why do plants need sunlight?','What is the name of the book from our last chat?'];
let stockFailure=null;try{one(old,'sgc6_countres',q[0],'','',false)}catch(e){stockFailure=String(e)}
assert(stockFailure&&stockFailure.includes("reading '0'"),'stock negative did not reproduce');
const checks=[];
for (const [i,user] of q.entries()){
 const n0=one(old,'sgc6_neural_only',user),n1=one(fresh,'sgc6_neural_only',user),h=one(fresh,'sgc6_countres',user);
 assert(n0.reply_sha===n1.reply_sha&&JSON.stringify(n0.metrics)===JSON.stringify(n1.metrics),'neural control changed');
 checks.push({case:i,neural_unchanged:true,neural:n1,hybrid:h});
}
const episode=one(fresh,'sgc6_countres','Which name did I give my notebook?','I named my notebook Marble.','I named my notebook Marble.');
assert(episode.episode_active,'episode active smoke');
const out={scope:'Exact full app source diff is two SGC6 call-site substitutions; browser-equivalent generated branch executed in Node with actual public Q4 and tokenizer, in-memory fresh UI state, DOM rendering replaced by a trace callback; no live page/mirror/physical hardware claim. Strict type/finite/normalized checks and unchanged neural-mode reply hashes, no answer quality claim. Previous frozen TEST not used.',old_sha:sha(old),new_sha:sha(fresh),stock_failure:stockFailure,checks,episode,legacy_code_byte_unchanged:true};
console.log(JSON.stringify(out,null,2));
