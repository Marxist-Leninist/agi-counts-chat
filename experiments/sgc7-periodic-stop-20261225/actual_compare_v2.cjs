const fs=require('fs'),crypto=require('crypto'),assert=require('assert'),perf=require('perf_hooks').performance;
const E6=require('./sgc6_engine.js'),NE=require('./neural_engine.js'),AC=require('./sgc7_alpha_canon.js');
const sha=b=>crypto.createHash('sha256').update(b).digest('hex');
const read=(p,h)=>{const b=fs.readFileSync(p);assert.equal(sha(b),h);return b};
const ab=b=>b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength);
const source=read('sgc7_app.original.js','d0a816cd3065f0034cfab63cc57b5685fa6c18a283c8787baeb7c37487697e5d').toString();
const cand=fs.readFileSync('sgc7_app.candidate.js','utf8');
const model=new E6.Sgm6Model(ab(read('scagi_sgc7_generalize_10m_q4.sgm6','955b74e814112962ac69c2fc4bf4d2766bdb10dddd28db6e89db165a8bc84ffe')));
const tok=new NE.ScagiTokenizer(ab(read('tok_r50k_4096.bin','22b703cfb72b395681d78101b7d16e66b1f01a441971fa3311914edd63fc24e1')));
const panel=JSON.parse(fs.readFileSync('panel.json'));
const part=(src,a,b)=>{const x=src.indexOf(a),y=src.indexOf(b,x);assert(x>=0&&y>x,[a,b]);return src.slice(x,y)};
function run(src,user,history){
 let capture=null;
 const state={tok,sgc7Model:model,history:history.map(x=>({...x})),prevUser:history.at(-1)?.u||'',usedTurns:new Set()};
 // Exact original functions; only instrument their return to expose actual generated token IDs (no change to generation).
 let decode=part(src,'  function runNeuralDecode','  async function handleSend');
 const marker='genLen: gen.length,';
 assert(decode.includes(marker));
 decode=decode.replace(marker,marker+' rawTokenIds: gen.slice(),');
 const traceMarker='generated_tokens: dec.genLen,';assert(decode.includes(traceMarker));decode=decode.replace(traceMarker,traceMarker+' raw_token_ids: dec.rawTokenIds,');
 const helper=part(src,'  function softmax','  // ---------- Online Episodic Memory UI');
 const guard=src===cand?fs.readFileSync('guard.js','utf8'):'';
 const f=new Function('state','performance','updateXray','ScagiSgc7AlphaCanon',guard+helper+decode+'\nreturn generateReply;')(state,perf,x=>{capture=x},AC);
 const t=perf.now(),result=f('sgc7_pure_neural',user),seconds=(perf.now()-t)/1000;
 const trace=JSON.parse(capture.log);
 assert.equal(trace.counts_enabled,false);
 return {answer:result.reply,meta:result.meta,trace,seconds};
}
const out=[];
for(const c of panel.cases){
 let previous=[];
 for(let i=0;i<c.turns.length;i++){
  const q=c.turns[i].q;const a=run(source,q,previous), b=run(cand,q,previous);
  const same=a.answer===b.answer;
  if(b.trace.stop_reason==='repeat_tail'){
   assert(a.answer.startsWith(b.answer),'candidate text not exact stock prefix');
   assert.deepEqual(b.trace.raw_token_ids,a.trace.raw_token_ids.slice(0,b.trace.generated_tokens),'exact generated token prefix');
   assert(b.trace.generated_tokens<a.trace.generated_tokens,'no saved tokens');
  }else{
   assert(same,'nontriggered output changed');
   assert.equal(a.trace.generated_tokens,b.trace.generated_tokens);
   assert.deepEqual(a.trace.raw_token_ids,b.trace.raw_token_ids);
  }
  const row={case:c.id,split:c.split,turn:i,question:q,baseline:a,candidate:b,same};
  out.push(row);console.log(JSON.stringify({case:c.id,turn:i,baseline:a.answer,base_tokens:a.trace.generated_tokens,base_stop:a.trace.stop_reason,candidate:b.answer,cand_tokens:b.trace.generated_tokens,cand_stop:b.trace.stop_reason}));
  previous.push({u:q,a:a.answer});
  fs.writeFileSync('actual-results.partial.json',JSON.stringify(out,null,2));
 }
}
fs.writeFileSync('actual-results.json',JSON.stringify({scope:'actual same model, original/candidate full generator functions with same stock history per matched turn; no browser UI or inference improvement claim',source_sha:sha(source),candidate_sha:sha(cand),peak_rss_kib:process.resourceUsage().maxRSS,cases:out},null,2));

