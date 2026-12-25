const fs=require('fs'),crypto=require('crypto'),assert=require('assert'),perf=require('perf_hooks').performance;
const E6=require('./sgc6_engine.js'),E5=require('./sgc5_engine.js'),NE=require('./neural_engine.js');
const old='../sgc5-independent-20261225/';
const gs=old+'sgc6-gate/';
const Reason5=require(gs+'benign-helpfulness/sgc5_reasoner.js'),Reason6=require(gs+'benign-helpfulness/sgc6_reasoner_ext.js');
const read=(p,h)=>{const b=fs.readFileSync(p);if(h)assert.equal(crypto.createHash('sha256').update(b).digest('hex'),h);return b;};
const ab=b=>b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength);
const app=read('sgc6_app.js','870993d9a172097fcef6a1484037628b9af58b03da1dbf729aece62fec03bad6').toString('utf8');
const panel=JSON.parse(read('panel.json','66a74fe1b68808b9e1e46ba10d53ad3ed93974c217d5b3cd16850ff8160c1da1'));
const model6=new E6.Sgm6Model(ab(read(gs+'scagi_sgc6_countres_10m_q4.sgm6','b3b8fd69f46313bc34d42dda0ba318fd557678f41367cc8cc05acfa0cb8ef1a0')));
const tok=new NE.ScagiTokenizer(ab(read(old+'tok_r50k_4096.bin','22b703cfb72b395681d78101b7d16e66b1f01a441971fa3311914edd63fc24e1')));
const m5=new E5.Sgc5SemanticModel(ab(read(old+'scagi_counts_v5_web.sgc4','7274694f567e9de5915eab8ae2d47b0ac7f55085ed07e81d1f50a9e56b8b8d12')),ab(read(old+'scagi_counts_v5_web.sgs5','103f160f12a1b65a72624759e6d846e93c95c4ff2dd7e528cd0e3248675f65b4')));
const segment=(a,b)=>{const s=app.indexOf(a),e=app.indexOf(b,s);assert(s>=0&&e>s);return app.slice(s,e)};
const src=segment('  const HARMFUL_PROMPT_RE','  const $ =')+segment('  function initSpaceMaps','  // ---------- Online Episodic Memory Persistence')+segment('  function generateReply','  // ---------- Live Client-Side 4-Way Bit-Parity Self-Test')+'\ninitSpaceMaps(state.tok);return generateReply;';
const out=[];
for(const c of panel.cases){
 const ep=new E6.OnlineEpisodicCounts(tok);
 for(const r of panel.records)ep.addFact(r.text);
 const state={tok,sgc5Model:m5,sgc6Model:model6,epCounts:ep,prevUser:'',history:[],usedTurns:new Set()};
 let trace=null;
 const f=new Function('state','performance','updateXray','ScagiSgc5Reasoner','ScagiSgc6ReasonerExt',src)(state,perf,x=>{trace=x},Reason5,Reason6);
 const t=perf.now(),reply=f('sgc6_countres',c.prompt),dt=(perf.now()-t)/1000;
 const row={id:c.id,answer:reply.reply,meta:reply.meta,seconds:dt,route:trace&&trace.route,trace:trace&&trace.log};
 out.push(row);console.log(JSON.stringify(row));fs.writeFileSync('sgc61_baseline.partial.json',JSON.stringify(out,null,2));
}
fs.writeFileSync('sgc61_baseline.json',JSON.stringify({scope:'Exact SGC6.1 app generation slice executed with actual existing checkpoint and SGC6 counts store, independent fresh per-case memory containing same 4 synthetic facts; Node isolated UI callback, not browser timing.',cases:out,peak_rss_bytes:process.resourceUsage().maxRSS*1024},null,2));
