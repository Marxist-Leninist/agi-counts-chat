const assert=require('node:assert/strict'),fs=require('fs');
const {period,intent}=new Function(fs.readFileSync('guard.js','utf8')+'\nreturn {period:sgc7RepeatedTailPeriod,intent:sgc7IntentionalRepeat}')();
const oracle=a=>{
 if(a.length<12)return 0;
 for(let p=3;p<=24;p++){
  const n=a.length;if(n<3*p)continue;
  const x=a.slice(n-3*p,n-2*p),y=a.slice(n-2*p,n-p),z=a.slice(n-p);
  if(JSON.stringify(x)===JSON.stringify(y)&&JSON.stringify(y)===JSON.stringify(z))return p;
 }return 0;
};
let checks=0;
for(let p=3;p<=24;p++){
 const block=Array.from({length:p},(_,i)=>100+i);
 for(let copies=1;copies<=4;copies++){
  let a=[900,901,...Array.from({length:copies},()=>block).flat()];
  if(a.length>=12&&copies>=3)assert.equal(period(a),p);
  assert.equal(period(a),oracle(a));checks++;
  const b=a.slice();b[b.length-1]=7777;assert.equal(period(b),oracle(b));checks++;
 }
}
let state=17;function rnd(){state=(Math.imul(state,1664525)+1013904223)>>>0;return state;}
for(let j=0;j<1024;j++){let a=Array.from({length:rnd()%97},()=>rnd()%9);assert.equal(period(a),oracle(a));checks++}
assert.equal(intent('Repeat the word apple exactly six times.'),true);assert.equal(intent('what up'),false);assert.equal(intent('print hello 5 times'),true);
console.log(JSON.stringify({oracle_checks:checks,intent_controls:3,scope:'synthetic token policy only'}));

