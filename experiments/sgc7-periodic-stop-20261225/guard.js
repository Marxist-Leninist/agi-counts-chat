// Exact token-tail periodicity gate, not a language classifier or logits modifier.
// Scope: chat generation only; explicit repetition requests in this small API excluded.
// Visible output is the unchanged generated prefix; no EOS fabricated.
function sgc7IntentionalRepeat(prompt) {
  return /\b(?:repeat|repetition|chant|echo|recite)\b/i.test(prompt||'') || /\b(?:print|write|say)\b[^\n]{0,80}\btimes\b/i.test(prompt||'');
}
function sgc7RepeatedTailPeriod(gen) {
  if (!Array.isArray(gen) || gen.length < 12) return 0;
  const n=gen.length;
  for (let p=3;p<=24 && p*3<=n;++p) {
    let same=true;
    for (let k=0;k<2*p;++k) if(gen[n-1-k]!==gen[n-1-k-p]){same=false;break;}
    if(same)return p;
  }
  return 0;
}

