"""Fetch only public pinned artifacts, verify size/hash, never upload weights."""
import hashlib,urllib.request,os
from pathlib import Path
base='https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/12fd25f77366fa6b3b4b768ec3050bf629380bac/'
g='https://raw.githubusercontent.com/Marxist-Leninist/agi-counts-chat/55c0bed18f4b1c54ec79e7c5422e36b10301bd43/web/'
h='https://huggingface.co/ScAGI/agi-counts-chat/resolve/ca09d467fadfc9077cccb76c1c029bb134c42552/checkpoints/'
q='https://huggingface.co/ScAGI/agi-counts-chat/resolve/04b414908a8b440df5a4731bec312b587406d50e/checkpoints/'
old='../sgc5-independent-20261225/'
gs=old+'sgc6-gate/'
files=[
(base+'onnx/model_quantized.onnx','model_quantized.onnx',137147981,'ecc1a19eece6494e2963cf74f78ace35916e8d0b803168ddd41db00979f18e39'),
(base+'tokenizer.json','tokenizer.json',2104556,'9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c'),
(base+'tokenizer_config.json','tokenizer_config.json',3764,'4ec77d44f62efeb38d7e044a1db318f6a939438425312dfa333b8382dbad98df'),
(base+'config.json','config.json',861,'8eb740e8bbe4cff95ea7b4588d17a2432deb16e8075bc5828ff7ba9be94d982a'),
(g+'sgc6_app.js','sgc6_app.js',37389,'870993d9a172097fcef6a1484037628b9af58b03da1dbf729aece62fec03bad6'),
(g+'sgc5_engine.js','sgc5_engine.js',None,'cc9f83019b9a993c1b101a897cd335b82e063d041423d0f967cdc0eff862c259'),
(g+'sgc6_engine.js','sgc6_engine.js',None,'a779daabe83bba0867643fb1378cba11d71244a26b1a7e0a72911b87fd3f3340'),
(g+'neural_engine.js','neural_engine.js',34249,'c0b97101e37edbff96a19d1f693cf2dff596089a2256d057b57335ebcb1ead36'),
(g+'sgc5_reasoner.js',gs+'benign-helpfulness/sgc5_reasoner.js',49627,'c2f6bdb147c39231cae1c97348fd7ab699469c191c6c1144e791ef2065259014'),
(g+'sgc6_reasoner_ext.js',gs+'benign-helpfulness/sgc6_reasoner_ext.js',22436,'1554c43b5d80c5a2f2bdeebff5137389fbf8d734208dd2f83bc54c3040cc220e'),
(h+'tok_r50k_4096.bin',old+'tok_r50k_4096.bin',46349,'22b703cfb72b395681d78101b7d16e66b1f01a441971fa3311914edd63fc24e1'),
(h+'scagi_counts_v5_web.sgc4',old+'scagi_counts_v5_web.sgc4',11883234,'7274694f567e9de5915eab8ae2d47b0ac7f55085ed07e81d1f50a9e56b8b8d12'),
(h+'scagi_counts_v5_web.sgs5',old+'scagi_counts_v5_web.sgs5',1383580,'103f160f12a1b65a72624759e6d846e93c95c4ff2dd7e528cd0e3248675f65b4'),
(q+'scagi_sgc6_countres_10m_q4.sgm6',gs+'scagi_sgc6_countres_10m_q4.sgm6',5582504,'b3b8fd69f46313bc34d42dda0ba318fd557678f41367cc8cc05acfa0cb8ef1a0')]
def digest(p):
 s=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):s.update(b)
 return s.hexdigest()
for url,name,n,hsh in files:
 p=Path(name);p.parent.mkdir(parents=True,exist_ok=True)
 if p.exists():
  if (n is None or p.stat().st_size==n) and digest(p)==hsh:print('verified existing',name);continue
  raise RuntimeError('refuse overwrite of nonmatching local file: '+name)
 tmp=p.with_suffix(p.suffix+'.part')
 with urllib.request.urlopen(url,timeout=45) as r,tmp.open('xb') as w:
  total=0;sha=hashlib.sha256()
  while True:
   b=r.read(1024*1024)
   if not b:break
   total+=len(b)
   if total>(n or 1024*1024):raise RuntimeError('size exceeded')
   sha.update(b);w.write(b)
  if (n is not None and total!=n) or sha.hexdigest()!=hsh:raise RuntimeError('identity mismatch')
  w.flush();os.fsync(w.fileno())
 tmp.rename(p);print('verified downloaded',name,total)
